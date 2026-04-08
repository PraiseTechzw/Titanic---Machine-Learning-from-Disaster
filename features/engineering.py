from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

TITLE_NORMALIZATION = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}
CORE_TITLES = {"Mr", "Mrs", "Miss", "Master"}
RARE_TITLE = "Rare"
UNKNOWN_DECK = "Unknown"
NO_TICKET_PREFIX = "NO_PREFIX"
RARE_TICKET_PREFIX = "RARE"

NUMERIC_FEATURES = [
    "Pclass",
    "SexBinary",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FareLog",
    "FamilySize",
    "IsAlone",
    "CabinKnown",
    "NameLength",
    "TicketGroupSize",
    "FarePerPerson",
    "AgeClass",
]

CATEGORICAL_FEATURES = [
    "Embarked",
    "Title",
    "Deck",
    "TicketPrefix",
    "FareBin",
    "AgeBin",
    "FamilySizeCategory",
]


def extract_title(name_series: pd.Series) -> pd.Series:
    titles = name_series.fillna("").str.extract(r",\s*([^.]+)\.", expand=False).fillna("Unknown")
    titles = titles.replace(TITLE_NORMALIZATION)
    return titles.where(titles.isin(CORE_TITLES), RARE_TITLE)


def extract_ticket_prefix(ticket_series: pd.Series) -> pd.Series:
    prefixes = (
        ticket_series.fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"[./]", " ", regex=True)
        .str.replace(r"\d", "", regex=True)
        .str.split()
        .str[0]
        .fillna(NO_TICKET_PREFIX)
        .replace("", NO_TICKET_PREFIX)
    )
    return prefixes


def extract_deck(cabin_series: pd.Series) -> pd.Series:
    raw_cabin = cabin_series.fillna("").astype(str).str.strip()
    deck = raw_cabin.str[0].str.upper()
    return deck.where(raw_cabin.ne(""), UNKNOWN_DECK)


def family_size_category(family_size: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [
                family_size.eq(1),
                family_size.between(2, 4),
                family_size.ge(5),
            ],
            [
                "Solo",
                "Small",
                "Large",
            ],
            default="Unknown",
        ),
        index=family_size.index,
    )


class TitanicFeatureBuilder:
    """Deterministic, trainable feature engineering on top of raw Titanic data."""

    def __init__(self, min_ticket_prefix_frequency: int = 10):
        self.min_ticket_prefix_frequency = min_ticket_prefix_frequency

    def fit(self, frame: pd.DataFrame) -> "TitanicFeatureBuilder":
        frame = frame.copy()
        titles = extract_title(frame["Name"])
        sexes = frame["Sex"].fillna("unknown")
        pclasses = frame["Pclass"].fillna(frame["Pclass"].mode().iloc[0])

        self.global_age_median_ = float(frame["Age"].median())
        self.embarked_mode_ = frame["Embarked"].mode(dropna=True).iloc[0]
        self.global_fare_median_ = float(frame["Fare"].median())
        self.pclass_fare_medians_ = frame.groupby("Pclass")["Fare"].median().to_dict()
        self.age_group_medians_ = (
            pd.DataFrame(
                {
                    "Sex": sexes,
                    "Pclass": pclasses,
                    "Title": titles,
                    "Age": frame["Age"],
                }
            )
            .groupby(["Sex", "Pclass", "Title"])["Age"]
            .median()
            .dropna()
            .to_dict()
        )
        self.age_title_medians_ = (
            pd.DataFrame({"Title": titles, "Age": frame["Age"]})
            .groupby("Title")["Age"]
            .median()
            .dropna()
            .to_dict()
        )

        ticket_prefixes = extract_ticket_prefix(frame["Ticket"])
        prefix_counts = ticket_prefixes.value_counts()
        self.frequent_ticket_prefixes_ = set(
            prefix_counts[prefix_counts >= self.min_ticket_prefix_frequency].index
        )

        fare_series = self._impute_fare(frame["Fare"], pclasses)
        self.fare_bin_edges_ = self._compute_quantile_edges(
            fare_series,
            quantiles=[0.0, 0.25, 0.5, 0.75, 1.0],
            fallback=np.array([-0.01, 8.0, 15.0, 31.0, np.inf]),
        )
        self.age_bin_edges_ = np.array([-0.01, 5.0, 12.0, 18.0, 30.0, 45.0, 60.0, 80.0, np.inf])
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        transformed = frame.copy()
        transformed["Pclass"] = transformed["Pclass"].fillna(transformed["Pclass"].mode().iloc[0]).astype(int)
        transformed["SexBinary"] = transformed["Sex"].fillna("male").eq("female").astype(int)
        transformed["Embarked"] = transformed["Embarked"].fillna(self.embarked_mode_)
        transformed["Title"] = extract_title(transformed["Name"])
        transformed["Deck"] = extract_deck(transformed["Cabin"])
        transformed["CabinKnown"] = transformed["Cabin"].notna().astype(int)
        transformed["NameLength"] = transformed["Name"].fillna("").str.len()

        transformed["TicketPrefix"] = extract_ticket_prefix(transformed["Ticket"])
        transformed["TicketPrefix"] = transformed["TicketPrefix"].where(
            transformed["TicketPrefix"].isin(self.frequent_ticket_prefixes_),
            RARE_TICKET_PREFIX,
        )
        transformed["TicketGroupSize"] = transformed.groupby("Ticket")["Ticket"].transform("size")

        transformed["FamilySize"] = transformed["SibSp"] + transformed["Parch"] + 1
        transformed["IsAlone"] = transformed["FamilySize"].eq(1).astype(int)
        transformed["FamilySizeCategory"] = family_size_category(transformed["FamilySize"])

        transformed["Fare"] = self._impute_fare(transformed["Fare"], transformed["Pclass"])
        transformed["FareLog"] = np.log1p(transformed["Fare"].clip(lower=0.0))
        transformed["FarePerPerson"] = transformed["Fare"] / transformed["FamilySize"].clip(lower=1)

        transformed["Age"] = self._impute_age(
            transformed["Age"],
            transformed["Sex"].fillna("unknown"),
            transformed["Pclass"],
            transformed["Title"],
        )
        transformed["AgeClass"] = transformed["Age"] * transformed["Pclass"]

        transformed["FareBin"] = self._cut_with_labels(transformed["Fare"], self.fare_bin_edges_, "FareBin")
        transformed["AgeBin"] = self._cut_with_labels(transformed["Age"], self.age_bin_edges_, "AgeBin")

        return transformed[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def _impute_fare(self, fares: pd.Series, pclasses: pd.Series) -> pd.Series:
        def lookup(index: int, fare: float | int | None) -> float:
            if pd.notna(fare):
                return float(fare)
            pclass = pclasses.loc[index]
            return float(self.pclass_fare_medians_.get(pclass, self.global_fare_median_))

        return pd.Series(
            [lookup(index, fare) for index, fare in fares.items()],
            index=fares.index,
            dtype=float,
        )

    def _impute_age(
        self,
        ages: pd.Series,
        sexes: pd.Series,
        pclasses: pd.Series,
        titles: pd.Series,
    ) -> pd.Series:
        imputed_ages = []
        for index, age in ages.items():
            if pd.notna(age):
                imputed_ages.append(float(age))
                continue

            key = (sexes.loc[index], pclasses.loc[index], titles.loc[index])
            title = titles.loc[index]
            group_value = self.age_group_medians_.get(key)
            title_value = self.age_title_medians_.get(title)
            fallback = group_value if group_value is not None and pd.notna(group_value) else title_value
            imputed_ages.append(float(fallback if fallback is not None and pd.notna(fallback) else self.global_age_median_))

        return pd.Series(imputed_ages, index=ages.index, dtype=float)

    @staticmethod
    def _compute_quantile_edges(
        series: pd.Series,
        quantiles: list[float],
        fallback: np.ndarray,
    ) -> np.ndarray:
        edges = np.unique(np.quantile(series.to_numpy(dtype=float), quantiles))
        if len(edges) < 3:
            return fallback
        edges[0] = min(edges[0], float(series.min()) - 1e-6)
        edges[-1] = max(edges[-1], float(series.max()) + 1e-6)
        return edges

    @staticmethod
    def _cut_with_labels(series: pd.Series, bins: np.ndarray, prefix: str) -> pd.Series:
        labels = [f"{prefix}_{idx}" for idx in range(1, len(bins))]
        return pd.cut(series, bins=bins, labels=labels, include_lowest=True).astype(str)


class TitanicPreprocessor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible preprocessor that keeps feature creation and OHE aligned."""

    def __init__(self, min_ticket_prefix_frequency: int = 10):
        self.min_ticket_prefix_frequency = min_ticket_prefix_frequency

    def fit(self, frame: pd.DataFrame, target: pd.Series | None = None) -> "TitanicPreprocessor":
        self.feature_builder_ = TitanicFeatureBuilder(
            min_ticket_prefix_frequency=self.min_ticket_prefix_frequency
        )
        engineered = self.feature_builder_.fit_transform(frame)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder_.fit(engineered[CATEGORICAL_FEATURES])
        self.feature_names_ = NUMERIC_FEATURES + list(
            self.encoder_.get_feature_names_out(CATEGORICAL_FEATURES)
        )
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        engineered = self.feature_builder_.transform(frame)
        numeric_matrix = engineered[NUMERIC_FEATURES].to_numpy(dtype=float)
        categorical_matrix = self.encoder_.transform(engineered[CATEGORICAL_FEATURES])
        return np.hstack([numeric_matrix, categorical_matrix])

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray(self.feature_names_, dtype=object)

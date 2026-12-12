"""Cleaning rules and the sklearn preprocessing pipeline.

Two kinds of steps live here:

* ``basic_clean`` applies fixed, row-by-row rules that learn nothing from the
  data (fix types, mark impossible values as missing, drop constant columns).
  It is safe to run before the train/test split.
* ``build_preprocessor`` returns transformers that *learn* from data
  (medians, category lists, scaling statistics). They are only ever fitted on
  the training split, inside a Pipeline, so the test set never leaks in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT_COLS = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region"]
NUM_COLS = ["Year", "Engine_Size", "Mileage"]

# Rules for implausible values (see the EDA section of the notebook)
MAX_MILEAGE_KM = 1_000_000   # a few listings claim 4-20 million km
MIN_VALID_PRICE = 5_000      # prices below this are instalments / typos (e.g. 1, 850, 1313 SAR)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed cleaning rules that do not learn anything from the data."""
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        out[c] = out[c].astype("string").str.strip()
    # Constant / identifier columns carry no signal
    out = out.drop(columns=[c for c in ["Link", "Condition"] if c in out.columns])
    if "Price" in out.columns:
        # "Negotiable" means the seller published no price -> missing target
        out["Price"] = pd.to_numeric(out["Price"], errors="coerce").astype(float)
        out.loc[out["Price"] < MIN_VALID_PRICE, "Price"] = np.nan
    if "Mileage" in out.columns:
        out["Mileage"] = pd.to_numeric(out["Mileage"], errors="coerce").astype(float)
        out.loc[out["Mileage"] > MAX_MILEAGE_KM, "Mileage"] = np.nan
    if "Negotiable" in out.columns:
        out["Negotiable"] = out["Negotiable"].astype(str).str.lower().eq("true").astype(int)
    for c in ["Year", "Engine_Size"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    # pandas "string" dtype -> plain object so sklearn handles NA uniformly
    for c in out.columns:
        if str(out[c].dtype) == "string":
            out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill a numeric column with the median of its (Make, Type) group.

    Falls back to the Make median, then the overall median. All medians are
    learned in ``fit`` (training data only). Also adds a 0/1 flag telling the
    model that the value was originally missing.
    """

    def __init__(self, target="Engine_Size", groups=(("Make", "Type"), ("Make",))):
        self.target = target
        self.groups = groups

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.tables_ = [X.groupby(list(g))[self.target].median().dropna() for g in self.groups]
        self.global_ = float(X[self.target].median())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        col = X[self.target].astype(float)
        flag = col.isna().astype(int)
        for g, table in zip(self.groups, self.tables_):
            keys = pd.MultiIndex.from_frame(X[list(g)]) if len(g) > 1 else X[g[0]]
            fill = pd.Series(table.reindex(keys).to_numpy(), index=X.index)
            col = col.fillna(fill)
        X[self.target] = col.fillna(self.global_)
        X[self.target + "_was_missing"] = flag
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_)
        return np.array(names + [self.target + "_was_missing"])


def build_preprocessor(cat_cols, num_cols, log_cols=("Mileage", "Price"), min_frequency=10):
    """ColumnTransformer: impute + log + scale numerics, impute + one-hot categoricals.

    ``min_frequency`` groups rare categories (e.g. car models seen < 10 times)
    into a single "infrequent" column; unseen categories at prediction time
    are mapped there too, so the API never crashes on a new model name.
    """
    log_cols = [c for c in num_cols if c in log_cols]
    plain_cols = [c for c in num_cols if c not in log_cols]
    transformers = []
    if plain_cols:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), plain_cols))
    if log_cols:
        transformers.append(("log", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), log_cols))
    transformers.append(("cat", Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ]), list(cat_cols)))
    ct = ColumnTransformer(transformers, remainder="passthrough", verbose_feature_names_out=False)
    return Pipeline([("engine", GroupMedianImputer()), ("columns", ct)])

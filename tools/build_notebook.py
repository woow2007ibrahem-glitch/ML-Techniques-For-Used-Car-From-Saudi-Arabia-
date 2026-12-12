"""Builds notebooks/AI305_UsedCars_Project.ipynb from the cell list below."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# Optional extra markdown inserted after a tagged cell (filled in after the first run)
EXTRA = {}
extra_file = ROOT / "tools" / "insights.py"
if extra_file.exists():
    ns = {}
    exec(extra_file.read_text(), ns)
    EXTRA = ns["INSIGHTS"]


def insight(tag):
    if tag in EXTRA:
        md(EXTRA[tag])


# ---------------------------------------------------------------------------
md("""
# AI305 – Introduction to Machine Learning · Course Project (Fall 2026)
## Saudi Arabia Used Cars – exploration, price regression, classification

**Group members:** _[Name 1 – ID]_, _[Name 2 – ID]_, _[Name 3 – ID]_, _[Name 4 – ID]_

Notebook outline

1. Setup and loading
2. **Task 1 – Data Exploration Analysis (DEA)**
3. **Task 2 – Price prediction (regression)** – Linear Regression, Decision Tree, Random Forest, SVR, MLP with Grid Search
4. **Task 3 – Classification** – Logistic Regression, Decision Tree, Random Forest, SVM, MLP with Grid Search, for two targets: `Options` and `Gear_Type`
5. Saving the final models used by the Flask API (**Task 4** lives in `app/`)

All shared cleaning / preprocessing code is in `src/carprice/preprocessing.py`, so that the
notebook and the deployed API use exactly the same transformations.
""")

code("""
import sys, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from carprice import basic_clean, build_preprocessor, CAT_COLS, NUM_COLS
from carprice.preprocessing import MAX_MILEAGE_KM, MIN_VALID_PRICE

from sklearn.model_selection import train_test_split, GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
SEED = 42

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
""")

code("""
raw = pd.read_csv(ROOT / "data" / "UsedCarsSA_Unclean_EN.csv")
print("Shape:", raw.shape)
raw.head()
""")

# ---------------------------------------------------------------------------
md("""
# Task 1 – Data Exploration Analysis (DEA)

## 1.1 Structure of the dataset and how it is stored

The data is stored as a single flat **CSV file** (`UsedCarsSA_Unclean_EN.csv`, ~1.9 MB, comma separated,
one header row). An Arabic version of the same listings (`UsedCarsSA_Unclean_Ar.xlsx`) was also provided; it has
the same 8,248 rows and the same columns except `Negotiable`, with Arabic category labels. We work with the English CSV.

**Each row is one used-car advertisement** scraped from the Saudi marketplace *syarah.com*.
""")

code("""
raw.info()
""")

md("""
### Column dictionary

| Column | Type | Meaning |
|---|---|---|
| `Link` | text | URL of the advert on syarah.com (an identifier – not a feature) |
| `Make` | categorical (65 values) | Manufacturer / brand (Toyota, Hyundai, …) |
| `Type` | categorical (435 values) | Car model (Camry, Land Cruiser, …) |
| `Year` | integer | Manufacturing year |
| `Origin` | categorical | Where the car was imported for: `Saudi` (local agency), `Gulf Arabic` (GCC spec), `Other` (imported) |
| `Color` | categorical (15) | Exterior colour |
| `Options` | categorical (3) | Trim level: `Standard`, `Semi Full`, `Full` |
| `Engine_Size` | float (litres) | Engine displacement |
| `Fuel_Type` | categorical (3) | `Gas` (petrol), `Diesel`, `Hybrid` |
| `Gear_Type` | categorical (2) | `Automatic` / `Manual` |
| `Condition` | categorical | Always `Used` |
| `Mileage` | integer (km) | Distance driven |
| `Region` | categorical (27) | Saudi city/region where the car is sold |
| `Price` | text → numeric (SAR) | Asking price, or the word `Negotiable` when no price is published |
| `Negotiable` | boolean | `True` when the seller asks buyers to make an offer (no price) |
""")

md("## 1.2 Data types and values of the categorical features")

code("""
cat_all = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Condition", "Region", "Negotiable"]
summary = pd.DataFrame({
    "dtype": raw[cat_all].dtypes.astype(str),
    "n_unique": raw[cat_all].nunique(),
    "most_frequent": raw[cat_all].agg(lambda s: s.value_counts().index[0]),
    "top_share_%": raw[cat_all].agg(lambda s: round(100 * s.value_counts(normalize=True).iloc[0], 1)),
    "missing": raw[cat_all].isna().sum(),
})
summary["imbalance_ratio (top/rarest)"] = raw[cat_all].agg(lambda s: round(s.value_counts().iloc[0] / s.value_counts().iloc[-1], 1))
summary
""")

code("""
for c in ["Origin", "Options", "Fuel_Type", "Gear_Type", "Condition", "Negotiable", "Color"]:
    print(f"--- {c} ---")
    print(raw[c].value_counts(dropna=False).to_string(), "\\n")
""")

code("""
fig, axes = plt.subplots(3, 3, figsize=(16, 13))
for ax, c in zip(axes.ravel(), ["Origin", "Options", "Fuel_Type", "Gear_Type", "Negotiable", "Color", "Region", "Make", "Type"]):
    vc = raw[c].astype(str).value_counts()
    if len(vc) > 15:
        vc = vc.head(15)
        ax.set_title(f"{c} (top 15 of {raw[c].nunique()})")
    else:
        ax.set_title(c)
    sns.barplot(x=vc.values, y=vc.index, ax=ax, color="#4C72B0")
    ax.set_xlabel("count"); ax.set_ylabel("")
savefig("01_categorical_distributions")
""")

md("""
**Balance of the categorical features**

* `Options` is the most balanced feature (Full ≈ 40 %, Standard ≈ 33 %, Semi Full ≈ 28 %).
* `Origin` is dominated by `Saudi` (≈ 75 %); `Gear_Type` is imbalanced (≈ 86 % Automatic vs 14 % Manual).
* `Fuel_Type` is extremely imbalanced (97.6 % Gas, 173 Diesel, only 24 Hybrid) – a classifier on it would learn little.
* `Condition` has a single value (`Used`) – it carries **no information** and is dropped.
* `Make`, `Type` and `Region` are long-tailed: a few values (Toyota, Riyadh, Land Cruiser…) cover most rows while
  dozens of brands/models appear only once or twice. Rare categories will be grouped into an "infrequent" bucket at encoding time.
* `Negotiable`: 31 % of the adverts publish no price.
""")

md("## 1.3 Descriptive statistics")

code("""
num = raw[["Year", "Engine_Size", "Mileage"]].copy()
num["Price"] = pd.to_numeric(raw["Price"], errors="coerce")
desc = num.describe(percentiles=[.01, .25, .5, .75, .99]).T
desc["skew"] = num.skew()
desc["missing"] = num.isna().sum()
desc.round(2)
""")

md("""
**Implications**

* **Year** – median 2016, 25 % of cars are 2012 or older, but the minimum is 1936. The distribution is left-skewed by a
  handful of classic cars. They are real (not errors), so we keep them.
* **Engine_Size** – 1.0 to 9.0 litres, median 2.7 L; values are plausible but **27 % are missing** – the largest data-quality
  problem. Engine size is strongly tied to the model (a Camry is ~2.5 L, a Yukon ~5.3 L), so we impute it from the median of
  the same Make+Type in the training set.
* **Mileage** – median ≈ 102 k km but the mean (149 k) and max (20,000,000 km) reveal extreme right skew. Values above
  1,000,000 km are physically implausible and are treated as missing. We use `log(1+Mileage)` in the models.
* **Price** – only 5,652 rows have a numeric price. Median 58,000 SAR, mean 78,500 SAR, max 1.15 M SAR: strongly right-skewed
  (skew ≈ 4). We will model `log(Price)`, which makes the target close to normal and stops a few luxury cars dominating the loss.
  The minimum is 0 and there are dozens of prices below 5,000 SAR (1, 500, 850, 1,313 …) which are not credible car prices
  (they look like monthly instalments or placeholders).
""")

code("""
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
p = num["Price"].dropna()
for i, c in enumerate(["Year", "Engine_Size", "Mileage", "Price"]):
    sns.histplot(num[c].dropna(), bins=50, ax=axes[0, i], color="#4C72B0")
    axes[0, i].set_title(f"{c} (raw)")
sns.histplot(num["Year"][num["Year"] >= 1990], bins=33, ax=axes[1, 0], color="#55A868"); axes[1, 0].set_title("Year ≥ 1990")
sns.boxplot(x=num["Engine_Size"], ax=axes[1, 1], color="#55A868"); axes[1, 1].set_title("Engine_Size box plot")
sns.histplot(np.log1p(num["Mileage"][num["Mileage"] <= MAX_MILEAGE_KM]), bins=50, ax=axes[1, 2], color="#55A868"); axes[1, 2].set_title("log(1+Mileage), ≤ 1M km")
sns.histplot(np.log1p(p[p >= MIN_VALID_PRICE]), bins=50, ax=axes[1, 3], color="#55A868"); axes[1, 3].set_title("log(1+Price), ≥ 5k SAR")
savefig("02_numeric_distributions")
""")

md("## 1.4 Data quality issues")

code("""
issues = {
    "rows": len(raw),
    "exact duplicate rows (incl. Link)": int(raw.duplicated().sum()),
    "duplicate adverts (same content, ignoring Link)": int(raw.drop(columns="Link").duplicated().sum()),
    "Price = 'Negotiable' (no price)": int((raw["Price"] == "Negotiable").sum()),
    "Price == 0": int((num["Price"] == 0).sum()),
    f"0 < Price < {MIN_VALID_PRICE:,} SAR": int(((num["Price"] > 0) & (num["Price"] < MIN_VALID_PRICE)).sum()),
    f"Mileage > {MAX_MILEAGE_KM:,} km": int((raw["Mileage"] > MAX_MILEAGE_KM).sum()),
    "Mileage < 1,000 km (nearly new, plausible)": int((raw["Mileage"] < 1000).sum()),
    "Year < 1980 (classic cars, plausible)": int((raw["Year"] < 1980).sum()),
    "Condition constant": raw["Condition"].nunique() == 1,
}
display(pd.Series(issues, name="count").to_frame())
missing = raw.isna().sum().to_frame("missing"); missing["%"] = (100 * missing["missing"] / len(raw)).round(2)
missing[missing["missing"] > 0]
""")

code("""
# Are the missing values scattered or concentrated in the same rows?
miss = raw[["Origin", "Options", "Gear_Type", "Engine_Size"]].isna()
print("Rows missing Origin AND Options AND Gear_Type:", int(miss[["Origin", "Options", "Gear_Type"]].all(axis=1).sum()))
miss.astype(int).corr().round(2)
""")

code("""
# Spelling / labelling inconsistencies in the free-text model names
print(sorted([t for t in raw["Type"].unique() if any(k in t.lower() for k in ["sant", "senta", "furn", "land"])]))
print("Models seen only once:", (raw["Type"].value_counts() == 1).sum(), "of", raw["Type"].nunique())
print("Makes seen < 5 times:", (raw["Make"].value_counts() < 5).sum(), "of", raw["Make"].nunique())
""")

md("""
**Summary of issues and the decision taken for each**

| Issue | Decision |
|---|---|
| `Link` is an identifier, `Condition` is constant | Drop both columns |
| 69 duplicated adverts (same car re-posted with a different link) | Drop duplicates **before** splitting – otherwise the same car could appear in train and test and inflate scores |
| `Price` stored as text with the word `Negotiable` (2,596 rows) | Convert to numeric; `Negotiable` → missing price (this is the "Price = 0" case of the original Kaggle file) |
| Price = 0 or < 5,000 SAR (97 rows) | Treated as invalid prices (missing) |
| Mileage > 1,000,000 km (≈ 45 rows, up to 20 M km) | Set to missing, then imputed with the training median |
| Missing `Engine_Size` (27 %) | Impute with the training median of the same Make+Type → Make → global, plus a `was_missing` flag |
| Missing `Origin`, `Options`, `Gear_Type` (≈ 1 % each) | Separate category `Unknown` (rows with a missing **target** are dropped in Task 3) |
| Long-tailed `Make`/`Type`/`Region` | One-hot encoding with rare categories (< 10 training rows) grouped into "infrequent" |
| Skewed `Price` and `Mileage` | Log transform |

Only the fixed rules (type conversion, flagging impossible values, dropping duplicates) are applied to the whole dataset.
Every rule that *learns* from data (medians, category lists, scaling) is fitted **only on the training split** inside a
scikit-learn `Pipeline`.
""")

code("""
df = basic_clean(raw)
n0 = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n0 - len(df)} duplicate adverts -> {len(df)} rows")
print("Rows with a valid price:", df["Price"].notna().sum())
df.head()
""")

md("## 1.5 Correlation between Price and the numerical features")

code("""
priced = df[df["Price"].notna()].copy()
priced["log_Price"] = np.log(priced["Price"])
priced["log_Mileage"] = np.log1p(priced["Mileage"])
cols = ["Price", "log_Price", "Year", "Engine_Size", "Mileage", "log_Mileage"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
sns.heatmap(priced[cols].corr(method="pearson"), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[0])
axes[0].set_title("Pearson correlation")
sns.heatmap(priced[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[1])
axes[1].set_title("Spearman (rank) correlation")
savefig("03_correlation")
corr_tbl = pd.DataFrame({
    "pearson_vs_Price": priced[["Year", "Engine_Size", "Mileage"]].corrwith(priced["Price"]),
    "pearson_vs_logPrice": priced[["Year", "Engine_Size", "log_Mileage"]].rename(columns={"log_Mileage": "Mileage"}).corrwith(priced["log_Price"]),
    "spearman_vs_Price": priced[["Year", "Engine_Size", "Mileage"]].corrwith(priced["Price"], method="spearman"),
}).round(3)
corr_tbl.to_csv(RES / "price_correlations.csv")
corr_tbl
""")
insight("corr")

md("## 1.6 How each feature affects the Price")

code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
s = priced.sample(min(3000, len(priced)), random_state=SEED)
sns.scatterplot(data=s, x="Year", y="Price", alpha=.35, ax=axes[0], s=15); axes[0].set_yscale("log")
sns.scatterplot(data=s, x="Mileage", y="Price", alpha=.35, ax=axes[1], s=15); axes[1].set_yscale("log"); axes[1].set_xscale("symlog")
sns.boxplot(data=priced.assign(E=priced["Engine_Size"].round()), x="E", y="Price", ax=axes[2], color="#8172B2", showfliers=False)
axes[2].set_xlabel("Engine_Size (rounded, L)"); axes[2].set_yscale("log")
for a in axes: a.set_ylabel("Price (SAR, log scale)")
savefig("04_numeric_vs_price")
""")

code("""
fig, axes = plt.subplots(2, 3, figsize=(19, 10))
def box(col, ax, top=None, order_by_median=True):
    d = priced.copy()
    if top:
        keep = d[col].value_counts().head(top).index
        d = d[d[col].isin(keep)]
    order = d.groupby(col)["Price"].median().sort_values(ascending=False).index
    sns.boxplot(data=d, y=col, x="Price", order=order, ax=ax, showfliers=False, color="#4C72B0")
    ax.set_xscale("log"); ax.set_xlabel("Price (SAR, log)"); ax.set_ylabel("")
    ax.set_title(f"Price by {col}" + (f" (top {top})" if top else ""))
box("Options", axes[0, 0]); box("Origin", axes[0, 1]); box("Gear_Type", axes[0, 2])
box("Fuel_Type", axes[1, 0]); box("Make", axes[1, 1], top=15); box("Region", axes[1, 2], top=12)
savefig("05_categorical_vs_price")
""")

code("""
# Strength of each feature's effect on log(Price): R² of a one-feature model (eta² for categoricals)
def eta_squared(cat, y):
    d = pd.DataFrame({"c": cat.fillna("Unknown").astype(str), "y": y})
    grand = d["y"].mean()
    ss_between = d.groupby("c")["y"].agg(lambda g: len(g) * (g.mean() - grand) ** 2).sum()
    return ss_between / ((d["y"] - grand) ** 2).sum()

y = priced["log_Price"]
effect = {c: eta_squared(priced[c], y) for c in CAT_COLS}
for c in ["Year", "Engine_Size", "log_Mileage"]:
    ok = priced[c].notna()
    effect[c] = np.corrcoef(priced.loc[ok, c], y[ok])[0, 1] ** 2
effect["Color"] = eta_squared(priced["Color"], y)
effect = pd.Series(effect).sort_values(ascending=False).rename("share of log-price variance explained")
effect.round(3).to_csv(RES / "price_effect_strength.csv")
plt.figure(figsize=(8, 4.5)); sns.barplot(x=effect.values, y=effect.index, color="#C44E52")
plt.title("How much of log(Price) each feature explains on its own"); plt.xlabel("η² / r²")
savefig("06_price_effect_strength")
effect.round(3)
""")
insight("effects")

md("""
## 1.7 Each categorical feature as a target – which features separate its classes?

For every categorical feature we treat it as the class label and measure how well each remaining feature
distinguishes its categories:

* **Cramér's V** (0 = no association, 1 = perfect) between two categorical features, computed on rows where both values are known (the ~1 % of rows with missing Origin/Options/Gear_Type are mostly the *same* rows, which would otherwise create a fake association);
* **η (correlation ratio)** for a numerical feature vs the categorical target (how much of the numeric variance is explained by the class).

`Type` is excluded as a target because it has 435 classes (and it determines `Make` exactly); `Condition` is constant.
""")

code("""
from scipy.stats import chi2_contingency

def cramers_v(a, b):
    d = pd.DataFrame({"a": a, "b": b}).dropna()   # only rows where both values are known
    t = pd.crosstab(d["a"].astype(str), d["b"].astype(str))
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    chi2 = chi2_contingency(t, correction=False)[0]
    n = t.values.sum(); r, k = t.shape
    # bias-corrected (Bergsma 2013)
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_ = r - (r - 1) ** 2 / (n - 1); k_ = k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(1e-12, min(k_ - 1, r_ - 1)))

def corr_ratio(cat, x):
    ok = x.notna() & cat.notna()
    return np.sqrt(eta_squared(cat[ok].astype(str), x[ok]))

dfa = df.copy()
dfa["log_Price"] = np.log(dfa["Price"])
dfa["log_Mileage"] = np.log1p(dfa["Mileage"])
targets = ["Make", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region", "Negotiable"]
feats_c = ["Make", "Type", "Origin", "Color", "Options", "Fuel_Type", "Gear_Type", "Region", "Negotiable"]
feats_n = ["Year", "Engine_Size", "log_Mileage", "log_Price"]
assoc = pd.DataFrame(index=targets, columns=feats_c + feats_n, dtype=float)
for t in targets:
    for f in feats_c:
        if f != t:
            assoc.loc[t, f] = cramers_v(dfa[t], dfa[f])
    for f in feats_n:
        if not (t == "Negotiable" and f == "log_Price"):
            assoc.loc[t, f] = corr_ratio(dfa[t], dfa[f])
assoc.round(3).to_csv(RES / "categorical_target_association.csv")
plt.figure(figsize=(14, 6))
sns.heatmap(assoc.astype(float), annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, cbar_kws={"label": "Cramér's V / η"})
plt.ylabel("target (class label)"); plt.xlabel("feature")
plt.title("How well each feature separates the categories of each categorical target")
savefig("07_categorical_target_association")
best = assoc.apply(lambda r: ", ".join(f"{k} ({v:.2f})" for k, v in r.dropna().sort_values(ascending=False).head(3).items()), axis=1)
best.to_frame("three most discriminative features")
""")

code("""
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
d = dfa.dropna(subset=["Options"])
sns.boxplot(data=d, x="Options", y="log_Price", ax=axes[0, 0], order=["Standard", "Semi Full", "Full"]); axes[0, 0].set_title("Options vs log(Price)")
sns.boxplot(data=d, x="Options", y="Engine_Size", ax=axes[0, 1], order=["Standard", "Semi Full", "Full"]); axes[0, 1].set_title("Options vs Engine_Size")
sns.boxplot(data=d, x="Options", y="Year", ax=axes[0, 2], order=["Standard", "Semi Full", "Full"]); axes[0, 2].set_title("Options vs Year"); axes[0, 2].set_ylim(1995, 2023)
d = dfa.dropna(subset=["Gear_Type"])
sns.boxplot(data=d, x="Gear_Type", y="Year", ax=axes[1, 0]); axes[1, 0].set_title("Gear_Type vs Year"); axes[1, 0].set_ylim(1980, 2023)
sns.boxplot(data=d, x="Gear_Type", y="Engine_Size", ax=axes[1, 1]); axes[1, 1].set_title("Gear_Type vs Engine_Size")
top = d["Make"].value_counts().head(10).index
share = d[d["Make"].isin(top)].groupby("Make")["Gear_Type"].apply(lambda s: (s == "Manual").mean()).sort_values()
sns.barplot(x=share.values, y=share.index, ax=axes[1, 2], color="#DD8452"); axes[1, 2].set_title("Share of Manual cars by Make (top 10)")
savefig("08_targets_options_gear")
""")
insight("assoc")

# ---------------------------------------------------------------------------
md("""
# Task 2 – Price prediction (regression)

### Decision about the samples without a valid price
In this version of the dataset the "Price = 0" adverts appear as the text `Negotiable` (2,596 rows, exactly the rows with
`Negotiable = True`), plus one literal 0 and 96 implausible prices below 5,000 SAR.
**We remove all of them from the regression data.** A price of 0 is not the price of the car: it means "no price published".
Keeping them would teach the model that some cars are free, and replacing them by an imputed value would mean training on
targets we invented. They are not wasted: (1) they stay in the dataset for Task 3, where `Price` is only an input; and
(2) the trained regressor can be used to *suggest* a price for exactly these negotiable listings, which is a useful product feature.

### Feature choice
Inputs: `Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region`.

* `Year`, `Mileage`, `Make`, `Type`, `Engine_Size`, `Options` are the main price drivers found in Task 1.
* `Origin`, `Gear_Type`, `Fuel_Type`, `Region`, `Color` have weaker but non-zero effects; the tree models can ignore them and
  Linear Regression benefits from them, so we keep them (grid search controls over-fitting).
* Dropped: `Link` (identifier), `Condition` (constant), `Negotiable` (always False once negotiable rows are removed – it would leak the target's absence).

### Preprocessing (fitted on the training split only)
Engine size → Make/Type median imputation + missing flag; Year → median imputation + standardisation; Mileage → median imputation,
log, standardisation; categoricals → `Unknown` for missing + one-hot with rare categories grouped. Target → `log(Price)` then standardised
(`TransformedTargetRegressor`), and predictions are transformed back to SAR before computing MAE/RMSE/R².
""")

code("""
REG_FEATURES = ["Make", "Type", "Year", "Origin", "Color", "Options", "Engine_Size", "Fuel_Type", "Gear_Type", "Mileage", "Region"]
reg_df = df[df["Price"].notna()].reset_index(drop=True)
X = reg_df[REG_FEATURES]; y = reg_df["Price"]
# Stratify on price deciles so train and test cover the same price range
strata = pd.qcut(np.log(y), 10, labels=False)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=strata)
print("train:", Xr_tr.shape, " test:", Xr_te.shape)
print("train price median %.0f | test price median %.0f" % (yr_tr.median(), yr_te.median()))
""")

code("""
reg_cat = [c for c in REG_FEATURES if c in CAT_COLS]
reg_num = [c for c in REG_FEATURES if c in NUM_COLS]

def make_regressor(model):
    pipe = Pipeline([("prep", build_preprocessor(reg_cat, reg_num)), ("model", model)])
    target_tf = Pipeline([("log", FunctionTransformer(np.log, inverse_func=np.exp)), ("scale", StandardScaler())])
    return TransformedTargetRegressor(regressor=pipe, transformer=target_tf)

P = "regressor__"   # prefix for grid parameters
MF = P + "prep__columns__cat__onehot__min_frequency"
reg_grids = {
    "Linear Regression": (LinearRegression(), {
        P + "model__fit_intercept": [True, False], MF: [5, 10, 20, 40]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=SEED), {
        P + "model__max_depth": [8, 12, 16, 24, None],
        P + "model__min_samples_leaf": [1, 3, 5, 10],
        P + "model__max_features": [None, 0.5]}),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), {
        P + "model__max_features": [0.2, 0.4, 0.7],
        P + "model__min_samples_leaf": [1, 2],
        P + "model__max_depth": [None, 25]}),
    "SVR": (SVR(), {
        P + "model__C": [1, 3, 10],
        P + "model__epsilon": [0.05, 0.1, 0.2],
        P + "model__gamma": ["scale", 0.01]}),
    "MLP": (MLPRegressor(max_iter=800, early_stopping=True, n_iter_no_change=25, random_state=SEED), {
        P + "model__hidden_layer_sizes": [(64,), (128, 64), (256, 128)],
        P + "model__alpha": [1e-4, 1e-2, 1e-1, 1.0],
        P + "model__learning_rate_init": [1e-3]}),
}

def reg_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred),
            "MAPE_%": 100 * np.mean(np.abs(y_true - y_pred) / y_true)}

cv5 = KFold(5, shuffle=True, random_state=SEED)
reg_results, reg_best, reg_preds = [], {}, {}

dummy = make_regressor(DummyRegressor(strategy="median")).fit(Xr_tr, yr_tr)
reg_results.append({"model": "Baseline (median)", "best_params": "-", "CV_R2": np.nan,
                    **{f"train_{k}": v for k, v in reg_metrics(yr_tr, dummy.predict(Xr_tr)).items() if k == "R2"},
                    **reg_metrics(yr_te, dummy.predict(Xr_te)), "fit_s": 0})

for name, (model, grid) in reg_grids.items():
    t0 = time.time()
    gs = GridSearchCV(make_regressor(model), grid, cv=cv5, scoring="r2", n_jobs=-1, refit=True)
    gs.fit(Xr_tr, yr_tr)
    secs = time.time() - t0
    pred = gs.predict(Xr_te); reg_preds[name] = pred; reg_best[name] = gs.best_estimator_
    params = {k.replace(P, "").replace("model__", "").replace("prep__columns__cat__onehot__", ""): v for k, v in gs.best_params_.items()}
    row = {"model": name, "best_params": params, "CV_R2": gs.best_score_,
           "train_R2": r2_score(yr_tr, gs.predict(Xr_tr)), **reg_metrics(yr_te, pred), "fit_s": secs,
           "n_candidates": len(gs.cv_results_["params"])}
    reg_results.append(row)
    print(f"{name:18s} CV R2={gs.best_score_:.3f}  test R2={row['R2']:.3f}  MAE={row['MAE']:,.0f}  ({secs:.0f}s)  {params}")

reg_table = pd.DataFrame(reg_results).set_index("model")
reg_table.to_csv(RES / "regression_results.csv")
reg_table[["CV_R2", "train_R2", "R2", "MAE", "RMSE", "MSE", "MAPE_%", "fit_s"]].style.format({
    "CV_R2": "{:.3f}", "train_R2": "{:.3f}", "R2": "{:.3f}", "MAE": "{:,.0f}", "RMSE": "{:,.0f}", "MSE": "{:.3e}", "MAPE_%": "{:.1f}", "fit_s": "{:.0f}"})
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
t = reg_table.drop(index="Baseline (median)")
for ax, m in zip(axes, ["R2", "MAE", "RMSE"]):
    sns.barplot(x=t[m].values, y=t.index, ax=ax, color="#4C72B0")
    ax.set_title(f"Test {m}" + (" (SAR)" if m != "R2" else "")); ax.set_ylabel("")
    for i, v in enumerate(t[m].values):
        ax.text(v, i, f" {v:.3f}" if m == "R2" else f" {v:,.0f}", va="center")
savefig("09_regression_comparison")
""")
insight("reg_results")

code("""
best_reg_name = reg_table.drop(index="Baseline (median)")["R2"].idxmax()
best_reg = reg_best[best_reg_name]
pred = reg_preds[best_reg_name]
print("Best regression model:", best_reg_name)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].scatter(yr_te, pred, alpha=.35, s=12)
lim = [4000, 1.3e6]; axes[0].plot(lim, lim, "r--"); axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("Actual price (SAR)"); axes[0].set_ylabel("Predicted price (SAR)"); axes[0].set_title(f"{best_reg_name}: predicted vs actual (test)")
res_log = np.log(pred) - np.log(yr_te)
sns.histplot(res_log, bins=60, ax=axes[1]); axes[1].set_title("Residuals: log(pred) − log(actual)"); axes[1].axvline(0, color="r", ls="--")
savefig("10_best_regressor_pred_vs_actual")
""")

code("""
# Feature importance of the best tree-based model (impurity-based, aggregated back to the original columns)
rf = reg_best["Random Forest"].regressor_
names = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
def base(n):
    for c in REG_FEATURES + ["Engine_Size_was_missing"]:
        if n == c or n.startswith(c + "_"):
            return "Engine_Size" if c == "Engine_Size_was_missing" else c
    return n
agg = imp.groupby(imp.index.map(base)).sum().sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(x=agg.values, y=agg.index, ax=axes[0], color="#55A868"); axes[0].set_title("Random Forest importance (per original feature)")
top = imp.sort_values(ascending=False).head(15)
sns.barplot(x=top.values, y=top.index, ax=axes[1], color="#55A868"); axes[1].set_title("Top 15 encoded columns")
savefig("11_rf_feature_importance")
agg.round(3).to_csv(RES / "rf_feature_importance.csv")
agg.round(3)
""")

md("### Error analysis – where does the best regressor fail?")

code("""
ea = Xr_te.copy()
ea["actual"] = yr_te.values; ea["pred"] = pred
ea["abs_err"] = (ea["pred"] - ea["actual"]).abs()
ea["pct_err"] = 100 * ea["abs_err"] / ea["actual"]
train_type_counts = Xr_tr["Type"].value_counts()
ea["type_train_count"] = ea["Type"].map(train_type_counts).fillna(0).astype(int)
ea["engine_missing"] = ea["Engine_Size"].isna()
ea["price_band"] = pd.cut(ea["actual"], [0, 30e3, 60e3, 100e3, 200e3, 2e6], labels=["<30k", "30-60k", "60-100k", "100-200k", ">200k"])
ea["model_rarity"] = pd.cut(ea["type_train_count"], [-1, 0, 9, 49, 1e6], labels=["unseen", "1-9", "10-49", "50+"])
by_band = ea.groupby("price_band", observed=True).agg(n=("actual", "size"), MAE=("abs_err", "mean"), median_pct_err=("pct_err", "median"))
by_rare = ea.groupby("model_rarity", observed=True).agg(n=("actual", "size"), MAE=("abs_err", "mean"), median_pct_err=("pct_err", "median"))
by_eng = ea.groupby("engine_missing").agg(n=("actual", "size"), median_pct_err=("pct_err", "median"))
by_origin = ea.groupby("Origin", dropna=False).agg(n=("actual", "size"), median_pct_err=("pct_err", "median"))
display(by_band.round(1), by_rare.round(1), by_eng.round(1), by_origin.round(1))
for n_, t_ in [("by_price_band", by_band), ("by_model_rarity", by_rare), ("by_engine_missing", by_eng), ("by_origin", by_origin)]:
    t_.round(2).to_csv(RES / f"reg_error_{n_}.csv")
worst = ea.sort_values("pct_err", ascending=False).head(12)[["Make", "Type", "Year", "Mileage", "Options", "Origin", "actual", "pred", "pct_err", "type_train_count"]]
worst.to_csv(RES / "reg_worst_cases.csv")
worst.round(0)
""")
insight("reg_errors")

# ---------------------------------------------------------------------------
md("""
# Task 3 – Classification

We train the five classifiers on **two categorical targets**:

1. **`Options`** (Standard / Semi Full / Full) – the trim level. It is the most balanced categorical feature and has real business
   value: a buyer or the marketplace could flag adverts whose stated trim is inconsistent with their price.
2. **`Gear_Type`** (Automatic / Manual) – binary and **imbalanced (≈ 86 / 14 %)**, which lets us practise imbalance handling.

Why not the others? `Fuel_Type` has only 24 Hybrid rows (too few to learn), `Make`/`Region` have dozens of classes with a few
examples each, `Color` is almost unrelated to the other features (Task 1.7) and `Condition` is constant.

### Input features
For both targets all other descriptive columns are used: `Make, Type, Year, Origin, Color, Engine_Size, Fuel_Type, Mileage, Region,
Price, Negotiable` + the other target (`Gear_Type` when predicting Options and vice-versa).
`Price` is the single best separator of `Options` (Task 1.7) – it is missing for negotiable adverts, so it is imputed with the
training median and the `Negotiable` flag tells the model when that happened. Rows whose **target** is missing are removed.

### Imbalance handling
* Models with `class_weight`: Logistic Regression, Decision Tree, Random Forest, SVM → `class_weight="balanced"`.
* MLP has no `class_weight`, so we pass **balanced sample weights** (`compute_sample_weight("balanced")`) to `fit`.
* Splits are **stratified**, and grid search optimises **macro-F1** (not accuracy), so minority classes count as much as the majority.
""")

code("""
CLS_BASE = ["Make", "Type", "Year", "Origin", "Color", "Engine_Size", "Fuel_Type", "Mileage", "Region", "Price", "Negotiable"]
cv5s = StratifiedKFold(5, shuffle=True, random_state=SEED)
Q = "model__"
MFc = "prep__columns__cat__onehot__min_frequency"

def cls_grids():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=3000, class_weight="balanced"), {
            Q + "C": [0.01, 0.1, 1, 10], MFc: [10, 30]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {
            Q + "max_depth": [6, 10, 15, None], Q + "min_samples_leaf": [1, 5, 10, 20], Q + "criterion": ["gini", "entropy"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1), {
            Q + "max_features": ["sqrt", 0.3], Q + "min_samples_leaf": [1, 3, 5], Q + "max_depth": [None, 20]}),
        "SVM": (SVC(class_weight="balanced"), {
            Q + "C": [0.3, 1, 3, 10], Q + "gamma": ["scale", 0.01], Q + "kernel": ["rbf"]}),
        "MLP": (MLPClassifier(max_iter=600, early_stopping=True, n_iter_no_change=20, random_state=SEED), {
            Q + "hidden_layer_sizes": [(64,), (128, 64)], Q + "alpha": [1e-3, 1e-2, 1e-1, 1.0]}),
    }

def cls_metrics(y_true, y_pred):
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ["macro", "weighted"]:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r, f"F1_{avg}": f})
    return out

def run_classification(target, labels):
    feats = CLS_BASE + [c for c in ["Options", "Gear_Type"] if c != target]
    d = df.dropna(subset=[target]).reset_index(drop=True)
    X, y = d[feats], d[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    print(f"Target {target}: train {X_tr.shape}, test {X_te.shape}")
    print("class shares (train):", y_tr.value_counts(normalize=True).round(3).to_dict())
    cat = [c for c in feats if c in CAT_COLS]
    numc = [c for c in feats if c in NUM_COLS + ["Price"]]
    sw = compute_sample_weight("balanced", y_tr)
    results, best, preds = [], {}, {}
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    results.append({"model": "Baseline (majority)", "best_params": "-", "CV_F1_macro": np.nan, "train_F1_macro": np.nan,
                    **cls_metrics(y_te, dummy.predict(X_te)), "fit_s": 0})
    for name, (model, grid) in cls_grids().items():
        pipe = Pipeline([("prep", build_preprocessor(cat, numc)), ("model", model)])
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=cv5s, scoring="f1_macro", n_jobs=-1)
        fit_kw = {"model__sample_weight": sw} if name == "MLP" else {}
        gs.fit(X_tr, y_tr, **fit_kw)
        secs = time.time() - t0
        p = gs.predict(X_te); preds[name] = p; best[name] = gs.best_estimator_
        params = {k.replace(Q, "").replace("prep__columns__cat__onehot__", ""): v for k, v in gs.best_params_.items()}
        row = {"model": name, "best_params": params, "CV_F1_macro": gs.best_score_,
               "train_F1_macro": precision_recall_fscore_support(y_tr, gs.predict(X_tr), average="macro", zero_division=0)[2],
               **cls_metrics(y_te, p), "fit_s": secs, "n_candidates": len(gs.cv_results_["params"])}
        results.append(row)
        print(f"  {name:20s} CV F1={gs.best_score_:.3f} test F1_macro={row['F1_macro']:.3f} acc={row['accuracy']:.3f} ({secs:.0f}s) {params}")
    table = pd.DataFrame(results).set_index("model")
    table.to_csv(RES / f"classification_{target}_results.csv")
    # confusion matrices
    fig, axes = plt.subplots(1, 5, figsize=(26, 5))
    for ax, (name, p) in zip(axes, preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_te, p, labels=labels), display_labels=labels).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\\nF1-macro={table.loc[name, 'F1_macro']:.3f}")
    savefig(f"12_confusion_{target}")
    return dict(table=table, best=best, preds=preds, X_te=X_te, y_te=y_te, X_tr=X_tr, y_tr=y_tr, feats=feats)

fmt = {c: "{:.3f}" for c in ["CV_F1_macro", "train_F1_macro", "accuracy", "precision_macro", "recall_macro", "F1_macro",
                             "precision_weighted", "recall_weighted", "F1_weighted"]}
fmt["fit_s"] = "{:.0f}"
show_cols = list(fmt)
""")

md("## 3.1 Target 1 – `Options`")

code("""
opt = run_classification("Options", ["Standard", "Semi Full", "Full"])
opt["table"][show_cols].style.format(fmt, na_rep="-")
""")

code("""
best_opt_name = opt["table"].drop(index="Baseline (majority)")["F1_macro"].idxmax()
print("Best Options classifier:", best_opt_name)
print(classification_report(opt["y_te"], opt["preds"][best_opt_name], digits=3))
pd.DataFrame(classification_report(opt["y_te"], opt["preds"][best_opt_name], output_dict=True)).T.round(3).to_csv(RES / "options_best_report.csv")
""")
insight("opt_results")

md("## 3.2 Target 2 – `Gear_Type` (imbalanced)")

code("""
gear = run_classification("Gear_Type", ["Automatic", "Manual"])
gear["table"][show_cols].style.format(fmt, na_rep="-")
""")

code("""
best_gear_name = gear["table"].drop(index="Baseline (majority)")["F1_macro"].idxmax()
print("Best Gear_Type classifier:", best_gear_name)
print(classification_report(gear["y_te"], gear["preds"][best_gear_name], digits=3))
pd.DataFrame(classification_report(gear["y_te"], gear["preds"][best_gear_name], output_dict=True)).T.round(3).to_csv(RES / "gear_best_report.csv")
""")

code("""
# Effect of imbalance handling: same best model type re-trained WITHOUT class weights
from sklearn.base import clone
nb = clone(gear["best"][best_gear_name])
mdl = nb.named_steps["model"]
if hasattr(mdl, "class_weight"):
    nb.set_params(model__class_weight=None)
    nb.fit(gear["X_tr"], gear["y_tr"])
else:
    nb.fit(gear["X_tr"], gear["y_tr"])   # MLP without sample weights
p_nb = nb.predict(gear["X_te"])
cmp = pd.DataFrame({
    "balanced (ours)": cls_metrics(gear["y_te"], gear["preds"][best_gear_name]),
    "no balancing": cls_metrics(gear["y_te"], p_nb)}).T
cmp["recall_Manual"] = [
    precision_recall_fscore_support(gear["y_te"], gear["preds"][best_gear_name], labels=["Manual"], zero_division=0)[1][0],
    precision_recall_fscore_support(gear["y_te"], p_nb, labels=["Manual"], zero_division=0)[1][0]]
cmp.round(3).to_csv(RES / "gear_imbalance_effect.csv")
cmp.round(3)
""")
insight("gear_results")

code("""
fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
for ax, (tname, r) in zip(axes, [("Options", opt), ("Gear_Type", gear)]):
    t = r["table"].drop(index="Baseline (majority)")[["accuracy", "precision_macro", "recall_macro", "F1_macro"]]
    t.plot.barh(ax=ax, width=.8); ax.set_xlim(0, 1); ax.set_title(f"{tname} – test metrics (macro)"); ax.legend(loc="lower right", fontsize=8)
savefig("13_classification_comparison")
""")

md("### Error analysis – which cars are misclassified?")

code("""
def cls_error_analysis(r, best_name, target):
    e = r["X_te"].copy(); e["true"] = r["y_te"].values; e["pred"] = r["preds"][best_name]
    e["wrong"] = e["true"] != e["pred"]
    pairs = e[e["wrong"]].groupby(["true", "pred"]).size().sort_values(ascending=False).rename("count")
    by_neg = e.groupby("Negotiable")["wrong"].mean().rename("error_rate")
    tc = r["X_tr"]["Type"].value_counts()
    e["model_rarity"] = pd.cut(e["Type"].map(tc).fillna(0), [-1, 0, 9, 49, 1e6], labels=["unseen", "1-9", "10-49", "50+"])
    by_rare = e.groupby("model_rarity", observed=True)["wrong"].agg(["size", "mean"]).rename(columns={"mean": "error_rate"})
    pairs.to_csv(RES / f"{target}_confused_pairs.csv"); by_rare.round(3).to_csv(RES / f"{target}_error_by_rarity.csv")
    by_neg.round(3).to_csv(RES / f"{target}_error_by_negotiable.csv")
    display(pairs.to_frame(), by_neg.round(3).to_frame(), by_rare.round(3))
    return e

e_opt = cls_error_analysis(opt, best_opt_name, "Options")
e_opt[e_opt["wrong"]].sample(8, random_state=SEED)[["Make", "Type", "Year", "Engine_Size", "Price", "true", "pred"]]
""")

code("""
e_gear = cls_error_analysis(gear, best_gear_name, "Gear_Type")
e_gear[e_gear["wrong"]].head(10)[["Make", "Type", "Year", "Engine_Size", "Mileage", "Price", "true", "pred"]]
""")
insight("cls_errors")

# ---------------------------------------------------------------------------
md("""
# Saving the final models (used by the Flask API – Task 4)

The API exposes the best regression model and the best classification model (the classifier with the highest test macro-F1 over the two targets – `Gear_Type`, Random Forest). The best `Options` model is saved too. Each saved file is the **whole pipeline**
(cleaning-aware preprocessing + model), so the API only needs to receive raw feature values.
""")

code("""
joblib.dump(best_reg, MODELS / "best_regressor.joblib", compress=3)
joblib.dump(opt["best"][best_opt_name], MODELS / "best_classifier_options.joblib", compress=3)
joblib.dump(gear["best"][best_gear_name], MODELS / "best_classifier_gear.joblib", compress=3)

def clean_params(p):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()} if isinstance(p, dict) else p

def cls_meta(r, name, target, classes, fname):
    return {"target": target, "model": name, "file": fname, "features": r["feats"], "classes": classes,
            "test_metrics": {k: float(r["table"].loc[name, k]) for k in ["accuracy", "precision_macro", "recall_macro", "F1_macro"]},
            "best_params": clean_params(r["table"].loc[name, "best_params"])}

gear_meta = cls_meta(gear, best_gear_name, "Gear_Type", ["Automatic", "Manual"], "best_classifier_gear.joblib")
opt_meta = cls_meta(opt, best_opt_name, "Options", ["Standard", "Semi Full", "Full"], "best_classifier_options.joblib")
# The API serves the classifier with the highest test macro-F1 across the two targets
served, other = (gear_meta, opt_meta) if gear_meta["test_metrics"]["F1_macro"] >= opt_meta["test_metrics"]["F1_macro"] else (opt_meta, gear_meta)
meta = {
    "regression": {"model": best_reg_name, "file": "best_regressor.joblib", "features": REG_FEATURES, "target": "Price",
                   "test_metrics": {k: float(reg_table.loc[best_reg_name, k]) for k in ["MAE", "RMSE", "MSE", "R2"]},
                   "best_params": clean_params(reg_table.loc[best_reg_name, "best_params"])},
    "classification": served,
    "classification_other_target": other,
}
(MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
print(json.dumps(meta, indent=2, default=str))
""")

code("""
# Sanity check: reload and predict on one raw example, exactly like the API will
reg = joblib.load(MODELS / "best_regressor.joblib")
clf = joblib.load(MODELS / "best_classifier_options.joblib")
clf_gear = joblib.load(MODELS / "best_classifier_gear.joblib")
sample = pd.DataFrame([{"Make": "Toyota", "Type": "Camry", "Year": 2018, "Origin": "Saudi", "Color": "White",
                        "Options": "Semi Full", "Engine_Size": 2.5, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
                        "Mileage": 90000, "Region": "Riyadh", "Price": 70000, "Negotiable": 0}])
print("Predicted price: %.0f SAR" % reg.predict(sample[REG_FEATURES])[0])
print("Predicted options:", clf.predict(sample[opt["feats"]])[0], dict(zip(clf.classes_, clf.predict_proba(sample[opt["feats"]])[0].round(3))))
print("Predicted gear type:", clf_gear.predict(sample[gear["feats"]])[0], dict(zip(clf_gear.classes_, clf_gear.predict_proba(sample[gear["feats"]])[0].round(3))))
""")

md("## Overall conclusions")
insight("final")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "AI305_UsedCars_Project.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")

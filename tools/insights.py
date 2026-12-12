INSIGHTS = {
"corr": """
**Implications of the correlations**

* **Year** has the strongest linear relation with price (r ≈ 0.50 with log-price): newer cars cost more, as expected from depreciation.
* **Engine_Size** is also positive (r ≈ 0.38 with log-price, Spearman 0.45): bigger engines belong to larger, more expensive SUVs, pickups and luxury cars.
* **Mileage** is negative (Spearman −0.29). Its Pearson correlation with log-price is almost zero (−0.09) because of the
  implausible mileage values and because mileage is itself strongly tied to age – once Year is known, mileage adds little.
* All correlations are moderate (|r| ≤ 0.5): **no single numeric feature determines price**, so the categorical identity of the car
  (make/model/trim) must be used, and non-linear models should help. Year and Engine_Size are only weakly correlated with each other,
  so there is no multicollinearity problem.
""",
"effects": """
**How the features affect the Price**

* The car **model (`Type`) alone explains ≈ 55 % of the variance of log-price** and the **brand (`Make`) ≈ 28 %** – a Land Cruiser costs far
  more than an Accent of the same year. Luxury brands (Rolls-Royce, Bentley, Mercedes, Lexus, GMC) have the highest medians.
* **Year** explains ≈ 25 % on its own – prices rise steeply for cars from the last 5 years.
* **Engine_Size** (≈ 14 %) and **Options** (≈ 12 %) matter: Full-option cars have clearly higher medians than Standard ones.
* `Origin`, `Gear_Type`, `Region`, `Color` each explain only ≈ 3 %: Manual cars are cheaper (old pickups / small cars), Saudi-spec cars are slightly more
  expensive than imports, and region effects mostly reflect which cars are sold where.
* `Fuel_Type` and log-mileage on their own explain < 1 % (mileage acts through age).
""",
"assoc": """
**Which features distinguish the categories of each categorical target?**

* **Make** – almost perfectly determined by `Type` (V = 0.95, every model belongs to one brand); then Engine_Size (η = 0.55) and Price (0.53).
* **Gear_Type** – best separated by `Type` (V = 0.75: pickups such as Hilux are often manual), then `Make` (0.45), `Year` (0.24, manual cars are older) and `Color` (0.23).
* **Options** – best separated by `Type` (0.40), **log-Price (0.35)**, `Engine_Size` (0.30) and `Make` (0.28). No feature is strong: trim level is hard to predict.
* **Fuel_Type** – only `Type`/`Make` separate it (diesel and hybrid are specific models); numeric features do not help.
* **Origin**, **Color**, **Region**, **Negotiable** – weak associations everywhere (≤ 0.32); these would be poor classification targets.

Note: missing values are concentrated in the same ≈ 70 rows (Origin, Options and Gear_Type missing together), which would create a
spurious association if "Unknown" were treated as a category – this is why the association is computed on rows where both values are known.

These results guide Task 3: we choose **Options** (balanced, business-relevant, moderately predictable) and **Gear_Type**
(binary, imbalanced, strongly predictable from the model).
""",
"reg_results": """
**Insights on the regression models (test set, prices in SAR)**

* All five models beat the median baseline by a wide margin (baseline R² ≈ −0.08, MAE ≈ 44.6k SAR).
* **MLP is the best model: R² = 0.872, MAE ≈ 13.4k SAR, RMSE ≈ 28.3k SAR**, closely followed by **SVR** (R² = 0.852, MAE ≈ 13.6k).
  Both work on the standardised, one-hot encoded space and capture smooth non-linear interactions (e.g. depreciation per year differs by model).
* **Linear Regression is surprisingly strong (R² = 0.815)** because the log-price target makes the main effects close to additive
  (each year ≈ a fixed % of value; each model a fixed premium). Its MAE (17k) is worse because it cannot model interactions.
* **Random Forest** has a good MAE (14.9k, MAPE 20 %) but a lower R² (0.79): R²/RMSE are dominated by a few very expensive cars where averaging
  many trees under-predicts the extremes.
* **Decision Tree** is the weakest (R² = 0.72) and clearly **over-fits** (train R² 0.98 vs test 0.72) – a single tree has high variance.
* The gap between CV R² and test R² is small for all models, so the hyper-parameters chosen by Grid Search generalise.
* RMSE is about 2× MAE for every model – errors have a heavy tail (a few large mistakes on luxury / unusual cars).

**Best model: MLP** – highest R², lowest MAE, RMSE and MAPE, with a train/test gap that is acceptable thanks to the strong L2 penalty (alpha = 0.1) chosen by Grid Search.
""",
"reg_errors": """
**Error analysis**

* **Rare models are the main source of error**: median error ≈ 9 % for models seen ≥ 50 times in training, but ≈ 19–20 % for models seen fewer than 10 times or never.
  For those cars the encoder falls back to the "infrequent" column and the model can rely only on make, year and engine.
* **Missing engine size** raises the median error from ≈ 11 % to ≈ 17 % – imputation helps but loses information.
* **Cheap cars (< 30k SAR)** have the highest *relative* error (≈ 18 %), expensive cars (> 200k) the highest *absolute* error (≈ 58k SAR).
* The worst predictions are mostly **suspicious listings**: e.g. a 2021 car at 5,500 SAR, a 2013 Lincoln Navigator with 27,700 km at 50,000 SAR,
  a Peugeot with 159 km. These are likely wrong prices/mileages or special situations (accident, instalment price) that no model can learn from the
  features available.
""",
"opt_results": """
**Insights – `Options`**

* This is a **hard target**: the best model (**Random Forest, macro-F1 = 0.588, accuracy = 0.603**) is far above the majority baseline
  (accuracy 0.40, macro-F1 0.19) but far from perfect.
* `Full` and `Standard` are recognised reasonably (F1 ≈ 0.67 and 0.65); **`Semi Full` is the problem (F1 ≈ 0.44)** – it is the middle class and
  overlaps both neighbours in price, engine size and model.
* Logistic Regression (0.559) and SVM (0.564) are close behind; MLP (0.538) and the Decision Tree (0.529) are weaker. The RF over-fits the training data
  (train F1 0.91) but still generalises best because averaging many trees reduces variance.
* The ceiling is a data limitation: the same model/year/price can be sold in any trim, and the information that really decides trim (sunroof, leather, screen…) is not in the dataset.
""",
"gear_results": """
**Insights – `Gear_Type`**

* **Random Forest is the best model: macro-F1 = 0.873, accuracy = 0.941**, Manual recall 0.78 and precision 0.78.
  SVM (0.856), MLP (0.859) and Logistic Regression (0.853) are close; Decision Tree is last (0.840).
* **Accuracy alone is misleading here**: predicting "Automatic" for every car already gives 86 % accuracy but a macro-F1 of 0.46 and zero
  recall on Manual cars. Macro-F1 and per-class recall show the real performance.
* **Imbalance handling works**: retraining the same Random Forest without class weights keeps accuracy (0.942) but drops Manual recall from 0.78 to 0.69
  and macro-F1 from 0.873 to 0.865 – the balanced model finds ≈ 9 % more of the manual cars.
* Logistic Regression and MLP reach the **highest Manual recall (≈ 0.87–0.89)** at the price of more false alarms; the choice depends on whether missing a
  manual car or flagging an automatic one is more costly.
""",
"cls_errors": """
**Classification error analysis**

* `Options`: errors are spread over all pairs but most involve **Semi Full** (confused with Full 146 + 125 times and with Standard 110 + 111 times).
  Full ↔ Standard confusions are less common – the model understands the order of trims but not the middle class.
* Both targets are **harder for negotiable adverts** (no price available): Options error 47 % vs 36 %, Gear_Type 10 % vs 4 % – price is an important signal.
* Gear_Type errors are concentrated in **rare or unseen models** (error 10–16 % vs ≈ 5 % for common models) and in models sold in both versions
  (e.g. Hilux, Accent, Yaris), where only year and price can help.
""",
"final": """
* **Data**: 8,248 adverts, 69 duplicates, 31 % without price, 27 % without engine size and a few implausible prices/mileages – cleaning decisions matter as much as the model.
* **Regression**: the **MLP** predicts price with **R² = 0.87 and MAE ≈ 13.4k SAR** (median error ≈ 11 %); SVR is a close second. Log-transforming the price was essential.
* **Classification**: `Gear_Type` is predictable (**Random Forest, macro-F1 = 0.87**) while `Options` is only moderately predictable (**Random Forest, macro-F1 = 0.59**).
* **Most important price drivers**: year, engine size, make/model, mileage and trim level.
* **Deployment**: the MLP price model and the Gear_Type Random Forest are served by a Dockerised Flask API (`app/`).
""",
}

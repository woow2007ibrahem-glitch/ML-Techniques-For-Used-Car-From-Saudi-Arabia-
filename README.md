# AI305 – Saudi Arabia Used Cars (Fall 2026 course project)

Exploration, price regression, classification and a Dockerised Flask API for the
[Saudi Arabia Used Cars dataset](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset)
(8,248 adverts from syarah.com).

**Group:** [Name 1], [Name 2], [Name 3], [Name 4] — Lab section [X]

## Results at a glance

| Task | Best model | Test result |
|---|---|---|
| Price regression | MLP (256-128, alpha 0.1) | R² 0.872 · MAE 13,381 SAR · RMSE 28,344 SAR |
| Classification – `Gear_Type` | Random Forest | macro-F1 0.873 · accuracy 0.941 |
| Classification – `Options` | Random Forest | macro-F1 0.588 · accuracy 0.603 |

## Repository layout

```
data/                      UsedCarsSA_Unclean_EN.csv (raw data)
notebooks/                 AI305_UsedCars_Project.ipynb  (Tasks 1-3, executed with outputs)
src/carprice/              shared cleaning + preprocessing code (used by notebook AND API)
models/                    best_regressor.joblib, best_classifier_gear.joblib,
                           best_classifier_options.joblib, model_metadata.json
app/app.py                 Flask API (Task 4)
app/test_api.py            calls and tests both endpoints
reports/figures/           all figures produced by the notebook
results/                   all metric tables (CSV) produced by the notebook
tools/                     script that generates the notebook
Dockerfile, requirements.txt, requirements-dev.txt
```

## Re-running the analysis

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
jupyter notebook notebooks/AI305_UsedCars_Project.ipynb   # Run All (~25 min on 2 cores)
```

## Running the API with Docker (Task 4)

```bash
docker build -t usedcars-api .
docker run -d --name usedcars-api -p 5000:5000 usedcars-api
python app/test_api.py                 # calls /health, /predict/price, /predict/class
docker logs usedcars-api               # shows the container logs (one line per request)
docker stop usedcars-api && docker rm usedcars-api
```

Without Docker: `pip install -r requirements.txt && python app/app.py`.

### Endpoints

| Route | Model | Body |
|---|---|---|
| `GET /health` | – | – |
| `POST /predict/price` | best regressor (MLP) | one car or a list; `Make, Type, Year, Mileage` required, also `Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Region` |
| `POST /predict/class` | best classifier (Random Forest, `Gear_Type`) | one car or a list; `Make, Type, Year` required, also `Origin, Color, Options, Engine_Size, Fuel_Type, Mileage, Region, Price, Negotiable` |

Example:

```bash
curl -X POST localhost:5000/predict/price -H "Content-Type: application/json" \
     -d '{"Make":"Toyota","Type":"Camry","Year":2018,"Origin":"Saudi","Color":"White","Options":"Semi Full",
          "Engine_Size":2.5,"Fuel_Type":"Gas","Gear_Type":"Automatic","Mileage":90000,"Region":"Riyadh"}'
```

Missing optional fields are imputed exactly as in training; unseen model names fall into the
"infrequent" category instead of causing an error.

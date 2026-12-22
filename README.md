# Which telecom customers are about to leave?

A course final project (EAS 503, University at Buffalo, fall 2025). I built a small working app that predicts whether a telecom customer will cancel their service: the customer data sits in a Postgres database, models are trained and compared in notebooks, and the best one answers requests through an API with a simple web form in front. The best model, a tuned XGBoost, reached an F1 score of 0.63 on customers it had never seen, where F1 is a 0-to-1 score that balances catching customers who leave against false alarms.

[Notebooks](notebooks/) · [Data (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## What it does

- **Predicts churn for one customer.** Enter contract type, tenure, monthly charges and services in a form, and get "Churn" or "No Churn" with a probability.
- **Keeps the data in a real database.** The 7,043 customer records are split into three linked Postgres tables (customers, services, contracts) and joined back with SQL for training.
- **Compares models and keeps a record.** Four kinds of model, each with and without PCA, are tuned and logged with MLflow; tuning lifted the best F1 from 0.56 to 0.63.
- **Starts with one command.** The API and the web form each run in a Docker container, started together with Docker Compose.

## How it works

1. `notebooks/01_create_database.ipynb` loads the CSV, fills the 11 blank total-charge values (customers with zero tenure) with 0, splits the data into three tables and writes them to Postgres.
2. `notebooks/02_train_model_without_optuna.ipynb` profiles the data, builds the preprocessing (log-scaled charges, one-hot encoded categories, scaled numbers), makes a stratified 80/20 train/test split, and trains a ridge classifier, histogram gradient boosting, XGBoost and LightGBM without tuning, each with and without PCA.
3. `notebooks/03_train_models_with_optuna.ipynb` tunes each model with Optuna (10 trials, 3-fold cross-validated F1). XGBoost and LightGBM also tune how much weight to give customers who leave, since they are about a quarter of the data. The best pipeline is saved to `models/global_best_model_optuna.pkl`.
4. `notebooks/04_generate_streamlit_options.ipynb` writes `data/data_schema.json`, the value ranges and choices the form offers.
5. `api/app.py` (FastAPI) loads the saved model and serves `POST /predict` and `GET /health`. `streamlit/app.py` is the form; it calls the API.

Some names still say "housing" (`housing_pipeline.py`, the container names) because the app was adapted from a house-price template; the code inside is all about churn.

Tools: Python, pandas, PostgreSQL, SQLAlchemy, scikit-learn, XGBoost, LightGBM, Optuna, MLflow, FastAPI, Streamlit, Docker.

## Run it

With Docker running, from the repo folder:

```bash
docker compose up --build
```

Open http://localhost:8501 for the form, or http://localhost:8000/docs to try the API directly.

To retrain, run the notebooks in order. They need a Postgres database and an MLflow tracking server of your own (I used Render and DagsHub), plus pandas, SQLAlchemy, psycopg2-binary, python-dotenv, ydata-profiling, seaborn, scikit-learn, xgboost, lightgbm, optuna and mlflow (below version 3).

## Results in more detail

Test set: 1,409 customers (20%, stratified). F1 is for the "churn" class.

| Model, tuned with Optuna | Cross-validated F1 | Test F1 |
|---|---:|---:|
| XGBoost | 0.63 | 0.63 |
| LightGBM | 0.62 | 0.62 |
| Histogram gradient boosting | 0.60 | 0.56 |
| Ridge classifier | 0.58 | 0.56 |

The notebook picks the winner by test F1, but XGBoost also had the best cross-validated score. Adding PCA lowered the scores of the two best models. The best untuned model reached 0.56. Exact figures are in the notebook outputs.

## Data

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle: 7,043 customers, of whom 1,869 (27%) left. A copy is in `data/`.

## Author

Nathan Sankaran · [swaminathansankaran.com](https://www.swaminathansankaran.com) · [GitHub](https://github.com/jinnn11)

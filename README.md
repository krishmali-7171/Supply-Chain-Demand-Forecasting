 # Supply Chain Demand Forecasting System

An end-to-end Machine Learning project that analyzes historical retail sales, predicts future product demand, and provides inventory recommendations through an interactive Streamlit dashboard.

## Live Link
:- https://supply-chain-demand-forecasting-5tmr6d6yndtacwmfvz6mpz.streamlit.app/

## Project Overview

This project uses historical sales data from the Store Item Demand Forecasting dataset to build a demand prediction system. It combines Exploratory Data Analysis (EDA), time-series feature engineering, Machine Learning, and interactive visualization to support data-driven inventory planning.

## Key Features

- Exploratory Data Analysis of 913,000 sales records.
- Store-wise and product-wise sales analysis.
- Time-series feature engineering using lag features and rolling averages.
- Random Forest Regression for demand forecasting.
- Model evaluation using MAE, RMSE, and MAPE.
- Interactive Streamlit dashboard with store and product filters.
- Historical sales and actual vs. predicted visualizations.
- Recursive 30-day demand forecasting.
- Inventory recommendations based on forecasted demand, available stock, and supplier lead time.

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 6.18 |
| RMSE | 8.09 |
| MAPE | 13.47% |

**Algorithm:** Random Forest Regressor

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Matplotlib, Seaborn

## Project Structure

```text
Supply-Chain-Demand-Forecasting/
├── dashboard/
│   └── app.py
├── data/
│   └── raw/
│       └── train.csv
├── notebooks/
│   └── 01_data_understanding.ipynb
├── src/
│   └── random_forest_model_compressed.pkl
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Usage

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd Supply-Chain-Demand-Forecasting
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

## Dataset

Dataset: [Store Item Demand Forecasting – Kaggle](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)

The dataset contains historical daily sales records for multiple stores and products from 2013 to 2017.

## Limitations

- Forecasts are based on historical data ending in 2017.
- Future predictions use recursive forecasting, so prediction errors can accumulate.
- Inventory recommendations use manually entered stock levels and an assumed safety buffer.

## Future Improvements

- Integrate real-time sales data.
- Experiment with advanced time-series forecasting models.
- Optimize inventory and safety-stock calculations.
- Incorporate supplier lead-time variability.

## Author

**Krish Mali**  
CSE – Artificial Intelligence & Machine Learning


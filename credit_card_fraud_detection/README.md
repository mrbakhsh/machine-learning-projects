# Credit Card Fraud Detection

Detecting fraudulent credit card transactions in a dataset where only 0.17% of transactions are fraud.

## Project overview

The dataset has 284,807 transactions made by European cardholders over two days in September 2013. Only 492 are fraud. Because fraud is so rare, accuracy is misleading: a model that never predicts fraud would be 99.8% accurate. The goal is to catch as much fraud as possible while keeping false alarms low.

## Notebooks

| Notebook | What it covers |
|---|---|
| [1. Exploratory data analysis](01_EDA.ipynb) | Data quality checks, class imbalance, transaction amount and timing, feature distributions |
| [2. Prediction](02_Prediction.ipynb) | Model tuning and selection, threshold selection, final evaluation |

## Approach

1. **Split:** 80% of the data for training and 20% held out for the final test.
2. **Class imbalance:** Both models used `class_weight="balanced"`, which gives each fraud far more weight during training. This keeps all the data and avoids creating synthetic records.
3. **Tuning:** Each model was tuned with randomized search and stratified five-fold cross-validation, using average precision (AP) as the score.
4. **Model selection:** The model with the higher cross-validation AP was selected. The test set was used only for the final evaluation.
5. **Threshold:** The decision threshold was set to 0.4097, the value that maximized F1 on out-of-fold training predictions.

## Results

| Model | CV AP (Mean ± SD) | Test AP | Test ROC-AUC |
|---|---:|---:|---:|
| **Random Forest (selected)** | **0.8466 ± 0.0221** | **0.88** | **0.98** |
| HistGradientBoosting | 0.7460 ± 0.0284 | 0.73 | 0.96 |

Random Forest on the test set (98 frauds among 56,962 transactions):

| Threshold | Frauds caught | Frauds missed | False alarms | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Default (0.5) | 78 | 20 | 2 | 0.97 | 0.80 | 0.88 |
| Optimized (0.4097) | 79 | 19 | 4 | 0.95 | 0.81 | 0.87 |

## Key findings

- `V4`, `V10`, `V11`, `V12`, `V14`, and `V17` showed the clearest differences between fraud and legitimate transactions.
- [Compare the two models here once you have the new HistGradientBoosting results.]
- The model catches about four-fifths of fraud with very few false alarms.
- Lowering the threshold caught one more fraud and added two false alarms, and test F1 didn't improve. A threshold tuned on training data doesn't always carry over to new data, and the right threshold depends on the cost of a missed fraud compared with a false alarm.


## How to run

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project folder.
2. Install the requirements: `pip install -r requirements.txt`
3. Run the notebooks in order.

## Tools

Python, pandas, NumPy, Matplotlib, scikit-learn
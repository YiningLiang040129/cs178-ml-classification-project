# CS 178 Machine Learning Classification Project

This project compares several classification models on a real tabular dataset, with emphasis on the full machine learning workflow: exploratory data analysis, preprocessing, model comparison, hyperparameter tuning, evaluation, and experiment insights.

## Dataset

Preferred dataset: **Diabetes 130-US Hospitals for Years 1999-2008**.

This is a tabular classification dataset with roughly 100K hospital encounter records. The target variable is commonly `readmitted`, with three classes:

- `<30`: patient was readmitted in fewer than 30 days
- `>30`: patient was readmitted after more than 30 days
- `NO`: patient was not readmitted

The raw dataset is not committed to this repository. Place the downloaded CSV file in `data/`, for example:

```text
data/diabetic_data.csv
```

## Models

The project evaluates at least four classifiers:

1. k-Nearest Neighbors
2. Logistic Regression
3. Feedforward Neural Network / MLP
4. Random Forest, with Decision Tree support as an easy extension

## Project Structure

```text
.
├── data/                  # Local datasets; raw data is not tracked
├── notebooks/             # Main project workflow notebooks
├── src/                   # Reusable preprocessing, training, and evaluation code
├── results/
│   ├── figures/           # Generated plots
│   └── tables/            # Metrics and comparison tables
└── report/                # Progress report and final writing support
```

## Workflow

1. Download the Diabetes 130-US Hospitals dataset and place the CSV in `data/`.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run notebooks in order:

```text
notebooks/01_eda.ipynb
notebooks/02_baseline_models.ipynb
notebooks/03_neural_network.ipynb
notebooks/04_results_analysis.ipynb
```

4. Generated results should be saved under `results/tables/` and `results/figures/`.
5. Summarize findings in `report/progress_report.md`.

## Command-Line Starter

The notebooks are the primary workflow, but the starter scripts can also be run directly:

```bash
python src/train_models.py --data data/diabetic_data.csv
```

This trains the starter model set and writes summary outputs to `results/`.

## Evaluation Metrics

The comparison focuses on:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Error analysis by class

Accuracy alone is not enough for this dataset, because readmission classes may be imbalanced. Weighted and macro metrics should both be considered when interpreting model behavior.

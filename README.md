# Prodigy DS Task 03 — Bank Marketing Decision Tree

A supervised machine-learning exercise that trains a Decision Tree Classifier to predict the target field `y` in a bank-marketing dataset. In the supplied data, `y` indicates whether the customer subscribed to the offered term deposit (`yes` or `no`).

## Workflow

1. Load the semicolon-separated `bank.csv` dataset.
2. Inspect the data and replace the string value `unknown` with missing values.
3. Remove rows containing missing values.
4. Encode categorical columns using Scikit-learn's `LabelEncoder`.
5. Separate the input features from the `y` target.
6. Split the data into training and test subsets (70/30, with `random_state=42`).
7. Train a `DecisionTreeClassifier`.
8. Print accuracy, a confusion matrix, and a classification report.
9. Visualize the fitted decision tree.

## Repository files

| File | Purpose |
| --- | --- |
| `dt.py` | Preprocessing, model training, evaluation, and tree visualization |
| `bank.csv` | Semicolon-separated bank-marketing dataset |

## Technologies

- Python
- Pandas
- Scikit-learn
- Matplotlib

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/Shrivallabh1477/PRODIGY_DS-03.git
   cd PRODIGY_DS-03
   ```

2. Install dependencies:

   ```bash
   python -m pip install pandas scikit-learn matplotlib
   ```

3. In `dt.py`, update the `pd.read_csv(...)` path to the local `bank.csv` file. Keep `delimiter=';'` because the dataset is semicolon-separated.

4. Run:

   ```bash
   python dt.py
   ```

## Methodology notes

This is a baseline decision-tree exercise. The script removes rows containing unknown/missing values and uses label encoding for categorical columns. The printed metrics come from the script at runtime; no fixed accuracy is claimed in this README. Consider comparing this baseline with other models and more careful categorical preprocessing in future work.

## Author

**Shree (Shrivallabh Patil)** · [GitHub](https://github.com/Shrivallabh1477) · [Portfolio](https://shrivallabh-patil.netlify.app/)

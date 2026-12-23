# Student Performance Predictor

A semester machine-learning project originally developed by **Fahad Javaid and [Muhammad Sohaib](https://github.com/muhammadsohaib902)**. The Streamlit application and accompanying research notebook explore grade distributions and fit regression models for exam marks using previous assessments.

## Features

- Generate a reproducible synthetic dataset, or locally load anonymized Excel mark sheets.
- Inspect distributions, box plots, correlations, and final-exam scatter plots.
- Train linear or degree-two polynomial regression with a held-out test set, median imputation and scaling fitted on training data only.
- Compare MAE, MSE, RMSE and R² (not classification accuracy) against a mean baseline.
- Estimate numeric marks and export processed data / model summaries.
- Research notebook compares dummy, simple linear, multiple linear and polynomial models on synthetic data.

## Local setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
# Activate the virtual environment (on Windows PowerShell: .venv\Scripts\Activate.ps1)
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Choose **Use sample data for demonstration**, then **Generate Sample Data**. Go to Model Training, select an exam and eligible features, and train. The Predictions and Download Results pages use the model in the active session. For the notebook, install `requirements-dev.txt`, run Jupyter from this directory, and execute `analysis.ipynb` with the same environment.

## Workbook format and privacy

Use anonymous row numbers in the first column, and mark columns such as `As:1`, `Qz:1`, `S-I`, `S-II`, `Final`. Exam aliases are normalized. Other columns, including identifiers and exam subparts, are discarded. Missing target marks are excluded from training; missing predictors use train-only median imputation.

**No actual student records are included.** Original notebook outputs and a personal local path were removed before the first public-ready commit. Use synthetic data for demos, never upload personal or identifiable marks, and only process anonymized data that you have permission to use. The app is intended for local use. No deployment is included.

## Method and limitations

The notebook recovers the three original research questions (Midterm I, Midterm II, Final Exam). Feature rules use the coursework's assumption about assignment/quiz timing; actual timelines must be checked before interpreting predictions. Final marks and their component columns cannot predict earlier exams. Project marks are excluded from prediction because their timing is unknown. One random held-out split and the notebook's training-resample stability ranges do **not** establish external validity or confidence intervals for real-world outcomes. The synthetic data are generated from illustrative mathematical relationships, not a real population. Prediction may exceed the grading scale. Do not use this app to rank students, make educational decisions or claim real-world accuracy.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use generated marks only. The Streamlit test exercises its actual synthetic-data navigation, model training, prediction and result export page.

## Source

- `app.py` — recovered Streamlit interface, adapted for privacy and robust evaluation
- `analysis.ipynb` — recovered research notebook, outputs removed and rerouted to synthetic data
- `data.py`, `modeling.py` — shared preprocessing and modeling helpers
- `tests/` — regression and app-entry tests

The first commit credits the original group project; subsequent commits are transparent maintenance and verification work performed for publication.

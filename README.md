# Student Performance Predictor

**Live demo:** [https://student-performance-predictor-fahad.streamlit.app/](https://student-performance-predictor-fahad.streamlit.app/)

A semester machine-learning project originally developed by **Fahad Javaid and [Muhammad Sohaib](https://github.com/muhammadsohaib902)**. The Streamlit application and accompanying research notebook explore grade distributions and fit regression models for exam marks using previous assessments.

## Features

- Generate a reproducible synthetic dataset, or locally load anonymized Excel mark sheets.
- Inspect distributions, box plots, correlations, and final-exam scatter plots.
- Train linear or degree-two polynomial regression with a held-out test set, median imputation and scaling fitted on training data only.
- Compare MAE, MSE, RMSE and R² (not classification accuracy) against a mean baseline.
- Estimate numeric marks and export processed data / model summaries.
- Research notebook compares dummy, simple linear, multiple linear and polynomial models on synthetic data.

## Local run setup

Clone the repository (or download its ZIP and open the extracted folder):

```sh
git clone https://github.com/fahadjavaid114/Student-Performance-Predictor.git
cd Student-Performance-Predictor
```

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
# Activate the virtual environment (on Windows PowerShell: .venv\Scripts\Activate.ps1)
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Choose **Use sample data for demonstration**, then **Generate Sample Data**. Go to Model Training, select an exam and eligible features, and train. The Predictions and Download Results pages use the model in the active session. For the notebook, install `requirements-dev.txt`, run Jupyter from this directory, and execute `analysis.ipynb` with the same environment.

## Public browser demo

The public entry point is `public_demo.py`, which reuses the same interface, analytics and regression models as the original local app. It allows only the generated fictional dataset of 254 observations. File uploads are disabled, and predictions use a selectable synthetic sample rather than personally entered marks. Downloads contain generated data and model metrics only. No data are stored between sessions.

To run and verify the same public edition locally, after installing the requirements:

```bash
streamlit run public_demo.py
```

For Streamlit Community Cloud, use `public_demo.py` as the main file, Python 3.12, and the root `requirements.txt`. Keep `app.py` for local-only anonymized workbook use.

## Workbook format and privacy (local app)

Use anonymous row numbers in the first column, and mark columns such as `As:1`, `Qz:1`, `S-I`, `S-II`, `Final`. Exam aliases are normalized. Other columns, including identifiers and exam subparts, are discarded. Missing target marks are excluded from training; missing predictors use train-only median imputation.

**No actual student records are included.** Original notebook outputs and a personal local path were removed before the first public-ready commit. Use synthetic data for demos, never upload personal or identifiable marks, and only process anonymized data that you have permission to use. Use `app.py` locally for anonymized workbook processing; the separate public demo accepts only generated fictional data.

## Method and limitations

The notebook recovers the three original research questions (Midterm I, Midterm II, Final Exam). Feature rules use the coursework's assumption about assignment/quiz timing; actual timelines must be checked before interpreting predictions. Final marks and their component columns cannot predict earlier exams. Project marks are excluded from prediction because their timing is unknown. One random held-out split and the notebook's training-resample stability ranges do **not** establish external validity or confidence intervals for real-world outcomes. The synthetic data are generated from illustrative mathematical relationships, not a real population. Prediction may exceed the grading scale. Do not use this app to rank students, make educational decisions or claim real-world accuracy.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use generated marks only. The Streamlit tests exercise synthetic data generation, exploration, both regression models, prediction, export and reset in the actual public entry point, verify that no file upload or free-form mark entry is present, and confirm that the local entry point retains its upload option.

## Source

- `app.py` — recovered Streamlit interface, adapted for privacy and robust evaluation
- `public_demo.py` — synthetic-only Streamlit Community Cloud entry point
- `analysis.ipynb` — recovered research notebook, outputs removed and rerouted to synthetic data
- `data.py`, `modeling.py` — shared preprocessing and modeling helpers
- `tests/` — regression and app-entry tests

The first commit credits the original group project; subsequent commits are transparent maintenance and verification work performed for publication.

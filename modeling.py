"""Train and compare regression models on a held-out split."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor


def split_marks(frame, features, target, test_size=.2, random_state=42):
    valid = frame.dropna(subset=[target])
    if len(valid) < 10:
        raise ValueError('At least 10 rows with observed target marks are required.')
    return train_test_split(valid[features], valid[target], test_size=test_size,
                            random_state=random_state)


def make_model(model_type):
    steps = [('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]
    if model_type == 'Polynomial Regression (Degree 2)':
        steps.append(('poly', PolynomialFeatures(degree=2, include_bias=False)))
    steps.append(('linear', LinearRegression()))
    return Pipeline(steps)


def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {'MAE': mean_absolute_error(actual, predicted), 'MSE': mse,
            'RMSE': np.sqrt(mse), 'R2': r2_score(actual, predicted)}


def dummy_metrics(X_train, X_test, y_train, y_test):
    model = DummyRegressor(strategy='mean')
    model.fit(X_train, y_train)
    return metrics(y_test, model.predict(X_test))

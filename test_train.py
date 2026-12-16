import pytest
from sklearn.metrics import f1_score

from train import load_data, split_data, train_model


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def trained(data):
    X, y = data
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    return model, X_test, y_test


def test_data_shape(data):
    """i. the data has 5 features and 10,000 rows"""
    X, y = data
    assert X.shape == (10000, 5)
    assert len(y) == 10000


def test_no_missing_values(data):
    """ii. the data has no missing values"""
    X, y = data
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_predictions_valid(trained):
    """iii. predictions have the same length as the test set and only 0 or 1"""
    model, X_test, y_test = trained
    pred = model.predict(X_test)
    assert len(pred) == len(X_test)
    assert set(pred).issubset({0, 1})


def test_f1_at_least_070(trained):
    """iv. the F1 score is at least 0.70"""
    model, X_test, y_test = trained
    pred = model.predict(X_test)
    assert f1_score(y_test, pred) >= 0.70
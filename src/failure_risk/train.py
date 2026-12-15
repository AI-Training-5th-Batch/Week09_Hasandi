"""Build and fit the model. Imputation lives INSIDE the model, so serving does exactly
what training did."""
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_model(params):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("gbm", GradientBoostingClassifier(**params)),
    ])


def fit(df, features, target, params):
    model = build_model(params)
    model.fit(df[features], df[target])
    return model

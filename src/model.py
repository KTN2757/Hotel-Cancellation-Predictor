import joblib as jb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


def build_model(preprocessor, random_state=0):
    forest = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=350, max_depth=27, n_jobs=-1, random_state=random_state
                ),
            ),
        ]
    )
    return forest


def train_model(model, X_train, Y_train):
    model.fit(X_train, Y_train)
    return model


def evaluate_model(model, X, Y):
    predictions = model.predict(X)

    return {
        "accuracy": accuracy_score(Y, predictions),
        "precision": precision_score(Y, predictions, zero_division=0),
        "recall": recall_score(Y, predictions, zero_division=0),
        "f1": f1_score(Y, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(Y, predictions).tolist(),
    }


def save_model(model, path):
    jb.dump(model, path)


def load_model(path):
    return jb.load(path)

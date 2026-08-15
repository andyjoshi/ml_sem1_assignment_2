from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "model"
DATA_DIR = PROJECT_ROOT / "data"
DATASET_FILE = DATA_DIR / "heart_disease.csv"
TARGET_COLUMN = "target"
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["no disease", "heart disease"]
RANDOM_STATE = 42

MODEL_FILE_NAMES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "KNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
}

EVALUATION_CACHE: dict[str, tuple[list[dict[str, float]], dict[str, dict[str, Any]]]] = {}


def load_dataset() -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"{DATASET_FILE} is missing.")
    heart_records = pd.read_csv(DATASET_FILE)
    heart_records = heart_records.apply(pd.to_numeric, errors="coerce")
    predictor_table = heart_records.drop(columns=[TARGET_COLUMN])
    diagnosis_labels = heart_records[TARGET_COLUMN].astype(int)
    dataset_profile = {
        "dataset_name": "Heart Disease Dataset",
        "dataset_source": "Kaggle: johnsmith88/heart-disease-dataset",
        "problem_type": "Binary classification",
        "target_column": TARGET_COLUMN,
        "feature_names": predictor_table.columns.tolist(),
        "class_names": CLASS_NAMES,
        "class_labels": CLASS_LABELS,
        "class_mapping": {"0": "no disease", "1": "heart disease"},
        "n_features": int(predictor_table.shape[1]),
        "n_samples": int(heart_records.shape[0]),
    }
    return predictor_table, diagnosis_labels, dataset_profile


def build_pipeline(estimator: Any, *, use_scaler: bool) -> Pipeline:
    pipeline_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        pipeline_steps.append(("scaler", StandardScaler()))
    pipeline_steps.append(("classifier", estimator))
    return Pipeline(pipeline_steps)


def build_model_specs(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=2000, random_state=random_state, solver="liblinear"),
            use_scaler=True,
        ),
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=random_state),
            use_scaler=False,
        ),
        "KNN": build_pipeline(KNeighborsClassifier(n_neighbors=7), use_scaler=True),
        "Naive Bayes": build_pipeline(GaussianNB(), use_scaler=False),
        "Random Forest (Ensemble)": build_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            use_scaler=False,
        ),
        "Support Vector Machine": build_pipeline(
            CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", C=2.0, gamma="scale", random_state=random_state),
                method="sigmoid",
                cv=5,
            ),
            use_scaler=True,
        ),
    }


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(features, target, test_size=test_size, random_state=random_state, stratify=target)


def ensure_directories() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_model_path(model_name: str) -> Path:
    return MODEL_DIR / MODEL_FILE_NAMES[model_name]


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_builtin(item) for item in value]
    if isinstance(value, tuple):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(to_builtin(data), indent=2), encoding="utf-8")


def get_positive_class_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.ndim == 2 and probabilities.shape[1] > 1:
            return probabilities[:, 1]
        return probabilities.reshape(-1)
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    return model.predict(features)


def compute_classification_metrics(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    class_names: list[str],
) -> dict[str, Any]:
    predicted_labels = model.predict(features)
    risk_scores = get_positive_class_scores(model, features)
    metric_scorecard = {
        "Accuracy": float(accuracy_score(target, predicted_labels)),
        "AUC": float(roc_auc_score(target, risk_scores)) if target.nunique() > 1 else float("nan"),
        "Precision": float(precision_score(target, predicted_labels, zero_division=0)),
        "Recall": float(recall_score(target, predicted_labels, zero_division=0)),
        "F1": float(f1_score(target, predicted_labels, zero_division=0)),
        "MCC": float(matthews_corrcoef(target, predicted_labels)),
    }
    report_table = classification_report(
        target,
        predicted_labels,
        labels=CLASS_LABELS,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix_counts = confusion_matrix(target, predicted_labels, labels=CLASS_LABELS)
    return {
        "metrics": metric_scorecard,
        "classification_report": report_table,
        "confusion_matrix": matrix_counts,
        "predictions": predicted_labels,
        "scores": risk_scores,
    }


def train_and_export(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    ensure_directories()
    predictor_table, diagnosis_labels, dataset_profile = load_dataset()
    train_features, test_features, train_labels, test_labels = split_dataset(
        predictor_table,
        diagnosis_labels,
        test_size=0.2,
        random_state=random_state,
    )

    export_frame = predictor_table.copy()
    export_frame[TARGET_COLUMN] = diagnosis_labels.to_numpy()
    export_frame.to_csv(DATA_DIR / "heart_disease.csv", index=False)

    holdout_frame = test_features.copy()
    holdout_frame[TARGET_COLUMN] = test_labels.to_numpy()
    holdout_frame.to_csv(PROJECT_ROOT / "test_data.csv", index=False)

    metrics_by_model: dict[str, dict[str, Any]] = {}
    reports_by_model: dict[str, Any] = {}
    confusion_by_model: dict[str, Any] = {}

    for model_name, model in build_model_specs(random_state=random_state).items():
        model.fit(train_features, train_labels)
        joblib.dump(model, get_model_path(model_name))
        result = compute_classification_metrics(
            model,
            test_features,
            test_labels,
            class_names=dataset_profile["class_names"],
        )
        metrics_by_model[model_name] = result["metrics"]
        reports_by_model[model_name] = result["classification_report"]
        confusion_by_model[model_name] = result["confusion_matrix"].tolist()

    pd.DataFrame.from_dict(metrics_by_model, orient="index").to_csv(MODEL_DIR / "metrics.csv")
    project_metadata = {
        **dataset_profile,
        "random_state": random_state,
        "train_rows": int(len(train_features)),
        "test_rows": int(len(test_features)),
        "test_size_ratio": 0.2,
        "model_files": MODEL_FILE_NAMES,
        "metrics": metrics_by_model,
        "classification_reports": reports_by_model,
        "confusion_matrices": confusion_by_model,
        "test_data_file": "test_data.csv",
    }
    save_json(project_metadata, MODEL_DIR / "metadata.json")
    save_json(project_metadata, MODEL_DIR / "feature_schema.json")
    save_json(metrics_by_model, MODEL_DIR / "metrics.json")
    return project_metadata


def load_metadata() -> dict[str, Any]:
    metadata_path = MODEL_DIR / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("model/metadata.json is missing. Run train_models.py first.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_metadata_cached() -> dict[str, Any]:
    return load_metadata()


def load_saved_models(model_names: list[str] | None = None) -> dict[str, Any]:
    metadata = load_metadata()
    selected_names = model_names or list(metadata["model_files"].keys())
    return {model_name: joblib.load(get_model_path(model_name)) for model_name in selected_names}


@lru_cache(maxsize=8)
def load_saved_models_cached(model_names: tuple[str, ...]) -> dict[str, Any]:
    return load_saved_models(list(model_names))


def align_feature_frame(patient_records: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    missing = [column for column in feature_names if column not in patient_records.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing[:8])}")
    aligned = patient_records.loc[:, feature_names].copy()
    return aligned.apply(pd.to_numeric, errors="coerce")


def extract_target_series(patient_records: pd.DataFrame, target_column: str) -> pd.Series:
    if target_column not in patient_records.columns:
        raise ValueError(f"Missing target column: {target_column}")
    extracted_labels = pd.to_numeric(patient_records[target_column], errors="coerce")
    if extracted_labels.isna().any():
        raise ValueError(f"Target column '{target_column}' contains non-numeric values.")
    return extracted_labels.astype(int)


def evaluation_cache_key(
    patient_records: pd.DataFrame,
    *,
    model_names: tuple[str, ...],
    feature_names: tuple[str, ...],
    target_column: str,
    class_names: tuple[str, ...],
) -> str:
    relevant_columns = list(feature_names) + [target_column]
    cache_frame = patient_records.loc[:, relevant_columns].copy()
    row_digest = pd.util.hash_pandas_object(cache_frame, index=False).values.tobytes()
    cache_payload = "\x1f".join([*model_names, *feature_names, target_column, *class_names]).encode("utf-8")
    return hashlib.sha256(cache_payload + row_digest).hexdigest()

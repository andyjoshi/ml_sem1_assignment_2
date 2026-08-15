from __future__ import annotations

import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from classification_helpers import (
    EVALUATION_CACHE,
    PROJECT_ROOT,
    align_feature_frame,
    compute_classification_metrics,
    evaluation_cache_key,
    extract_target_series,
    load_metadata_cached,
    load_saved_models_cached,
)

MetricRow = dict[str, Any]
ModelOutput = dict[str, Any]


def read_csv_frame(source: str | BytesIO) -> pd.DataFrame:
    # noinspection PyArgumentList
    return cast(
        pd.DataFrame,
        pd.read_csv(filepath_or_buffer=source, iterator=False, chunksize=None),
    )


def evaluate_models_on_data(
    patient_records: pd.DataFrame,
    model_names: tuple[str, ...],
    feature_names: tuple[str, ...],
    target_column: str,
    class_names: tuple[str, ...],
) -> tuple[list[MetricRow], dict[str, ModelOutput]]:
    cache_key = evaluation_cache_key(
        patient_records,
        model_names=model_names,
        feature_names=feature_names,
        target_column=target_column,
        class_names=class_names,
    )
    cached = EVALUATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    predictor_table = align_feature_frame(patient_records, list(feature_names))
    actual_labels = extract_target_series(patient_records, target_column)
    trained_models = load_saved_models_cached(model_names)

    comparison_rows: list[MetricRow] = []
    model_outputs: dict[str, ModelOutput] = {}
    for model_name, model in trained_models.items():
        evaluation = compute_classification_metrics(
            model,
            predictor_table,
            actual_labels,
            class_names=list(class_names),
        )
        comparison_rows.append({"Model": model_name, **cast(dict[str, float], evaluation["metrics"])})
        model_outputs[model_name] = evaluation

    EVALUATION_CACHE[cache_key] = (comparison_rows, model_outputs)
    return comparison_rows, model_outputs


def format_percentage(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def render_metric_grid(metrics: dict[str, float]) -> None:
    columns = st.columns(6)
    entries = [
        ("Accuracy", format_percentage(metrics["Accuracy"])),
        ("AUC", format_percentage(metrics["AUC"])),
        ("Precision", format_percentage(metrics["Precision"])),
        ("Recall", format_percentage(metrics["Recall"])),
        ("F1 Score", format_percentage(metrics["F1"])),
        ("MCC", f'{metrics["MCC"]:.3f}'),
    ]
    for column, (label, value) in zip(columns, entries):
        column.metric(label, value)


def build_summary_table(comparison_rows: list[MetricRow]) -> pd.DataFrame:
    score_table = pd.DataFrame(comparison_rows).set_index("Model")
    return score_table.sort_values(by=["Accuracy", "AUC", "MCC"], ascending=False)


def show_confusion_matrix(matrix, class_names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def main() -> None:
    st.set_page_config(page_title="ML Assignment 2", layout="wide")
    st.title("Machine Learning Assignment 2")
    st.caption("Classification model comparison for the Kaggle Heart Disease dataset.")

    metadata = load_metadata_cached()
    model_names = tuple(metadata["model_files"].keys())
    feature_names = tuple(metadata["feature_names"])
    target_column = str(metadata["target_column"])
    class_names = tuple(metadata["class_names"])

    with st.sidebar:
        st.header("Input")
        uploaded_file = st.file_uploader("Upload test CSV", type=["csv"], accept_multiple_files=False)
        st.caption("If no file is uploaded, the repository `test_data.csv` is used.")
        selected_model = st.selectbox("Model", model_names)

    if uploaded_file is not None and not isinstance(uploaded_file, list):
        patient_records = read_csv_frame(BytesIO(uploaded_file.getvalue()))
    else:
        patient_records = read_csv_frame(str(PROJECT_ROOT / "test_data.csv"))

    try:
        actual_labels = extract_target_series(patient_records, target_column)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    top = st.columns(5)
    top[0].metric("Rows", f"{len(patient_records):,}")
    top[1].metric("Features", f"{len(feature_names):,}")
    top[2].metric("Classes", f"{len(class_names):,}")
    top[3].metric("Models", f"{len(model_names):,}")
    top[4].metric("Target", target_column)

    with st.expander("Dataset details", expanded=True):
        left, right = st.columns([1.2, 1])
        with left:
            st.write(f"**Dataset:** {metadata['dataset_name']}")
            st.write(f"**Source:** {metadata['dataset_source']}")
            st.write(f"**Problem type:** {metadata['problem_type']}")
            st.write(f"**Class mapping:** {metadata['class_mapping']}")
        with right:
            class_counts = patient_records[target_column].value_counts().sort_index()
            class_counts.index = [
                metadata["class_mapping"].get(str(index), str(index))
                for index in class_counts.index
            ]
            st.dataframe(class_counts.rename("count"), width="stretch")

    st.subheader("Dataset preview")
    st.dataframe(patient_records.head(10), width="stretch")

    try:
        with st.spinner("Evaluating all models on the selected test data..."):
            comparison_rows, model_outputs = evaluate_models_on_data(
                patient_records,
                model_names,
                feature_names,
                target_column,
                class_names,
            )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    summary_table = build_summary_table(comparison_rows)
    best_model = summary_table.index[0]

    st.subheader("Model comparison")
    st.dataframe(summary_table.round(4), width="stretch")
    st.info(f"Best model on this test data: {best_model}")

    st.subheader(f"Detailed metrics: {selected_model}")
    selected_output = model_outputs[selected_model]
    render_metric_grid(selected_output["metrics"])

    tab_matrix, tab_report, tab_predictions, tab_features = st.tabs(
        ["Confusion matrix", "Classification report", "Prediction sample", "Feature columns"]
    )

    with tab_matrix:
        show_confusion_matrix(selected_output["confusion_matrix"], list(class_names))

    with tab_report:
        report_frame = pd.DataFrame(selected_output["classification_report"]).T
        st.dataframe(report_frame.round(4), width="stretch")

    with tab_predictions:
        prediction_preview = pd.DataFrame(
            {
                "Actual": actual_labels.to_numpy(),
                "Predicted": selected_output["predictions"],
                "Score": selected_output["scores"],
            }
        )
        label_map = dict(zip(metadata["class_labels"], class_names))
        prediction_preview["Actual Label"] = prediction_preview["Actual"].map(label_map)
        prediction_preview["Predicted Label"] = prediction_preview["Predicted"].map(label_map)
        st.dataframe(prediction_preview.head(30).round(4), width="stretch")
        st.download_button(
            "Download predictions",
            prediction_preview.to_csv(index=False).encode("utf-8"),
            "model_predictions.csv",
            "text/csv",
        )

    with tab_features:
        st.dataframe(pd.DataFrame({"Feature": feature_names}), width="stretch")


if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:
        command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        raise SystemExit(subprocess.call(command))
    main()

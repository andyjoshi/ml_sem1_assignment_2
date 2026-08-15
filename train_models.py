from __future__ import annotations

from pathlib import Path

import pandas as pd

from classification_helpers import MODEL_DIR, PROJECT_ROOT, train_and_export


def main() -> None:
    training_report = train_and_export(random_state=42)
    metric_table = pd.DataFrame.from_dict(training_report["metrics"], orient="index")
    print("Saved model artifacts to:", Path(MODEL_DIR).resolve())
    print("Saved test data to:", Path(PROJECT_ROOT / "test_data.csv").resolve())
    print()
    print(metric_table.round(4).to_string())


if __name__ == "__main__":
    main()

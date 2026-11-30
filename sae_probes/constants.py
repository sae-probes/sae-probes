from pathlib import Path
from typing import Literal

DATA_PATH = Path(__file__).parent / "data"
DEFAULT_RESULTS_PATH = Path("results")

RegType = Literal["l1", "l2"]
Setting = Literal["normal", "scarcity", "imbalance"]
# the metric a run is tuned for: what a beam search looks for, and what the probe's
# regularization strength is validated by
TargetMetric = Literal["auc", "accuracy", "f1"]
TARGET_METRICS: tuple[TargetMetric, ...] = ("auc", "accuracy", "f1")
DEFAULT_TARGET_METRIC: TargetMetric = "auc"


def check_target_metric(target_metric: str) -> None:
    if target_metric not in TARGET_METRICS:
        raise ValueError(
            f"Invalid target_metric: {target_metric!r}. Use one of {list(TARGET_METRICS)}."
        )

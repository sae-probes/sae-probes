import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sae_lens import SAE
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

from sae_probes.constants import (
    DEFAULT_RESULTS_PATH,
    DEFAULT_TARGET_METRIC,
    RegType,
    Setting,
    TargetMetric,
    check_target_metric,
)
from sae_probes.generate_model_activations import ensure_dataset_activations
from sae_probes.generate_sae_activations import generate_sae_activations
from sae_probes.latent_selection import (
    DEFAULT_SELECTION_METHOD,
    SelectionFn,
    SelectionMethod,
    mean_diff_selection_fn,
    select_latents,
    selection_method_name,
    uses_leak_free_validation,
)
from sae_probes.latent_selection import get_sorted_indices as get_sorted_indices
from sae_probes.latent_selection import (
    mean_act_normalization as mean_act_normalization,
)
from sae_probes.utils_data import (
    get_class_imbalance,
    get_corrupt_frac,
    get_dataset_sizes,
    get_numbered_binary_tags,
    get_training_sizes,
)
from sae_probes.utils_tmp import resolve_model_cache_path
from sae_probes.utils_training import Metrics, find_best_reg, get_cv, get_splits

warnings.simplefilter("ignore", category=ConvergenceWarning)


# Constants and datasets
DATASET_SIZES = get_dataset_sizes()
DATASETS = get_numbered_binary_tags()
TRAIN_SIZES = get_training_sizes()
CORRUPT_FRACS = get_corrupt_frac()
FRACS = get_class_imbalance()


def load_activations(path):
    return torch.load(path, weights_only=True).to_dense().float()


# Normal setting functions
def get_save_metrics_path(
    dataset: str,
    hook_name: str,
    reg_type: RegType,
    model_name: str,
    sae_results_path: str | Path,
    binarize: bool = False,
    setting: Setting = "normal",
    num_train: int | None = None,
    corrupt_frac: float | None = None,
    frac: float | None = None,
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    leak_free_validation: bool | None = None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
):
    description_string = f"{dataset}_{hook_name}"

    if setting == "normal":
        extra_string = "_"
        assert num_train is None
        assert corrupt_frac is None
        assert frac is None
    elif setting == "scarcity":
        extra_string = f"{num_train}"
        assert num_train is not None
        assert corrupt_frac is None
        assert frac is None
    elif setting == "imbalance":
        extra_string = f"frac{frac}"
        assert frac is not None
        assert num_train is None
        assert corrupt_frac is None

    reg_type_str: str = reg_type
    if binarize:
        reg_type_str = f"{reg_type_str}_binarized"
    # the default method keeps the original file names, so existing results stay valid
    if selection_method != DEFAULT_SELECTION_METHOD:
        reg_type_str = f"{reg_type_str}_sel-{selection_method_name(selection_method)}"
    # and so do results tuned for a metric other than the default (AUC)
    check_target_metric(target_metric)
    if target_metric != DEFAULT_TARGET_METRIC:
        reg_type_str = f"{reg_type_str}_metric-{target_metric}"
    # results with a non-default validation for the method get their own files too
    leak_free = uses_leak_free_validation(selection_method, leak_free_validation)
    if leak_free != uses_leak_free_validation(selection_method):
        reg_type_str = f"{reg_type_str}_{'leakfree' if leak_free else 'origval'}"

    if extra_string != "_":
        if not extra_string.endswith("_"):
            extra_string = extra_string + "_"
        if not extra_string.startswith("_"):
            extra_string = "_" + extra_string

    extra_save_string = extra_string
    save_setting = setting

    save_path = (
        Path(sae_results_path)
        / f"sae_probes_{model_name}/{save_setting}_setting/{description_string}{extra_save_string}{reg_type_str}.json"
    )
    return save_path


def resolve_selection_method(
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    mean_diff_normalization: (
        Literal["mean", "none"] | Callable[[torch.Tensor], torch.Tensor] | None
    ) = None,
) -> SelectionMethod | SelectionFn:
    """
    Check `selection_method` (an unknown name, or a callable without a usable name,
    raises a ValueError) and map the deprecated `mean_diff_normalization` argument
    onto it.
    """
    if mean_diff_normalization is None:
        selection_method_name(selection_method)
        return selection_method
    warnings.warn(
        "`mean_diff_normalization` is deprecated and will be removed in a future "
        'version. Use `selection_method` instead: "norm_mean_diff" replaces "mean", '
        '"raw_mean_diff" replaces "none", and a custom normalization can be passed as '
        "`selection_method=mean_diff_selection_fn(normalize_fn)`.",
        DeprecationWarning,
        stacklevel=3,
    )
    if selection_method != DEFAULT_SELECTION_METHOD:
        raise ValueError(
            "Pass `selection_method` or the deprecated `mean_diff_normalization`, not both"
        )
    if mean_diff_normalization == "mean":
        return "norm_mean_diff"
    if mean_diff_normalization == "none":
        return "raw_mean_diff"
    if callable(mean_diff_normalization):
        return mean_diff_selection_fn(mean_diff_normalization)
    raise ValueError(f"Invalid mean_diff_normalization: {mean_diff_normalization}")


@dataclass
class KSparseProbeResult:
    k: int
    indices: list[int]
    metrics: Metrics
    # the validation value of the target metric at the chosen regularization strength
    val_target_metric: float


def train_k_sparse_probes(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    ks: Sequence[int],
    reg_type: RegType,
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    leak_free_validation: bool | None = None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
    binarize: bool = False,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> list[KSparseProbeResult]:
    """
    For each k, choose k latents with `selection_method` on the training set and
    train and test a probe on them.

    The latents are selected once, for all values of k, on all training rows (never
    on test rows). The probe's regularization strength is then chosen on validation
    splits of the training set. With leak-free validation (see
    `sae_probes.latent_selection.uses_leak_free_validation` for when it applies), the
    selection is run again for each validation split on that split's training rows
    only, the probe is validated on the latents chosen there, and the reported
    validation scores are not inflated by selection. The final probe is always fitted
    on all training rows with the latents selected on all of them.

    `target_metric` ("auc", "accuracy" or "f1") is the metric the run is tuned for:
    the "beam" selection method searches for the latents with the best training value
    of it, and for every selection method the probe's regularization strength is the
    one with the best validation value of it (see `find_best_reg` for the exact rule
    and its tie-breaks). Each result has the validation AUC at the chosen strength
    (`metrics.val_auc`) and the validation value of the target metric there
    (`val_target_metric`; the same number when the target is "auc").

    With `binarize`, latents are selected on, and probes trained on, whether each
    latent is active. `device` is where "beam" runs its search.
    """
    selection_method_name(selection_method)
    check_target_metric(target_metric)
    leak_free = uses_leak_free_validation(selection_method, leak_free_validation)

    def probe_inputs(X: torch.Tensor) -> torch.Tensor:
        return X != 0 if binarize else X

    # select latents on what the probe will see
    X_select = probe_inputs(X_train)
    selected = select_latents(
        X_select,
        y_train,
        ks,
        selection_method,
        device=device,
        target_metric=target_metric,
    )

    splits: list[tuple[Any, Any]] = []
    selected_in_split: list[dict[int, torch.Tensor]] | None = None
    # (find_best_reg does not validate with 3 or fewer training rows)
    if leak_free and X_train.shape[0] > 3:
        # the same splits as find_best_reg, which only depend on the labels and the seed
        placeholder = np.zeros((X_train.shape[0], 1))
        cv = get_cv(placeholder, seed=seed)
        splits = list(get_splits(cv, placeholder, y_train))  # type: ignore[arg-type]
        selected_in_split = []
        for train_index, _ in splits:
            y_inner = _rows(y_train, train_index)
            if len(torch.unique(y_inner)) < 2:
                # find_best_reg gives this split a neutral score without fitting a probe
                selected_in_split.append(selected)
                continue
            selected_in_split.append(
                select_latents(
                    _rows(X_select, train_index),
                    y_inner,
                    ks,
                    selection_method,
                    device=device,
                    target_metric=target_metric,
                )
            )

    results = []
    for k in tqdm(ks):
        indices = selected[k]
        cv_fold_inputs = None
        if selected_in_split is not None:
            cv_fold_inputs = []
            for (train_index, val_index), in_split in zip(splits, selected_in_split):
                X_split = probe_inputs(X_train[:, in_split[k]])
                cv_fold_inputs.append((X_split[train_index], X_split[val_index]))
        best = find_best_reg(
            X_train=probe_inputs(X_train[:, indices]),
            y_train=y_train,
            X_test=probe_inputs(X_test[:, indices]),
            y_test=y_test,
            n_jobs=-1,
            parallel=False,
            penalty=reg_type,
            seed=seed,
            cv_fold_inputs=cv_fold_inputs,
            target_metric=target_metric,
        )
        assert best.val_target_metric is not None
        results.append(
            KSparseProbeResult(
                k=k,
                indices=indices.tolist(),
                metrics=best.metrics,
                val_target_metric=best.val_target_metric,
            )
        )
    return results


def _rows(X: torch.Tensor, index: Any) -> torch.Tensor:
    """X[index], as a view (no copy) when the rows are one contiguous block."""
    index = np.asarray(index)
    if len(index) > 0 and np.array_equal(
        index, np.arange(index[0], index[0] + len(index))
    ):
        return X[int(index[0]) : int(index[0]) + len(index)]
    return X[torch.as_tensor(index, dtype=torch.long)]


def run_sae_eval(
    sae: SAE,
    dataset: str,
    hook_name: str,
    reg_type: RegType,
    setting: Setting,
    model_name: str,
    model_cache_path: str | Path,
    binarize: bool = False,
    num_train: int | None = None,
    corrupt_frac: float | None = None,
    frac: float | None = None,
    device: str = "cuda",
    batch_size: int = 128,
    ks: list[int] | None = None,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    mean_diff_normalization: (
        Literal["mean", "none"] | Callable[[torch.Tensor], torch.Tensor] | None
    ) = None,
    seed: int = 42,
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    leak_free_validation: bool | None = None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
):
    """
    Train k-sparse probes on the k SAE latents that `selection_method` chooses on the
    training set: "norm_mean_diff" (default, the method from the original paper),
    "raw_mean_diff", "correlation", "beam", or a callable
    `select(X_train, y_train, ks) -> {k: indices}` returning, for each k, the indices
    of the k chosen latents. See `sae_probes.latent_selection` for what each method
    does. "beam" runs its search on `device`.

    `target_metric` ("auc" by default, "accuracy" or "f1") is the metric the run is
    tuned for. "beam" searches for the latents with the best training value of it,
    and for every selection method the probe's regularization strength is chosen by
    its value on held-out training rows (accuracy and F1 at the probe's 0.5 threshold;
    F1 is the weighted F1 reported as `test_f1`). With "auc" the strength is chosen
    exactly as in earlier versions. Each result records `target_metric`, the
    validation AUC at the chosen strength (`val_auc`) and the validation value of the
    target metric there (`val_target_metric`).

    `leak_free_validation` controls how the probe's regularization strength is
    validated. The original validation selects latents on all training rows and then
    holds some of them out, so the held-out rows have already influenced the
    selection; leak-free validation selects the latents again inside each validation
    split. None (default): leak-free for every selection method except
    "norm_mean_diff", which keeps the original validation so that existing results
    reproduce exactly. True: leak-free for every method. False: the original
    validation for every method (this lets validation rows influence selection, and
    is there for comparison with older results).

    With `binarize=True` (normal setting), latents are selected on the binarized
    activations that the probe is trained on. Versions up to 0.4.2 ranked latents on
    the continuous activations and binarized afterwards.

    `mean_diff_normalization` is deprecated; use `selection_method`.
    """
    selection_method = resolve_selection_method(
        selection_method, mean_diff_normalization
    )
    check_target_metric(target_metric)
    leak_free = uses_leak_free_validation(selection_method, leak_free_validation)
    activations = generate_sae_activations(
        sae=sae,
        setting=setting,
        dataset=dataset,
        hook_name=hook_name,
        model_name=model_name,
        device=device,
        num_train=num_train,
        frac=frac,
        batch_size=batch_size,
        model_cache_path=model_cache_path,
        seed=seed,
    )

    X_train_sae = activations.X_train
    X_test_sae = activations.X_test
    y_train = activations.y_train
    y_test = activations.y_test

    # Set k values based on setting
    if ks is None:
        if setting == "normal":
            ks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        else:
            ks = [16, 128]

    all_metrics = []
    results = train_k_sparse_probes(
        X_train=X_train_sae,
        y_train=y_train,
        X_test=X_test_sae,
        y_test=y_test,
        ks=ks,
        reg_type=reg_type,
        selection_method=selection_method,
        leak_free_validation=leak_free,
        target_metric=target_metric,
        binarize=binarize and setting == "normal",
        seed=seed,
        device=device,
    )

    for result in results:
        metrics = asdict(result.metrics)

        # Add metadata to metrics
        metrics.update(
            {
                "k": result.k,
                "dataset": dataset,
                "hook_name": hook_name,
                "reg_type": reg_type,
                "binarize": binarize,
                "selection_method": selection_method_name(selection_method),
                "target_metric": target_metric,
                "val_target_metric": result.val_target_metric,
                "leak_free_validation": leak_free,
                "indices": result.indices,
            }
        )

        # Add setting-specific metadata
        if setting == "scarcity":
            metrics["num_train"] = num_train
        elif setting == "imbalance":
            metrics["frac"] = frac

        all_metrics.append(metrics)

    save_path = get_save_metrics_path(
        dataset=dataset,
        hook_name=hook_name,
        reg_type=reg_type,
        binarize=binarize,
        model_name=model_name,
        setting=setting,
        num_train=num_train,
        corrupt_frac=corrupt_frac,
        frac=frac,
        sae_results_path=results_path,
        selection_method=selection_method,
        leak_free_validation=leak_free_validation,
        target_metric=target_metric,
    )

    print(f"Saving results to {save_path}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(all_metrics, f, indent=4, ensure_ascii=False)

    return True


def run_sae_evals(
    sae: SAE,
    model_name: str,
    hook_name: str,
    reg_type: RegType,
    setting: Setting,
    ks: list[int] | None = None,
    binarize: bool = False,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    model_cache_path: str | Path | None = None,
    datasets: list[str] | None = None,
    device: str = "cuda",
    mean_diff_normalization: (
        Literal["mean", "none"] | Callable[[torch.Tensor], torch.Tensor] | None
    ) = None,
    seed: int = 42,
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    leak_free_validation: bool | None = None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
):
    """
    Run the sparse probing benchmark for an SAE on every dataset.

    `selection_method` chooses how the k latents of each k-sparse probe are picked on
    the training set: "norm_mean_diff" (default, the method from the original paper),
    "raw_mean_diff", "correlation", "beam", or a callable
    `select(X_train, y_train, ks) -> {k: indices}` returning, for each k, the indices
    of the k chosen latents (it must be a named function, or have a `name` attribute).
    See `sae_probes.latent_selection` for what each method does. "beam" searches for
    the best set of latents and wants a GPU (`device`). Results for non-default
    methods are saved under separate file names.

    `target_metric` is the metric the run is tuned for: "auc" (default), "accuracy"
    or "f1" (the weighted F1 reported as `test_f1`). It decides what "beam" searches
    for (the latents with the best training value of that metric) and, for every
    selection method, how the probe's regularization strength is chosen (by the
    metric's value on held-out training rows; accuracy and F1 at the probe's 0.5
    threshold). One run is tuned for one metric: run once per metric you report.
    With "auc" the strength is chosen exactly as in earlier versions. Results for
    another target metric are saved under separate file names (`_metric-<name>`).

    `leak_free_validation` controls how the probe's regularization strength is
    validated. The original validation selects latents on all training rows and then
    holds some of them out, so the held-out rows have already influenced the
    selection; leak-free validation selects the latents again inside each validation
    split, on the rows the probe is fitted on. None (default): leak-free for every
    selection method except "norm_mean_diff", which keeps the original validation so
    that existing results reproduce exactly. True: leak-free for every method. False:
    the original validation for every method (this lets validation rows influence
    selection, and is there for comparison with older results).

    `mean_diff_normalization` is deprecated; use `selection_method`.
    """
    selection_method = resolve_selection_method(
        selection_method, mean_diff_normalization
    )
    check_target_metric(target_metric)
    if datasets is None:
        datasets = DATASETS
    with resolve_model_cache_path(model_cache_path) as resolved_cache_path:
        ensure_dataset_activations(
            model_name=model_name,
            dataset_short_names=datasets,
            hook_names=[hook_name],
            model_cache_path=resolved_cache_path,
            device=device,
        )
        for dataset in datasets:
            # Handle different settings
            if setting == "normal":
                save_path = get_save_metrics_path(
                    dataset=dataset,
                    hook_name=hook_name,
                    reg_type=reg_type,
                    binarize=binarize,
                    model_name=model_name,
                    setting=setting,
                    sae_results_path=results_path,
                    selection_method=selection_method,
                    leak_free_validation=leak_free_validation,
                    target_metric=target_metric,
                )
                if save_path.exists():
                    print(
                        f"Skipping dataset {dataset}, hook {hook_name}, reg_type {reg_type}, setting {setting}"
                    )
                else:
                    print(
                        f"Running probe for dataset {dataset}, hook {hook_name}, reg_type {reg_type}, setting {setting}"
                    )
                    success = run_sae_eval(
                        sae=sae,
                        dataset=dataset,
                        hook_name=hook_name,
                        reg_type=reg_type,
                        setting=setting,
                        model_name=model_name,
                        model_cache_path=resolved_cache_path,
                        binarize=binarize,
                        ks=ks,
                        results_path=results_path,
                        device=device,
                        selection_method=selection_method,
                        leak_free_validation=leak_free_validation,
                        target_metric=target_metric,
                        seed=seed,
                    )
                    assert success
            elif setting == "scarcity":
                for num_train in TRAIN_SIZES:
                    if num_train > DATASET_SIZES[dataset] - 100:
                        continue
                    save_path = get_save_metrics_path(
                        dataset=dataset,
                        hook_name=hook_name,
                        reg_type=reg_type,
                        binarize=binarize,
                        model_name=model_name,
                        setting=setting,
                        num_train=num_train,
                        sae_results_path=results_path,
                        selection_method=selection_method,
                        leak_free_validation=leak_free_validation,
                        target_metric=target_metric,
                    )
                    if save_path.exists():
                        print(
                            f"Skipping dataset {dataset}, hook {hook_name}, reg_type {reg_type}, setting {setting}, num_train {num_train}"
                        )
                    else:
                        print(
                            f"Running probe for dataset {dataset}, hook {hook_name}, reg_type {reg_type}, num_train {num_train}, setting {setting}"
                        )
                        success = run_sae_eval(
                            sae=sae,
                            dataset=dataset,
                            hook_name=hook_name,
                            reg_type=reg_type,
                            setting=setting,
                            model_name=model_name,
                            model_cache_path=resolved_cache_path,
                            num_train=num_train,
                            ks=ks,
                            results_path=results_path,
                            device=device,
                            selection_method=selection_method,
                            leak_free_validation=leak_free_validation,
                            target_metric=target_metric,
                            seed=seed,
                        )
                        assert success
            elif setting == "imbalance":
                for frac in FRACS:
                    save_path = get_save_metrics_path(
                        dataset=dataset,
                        hook_name=hook_name,
                        reg_type=reg_type,
                        binarize=binarize,
                        model_name=model_name,
                        setting=setting,
                        frac=frac,
                        sae_results_path=results_path,
                        selection_method=selection_method,
                        leak_free_validation=leak_free_validation,
                        target_metric=target_metric,
                    )
                    if save_path.exists():
                        print(
                            f"Skipping dataset {dataset}, hook {hook_name}, reg_type {reg_type}, frac {frac}, setting {setting}"
                        )
                    else:
                        print(
                            f"Running probe for dataset {dataset}, hook {hook_name}, reg_type {reg_type}, frac {frac}, setting {setting}"
                        )
                        success = run_sae_eval(
                            sae=sae,
                            dataset=dataset,
                            hook_name=hook_name,
                            reg_type=reg_type,
                            setting=setting,
                            model_name=model_name,
                            model_cache_path=resolved_cache_path,
                            frac=frac,
                            ks=ks,
                            results_path=results_path,
                            device=device,
                            selection_method=selection_method,
                            leak_free_validation=leak_free_validation,
                            target_metric=target_metric,
                            seed=seed,
                        )
                        assert success
            else:
                raise ValueError(f"Invalid setting: {setting}")

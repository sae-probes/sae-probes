import importlib
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from sae_lens import SAE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformer_lens import HookedTransformer

from sae_probes import latent_selection
from sae_probes.constants import RegType, Setting
from sae_probes.generate_sae_activations import generate_sae_activations
from sae_probes.latent_selection import (
    SelectionMethod,
    beam_search,
    correlation_scores,
    mean_diff_selection_fn,
    select_latents,
)
from sae_probes.run_sae_evals import (
    get_save_metrics_path,
    get_sorted_indices,
    mean_act_normalization,
    resolve_selection_method,
    run_sae_eval,
    run_sae_evals,
    train_k_sparse_probes,
)
from sae_probes.utils_data import (
    get_class_imbalance,
    get_dataset_sizes,
    get_training_sizes,
)
from sae_probes.utils_training import (
    _best_strength_index,
    find_best_reg,
    get_cv,
    get_splits,
)
from tests.helpers import TEST_DATASET_NAME, generate_model_activations

# sae_probes/__init__.py re-exports the run_sae_evals function, which shadows the
# submodule, so grab the module itself for monkeypatching
run_sae_evals_module = importlib.import_module("sae_probes.run_sae_evals")


def test_mean_act_normalization_basic() -> None:
    # Test basic normalization with positive values
    X_sae = torch.tensor([[1.0, 2.0, 0.0], [2.0, 0.0, 3.0], [0.0, 4.0, 6.0]])

    result = mean_act_normalization(X_sae)

    # Check that result has same shape
    assert result.shape == X_sae.shape

    # Manually calculate expected values
    # Column 0: values [1.0, 2.0, 0.0], non-zero count = 2, sum = 3.0, mean = 1.5
    # Column 1: values [2.0, 0.0, 4.0], non-zero count = 2, sum = 6.0, mean = 3.0
    # Column 2: values [0.0, 3.0, 6.0], non-zero count = 2, sum = 9.0, mean = 4.5

    expected = torch.tensor(
        [
            [1.0 / 1.5, 2.0 / 3.0, 0.0 / 4.5],
            [2.0 / 1.5, 0.0 / 3.0, 3.0 / 4.5],
            [0.0 / 1.5, 4.0 / 3.0, 6.0 / 4.5],
        ]
    )

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_mean_act_normalization_with_negative_values() -> None:
    # Test that negative values are handled correctly (abs is taken)
    X_sae = torch.tensor([[-1.0, 2.0, 0.0], [2.0, 0.0, -3.0], [0.0, -4.0, 6.0]])

    result = mean_act_normalization(X_sae)

    # Check that result has same shape
    assert result.shape == X_sae.shape

    # Manually calculate expected values using abs for means
    # Column 0: abs values [1.0, 2.0, 0.0], non-zero count = 2, sum = 3.0, mean = 1.5
    # Column 1: abs values [2.0, 0.0, 4.0], non-zero count = 2, sum = 6.0, mean = 3.0
    # Column 2: abs values [0.0, 3.0, 6.0], non-zero count = 2, sum = 9.0, mean = 4.5

    expected = torch.tensor(
        [
            [-1.0 / 1.5, 2.0 / 3.0, 0.0 / 4.5],
            [2.0 / 1.5, 0.0 / 3.0, -3.0 / 4.5],
            [0.0 / 1.5, -4.0 / 3.0, 6.0 / 4.5],
        ]
    )

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_mean_act_normalization_all_zeros_column() -> None:
    # Test handling of columns with all zeros
    X_sae = torch.tensor([[1.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]])

    result = mean_act_normalization(X_sae)

    # Check that result has same shape
    assert result.shape == X_sae.shape

    # Column 1 has all zeros, so col_means[1] = 0 / (0 + 1e-6) = 0
    # Division by (0 + 1e-6) should give very large values
    # Column 0: mean = 3.0/2 = 1.5
    # Column 2: mean = 6.0/2 = 3.0

    expected = torch.tensor(
        [
            [1.0 / 1.5, 0.0 / 1e-6, 2.0 / 3.0],
            [2.0 / 1.5, 0.0 / 1e-6, 0.0 / 3.0],
            [0.0 / 1.5, 0.0 / 1e-6, 4.0 / 3.0],
        ]
    )

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_mean_act_normalization_single_row() -> None:
    # Test with single row
    X_sae = torch.tensor([[1.0, 2.0, 0.0, -3.0]])

    result = mean_act_normalization(X_sae)

    # Each column has at most one non-zero value, so means are just the abs values
    expected = torch.tensor([[1.0 / 1.0, 2.0 / 2.0, 0.0 / 1e-6, -3.0 / 3.0]])

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_mean_act_normalization_single_column() -> None:
    # Test with single column
    X_sae = torch.tensor([[1.0], [0.0], [2.0], [-1.0]])

    result = mean_act_normalization(X_sae)

    # Column has values [1.0, 0.0, 2.0, -1.0], abs sum = 4.0, non-zero count = 3, mean = 4.0/3
    expected = torch.tensor(
        [[1.0 / (4.0 / 3)], [0.0 / (4.0 / 3)], [2.0 / (4.0 / 3)], [-1.0 / (4.0 / 3)]]
    )

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)


def test_get_sorted_indices_without_normalization() -> None:
    X_train_sae = torch.tensor(
        [
            [1.0, 2.0, 0.0],
            [2.0, 3.0, 1.0],
            [0.0, 0.0, 5.0],
            [0.0, 1.0, 4.0],
        ]
    )
    y_train = torch.tensor([0, 0, 1, 1])

    sorted_indices = get_sorted_indices(X_train_sae, y_train, "raw_mean_diff")

    class_0_mean = torch.tensor([1.5, 2.5, 0.5])
    class_1_mean = torch.tensor([0.0, 0.5, 4.5])
    diff = torch.abs(class_1_mean - class_0_mean)

    expected_order = torch.argsort(diff, descending=True)

    torch.testing.assert_close(sorted_indices, expected_order)


def test_get_sorted_indices_with_mean_normalization() -> None:
    X_train_sae = torch.tensor(
        [
            [1.0, 10.0, 0.0],
            [2.0, 20.0, 1.0],
            [0.0, 0.0, 100.0],
            [0.0, 5.0, 200.0],
        ]
    )
    y_train = torch.tensor([0, 0, 1, 1])

    sorted_indices = get_sorted_indices(X_train_sae, y_train, "norm_mean_diff")
    assert torch.equal(sorted_indices, get_sorted_indices(X_train_sae, y_train))

    X_normalized = mean_act_normalization(X_train_sae)
    class_0_mean = X_normalized[y_train == 0].mean(dim=0)
    class_1_mean = X_normalized[y_train == 1].mean(dim=0)
    diff = torch.abs(class_1_mean - class_0_mean)
    expected_order = torch.argsort(diff, descending=True)

    torch.testing.assert_close(sorted_indices, expected_order)


def test_get_sorted_indices_with_custom_normalization() -> None:
    X_train_sae = torch.tensor(
        [
            [1.0, 5.0, 100.0],
            [2.0, 6.0, 200.0],
            [10.0, 6.0, 105.0],
            [11.0, 7.0, 110.0],
        ]
    )
    y_train = torch.tensor([0, 0, 1, 1])

    def keep_first_dim_only(X: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(X)
        result[:, 0] = X[:, 0]
        return result

    sorted_indices = select_latents(
        X_train_sae, y_train, [3], mean_diff_selection_fn(keep_first_dim_only)
    )[3]

    expected_indices = torch.tensor([0, 1, 2])

    torch.testing.assert_close(sorted_indices, expected_indices)

    sorted_indices_without_norm = get_sorted_indices(
        X_train_sae, y_train, "raw_mean_diff"
    )
    expected_indices_without_norm = torch.tensor([2, 0, 1])
    torch.testing.assert_close(
        sorted_indices_without_norm, expected_indices_without_norm
    )


def test_get_sorted_indices_different_normalizations_produce_different_results() -> (
    None
):
    X_train_sae = torch.tensor(
        [
            [1.0, 100.0, 0.0],
            [2.0, 200.0, 1.0],
            [0.0, 0.0, 50.0],
            [0.0, 10.0, 60.0],
        ]
    )
    y_train = torch.tensor([0, 0, 1, 1])

    indices_without_norm = get_sorted_indices(X_train_sae, y_train, "raw_mean_diff")
    indices_with_norm = get_sorted_indices(X_train_sae, y_train, "norm_mean_diff")

    assert not torch.equal(indices_without_norm, indices_with_norm)


def test_get_sorted_indices_sorts_by_absolute_difference() -> None:
    X_train_sae = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, -3.0, 2.0, 5.0],
            [1.0, -3.0, 2.0, 5.0],
        ]
    )
    y_train = torch.tensor([0, 0, 1, 1])

    sorted_indices = get_sorted_indices(X_train_sae, y_train, "raw_mean_diff")

    expected_indices = torch.tensor([3, 1, 2, 0])

    torch.testing.assert_close(sorted_indices, expected_indices)


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_eval_normal_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "normal"
    batch_size: int = 32

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    success: bool = run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        device="cpu",
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        batch_size=batch_size,
        ks=[1, 2, 4, 8],
    )
    assert success

    expected_save_path: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path,
    )
    assert expected_save_path.exists(), f"Expected file not found: {expected_save_path}"

    with open(expected_save_path) as f:
        results: list[dict] = json.load(f)

    assert isinstance(results, list)
    assert len(results) == 4
    for item in results:
        assert "k" in item
        assert "dataset" in item
        assert item["dataset"] == TEST_DATASET_NAME
        assert "hook_name" in item
        assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
        assert "reg_type" in item
        assert item["reg_type"] == reg_type
        assert "binarize" in item
        assert not item["binarize"]
        assert "test_f1" in item
        assert item["test_f1"] >= 0.1
        assert "test_acc" in item
        assert item["test_acc"] >= 0.1
        assert "test_auc" in item
        assert item["test_auc"] >= 0.1
        assert "val_auc" in item
        assert item["val_auc"] >= 0.1


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_eval_scarcity_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "scarcity"
    batch_size: int = 32
    num_train: int = 50  # Small number for testing scarcity

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    success: bool = run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        device="cpu",
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        batch_size=batch_size,
        ks=[1, 2],  # Smaller k list for faster test
        num_train=num_train,
    )
    assert success

    expected_save_path: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path,
        num_train=num_train,
    )
    assert expected_save_path.exists(), f"Expected file not found: {expected_save_path}"

    with open(expected_save_path) as f:
        results: list[dict] = json.load(f)

    assert isinstance(results, list)
    assert len(results) == 2  # Matches the number of ks
    for item in results:
        assert "k" in item
        assert "dataset" in item
        assert item["dataset"] == TEST_DATASET_NAME
        assert "hook_name" in item
        assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
        assert "reg_type" in item
        assert item["reg_type"] == reg_type
        assert "binarize" in item
        assert not item["binarize"]
        assert "test_f1" in item
        assert item["test_f1"] >= 0.0  # Looser bound for scarcity
        assert "test_acc" in item
        assert item["test_acc"] >= 0.0  # Looser bound for scarcity
        assert "test_auc" in item
        assert item["test_auc"] >= 0.0  # Looser bound for scarcity
        assert "val_auc" in item
        assert item["val_auc"] >= 0.0  # Looser bound for scarcity
        assert "num_train" in item
        assert item["num_train"] == num_train


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_eval_imbalance_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "imbalance"
    batch_size: int = 32
    frac: float = 0.1  # Small fraction for testing imbalance

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    success: bool = run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        device="cpu",
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        batch_size=batch_size,
        ks=[1, 2],  # Smaller k list for faster test
        frac=frac,
    )
    assert success

    expected_save_path: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path,
        frac=frac,
    )
    assert expected_save_path.exists(), f"Expected file not found: {expected_save_path}"

    with open(expected_save_path) as f:
        results: list[dict] = json.load(f)

    assert isinstance(results, list)
    assert len(results) == 2  # Matches the number of ks
    for item in results:
        assert "k" in item
        assert "dataset" in item
        assert item["dataset"] == TEST_DATASET_NAME
        assert "hook_name" in item
        assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
        assert "reg_type" in item
        assert item["reg_type"] == reg_type
        assert "binarize" in item
        assert not item["binarize"]
        assert "test_f1" in item
        assert item["test_f1"] >= 0.0  # Looser bound for imbalance
        assert "test_acc" in item
        assert item["test_acc"] >= 0.0  # Looser bound for imbalance
        assert "test_auc" in item
        assert item["test_auc"] >= 0.0  # Looser bound for imbalance
        assert "val_auc" in item
        assert item["val_auc"] >= 0.0  # Looser bound for imbalance
        assert "frac" in item
        assert item["frac"] == frac


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_evals_normal_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "normal"

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    run_sae_evals(
        sae=gpt2_l4_sae,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        ks=[1, 2, 4, 8],
        datasets=[TEST_DATASET_NAME],
        device="cpu",
    )

    expected_save_path: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path,
    )
    assert expected_save_path.exists(), f"Expected file not found: {expected_save_path}"

    with open(expected_save_path) as f:
        results: list[dict] = json.load(f)

    assert isinstance(results, list)
    assert len(results) == 4
    for item in results:
        assert "k" in item
        assert "dataset" in item
        assert item["dataset"] == TEST_DATASET_NAME
        assert "hook_name" in item
        assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
        assert "reg_type" in item
        assert item["reg_type"] == reg_type
        assert "binarize" in item
        assert not item["binarize"]
        assert "test_f1" in item
        assert item["test_f1"] >= 0.1
        assert "test_acc" in item
        assert item["test_acc"] >= 0.1
        assert "test_auc" in item
        assert item["test_auc"] >= 0.1
        assert "val_auc" in item
        assert item["val_auc"] >= 0.1


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_evals_scarcity_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "scarcity"

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    run_sae_evals(
        sae=gpt2_l4_sae,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        ks=[1, 2],  # Smaller k list for faster test
        datasets=[TEST_DATASET_NAME],
        device="cpu",
    )

    # For scarcity setting, run_sae_evals creates multiple files for different num_train values
    # We'll check that at least one file exists and has the expected structure
    train_sizes = get_training_sizes()
    dataset_sizes = get_dataset_sizes()

    # Find valid training sizes for this dataset
    valid_train_sizes = [
        size for size in train_sizes if size <= dataset_sizes[TEST_DATASET_NAME] - 100
    ]
    assert len(valid_train_sizes) > 0, "No valid training sizes found"

    # Check that at least one result file was created
    found_valid_result = False
    for num_train in valid_train_sizes:
        expected_save_path: Path = get_save_metrics_path(
            dataset=TEST_DATASET_NAME,
            hook_name=f"blocks.{layer}.hook_resid_post",
            reg_type=reg_type,
            model_name=model_name,
            setting=setting,
            sae_results_path=sae_results_path,
            num_train=num_train,
        )
        if expected_save_path.exists():
            found_valid_result = True
            with open(expected_save_path) as f:
                results: list[dict] = json.load(f)

            assert isinstance(results, list)
            assert len(results) == 2  # Matches the number of ks
            for item in results:
                assert "k" in item
                assert "dataset" in item
                assert item["dataset"] == TEST_DATASET_NAME
                assert "hook_name" in item
                assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
                assert "reg_type" in item
                assert item["reg_type"] == reg_type
                assert "binarize" in item
                assert not item["binarize"]
                assert "test_f1" in item
                assert item["test_f1"] >= 0.0  # Looser bound for scarcity
                assert "test_acc" in item
                assert item["test_acc"] >= 0.0  # Looser bound for scarcity
                assert "test_auc" in item
                assert item["test_auc"] >= 0.0  # Looser bound for scarcity
                assert "val_auc" in item
                assert item["val_auc"] >= 0.0  # Looser bound for scarcity
                assert "num_train" in item
                assert item["num_train"] == num_train
            break

    assert found_valid_result, "No valid result files found for scarcity setting"


@pytest.mark.parametrize("reg_type", ["l1", "l2"])
def test_run_sae_evals_imbalance_setting(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer, reg_type: RegType
) -> None:
    sae_results_path = tmp_path / "sae_cache"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "imbalance"

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    run_sae_evals(
        sae=gpt2_l4_sae,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        results_path=sae_results_path,
        model_cache_path=model_cache_path,
        ks=[1, 2],  # Smaller k list for faster test
        datasets=[TEST_DATASET_NAME],
        device="cpu",
    )

    # For imbalance setting, run_sae_evals creates multiple files for different frac values
    # We'll check that at least one file exists and has the expected structure
    fracs = get_class_imbalance()

    # Check that at least one result file was created
    found_valid_result = False
    for frac in fracs:
        expected_save_path: Path = get_save_metrics_path(
            dataset=TEST_DATASET_NAME,
            hook_name=f"blocks.{layer}.hook_resid_post",
            reg_type=reg_type,
            model_name=model_name,
            setting=setting,
            sae_results_path=sae_results_path,
            frac=frac,
        )
        if expected_save_path.exists():
            found_valid_result = True
            with open(expected_save_path) as f:
                results: list[dict] = json.load(f)

            assert isinstance(results, list)
            assert len(results) == 2  # Matches the number of ks
            for item in results:
                assert "k" in item
                assert "dataset" in item
                assert item["dataset"] == TEST_DATASET_NAME
                assert "hook_name" in item
                assert item["hook_name"] == f"blocks.{layer}.hook_resid_post"
                assert "reg_type" in item
                assert item["reg_type"] == reg_type
                assert "binarize" in item
                assert not item["binarize"]
                assert "test_f1" in item
                assert item["test_f1"] >= 0.0  # Looser bound for imbalance
                assert "test_acc" in item
                assert item["test_acc"] >= 0.0  # Looser bound for imbalance
                assert "test_auc" in item
                assert item["test_auc"] >= 0.0  # Looser bound for imbalance
                assert "val_auc" in item
                assert item["val_auc"] >= 0.0  # Looser bound for imbalance
                assert "frac" in item
                assert item["frac"] == frac
            break

    assert found_valid_result, "No valid result files found for imbalance setting"


def test_run_sae_eval_different_selection_methods_produce_different_indices(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer
) -> None:
    sae_results_path_mean = tmp_path / "sae_cache_mean"
    sae_results_path_none = tmp_path / "sae_cache_none"
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    model_name: str = "gpt2"
    setting: Setting = "normal"
    batch_size: int = 32
    reg_type: RegType = "l1"

    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])

    success_mean: bool = run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        device="cpu",
        results_path=sae_results_path_mean,
        model_cache_path=model_cache_path,
        batch_size=batch_size,
        ks=[16],
        selection_method="norm_mean_diff",
    )
    assert success_mean

    success_none: bool = run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        setting=setting,
        model_name=model_name,
        device="cpu",
        results_path=sae_results_path_none,
        model_cache_path=model_cache_path,
        batch_size=batch_size,
        ks=[16],
        selection_method="raw_mean_diff",
    )
    assert success_none

    save_path_mean: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path_mean,
    )
    save_path_none: Path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type=reg_type,
        model_name=model_name,
        setting=setting,
        sae_results_path=sae_results_path_none,
        selection_method="raw_mean_diff",
    )

    with open(save_path_mean) as f:
        results_mean: list[dict] = json.load(f)
    with open(save_path_none) as f:
        results_none: list[dict] = json.load(f)

    indices_mean = results_mean[0]["indices"]
    indices_none = results_none[0]["indices"]

    assert indices_mean != indices_none


def test_run_sae_eval_binarize_thresholds_at_nonzero(
    gpt2_l4_sae: SAE,
    tmp_path: Path,
    gpt2_model: HookedTransformer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_cache_path = tmp_path / "model_cache"
    layer: int = 4
    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])

    captured_activations = []
    captured_probe_inputs = []

    def capture_activations(**kwargs):
        activations = generate_sae_activations(**kwargs)
        captured_activations.append(activations)
        return activations

    def capture_probe_inputs(**kwargs):
        captured_probe_inputs.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(
        run_sae_evals_module, "generate_sae_activations", capture_activations
    )
    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)

    run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=f"blocks.{layer}.hook_resid_post",
        reg_type="l2",
        setting="normal",
        model_name="gpt2",
        device="cpu",
        results_path=tmp_path / "sae_cache",
        model_cache_path=model_cache_path,
        batch_size=32,
        ks=[16],
        binarize=True,
    )

    activations = captured_activations[0]
    probe_inputs = captured_probe_inputs[0]
    # latents are ranked on the binarized activations the probe is trained on
    indices = get_sorted_indices(activations.X_train != 0, activations.y_train)[:16]
    indices_from_continuous = get_sorted_indices(
        activations.X_train, activations.y_train
    )[:16]
    assert indices.tolist() != indices_from_continuous.tolist()
    raw_train = activations.X_train[:, indices]
    raw_test = activations.X_test[:, indices]

    # make sure there are small nonzero activations that a higher threshold would drop
    assert ((raw_train > 0) & (raw_train <= 1)).any()
    torch.testing.assert_close(probe_inputs["X_train"], raw_train != 0)
    torch.testing.assert_close(probe_inputs["X_test"], raw_test != 0)


@pytest.mark.parametrize("selection_method", ["raw_mean_diff", "correlation", "beam"])
def test_run_sae_eval_selection_method_ranks_latents_on_probe_inputs(
    gpt2_l4_sae: SAE,
    tmp_path: Path,
    gpt2_model: HookedTransformer,
    monkeypatch: pytest.MonkeyPatch,
    selection_method: SelectionMethod,
) -> None:
    model_cache_path = tmp_path / "model_cache"
    results_path = tmp_path / "sae_cache"
    layer: int = 4
    hook_name = f"blocks.{layer}.hook_resid_post"
    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])

    captured_activations = []
    captured_probe_inputs = []

    def capture_activations(**kwargs):
        activations = generate_sae_activations(**kwargs)
        captured_activations.append(activations)
        return activations

    def capture_probe_inputs(**kwargs):
        captured_probe_inputs.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(
        run_sae_evals_module, "generate_sae_activations", capture_activations
    )
    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)

    for binarize in (False, True):
        run_sae_eval(
            sae=gpt2_l4_sae,
            dataset=TEST_DATASET_NAME,
            hook_name=hook_name,
            reg_type="l2",
            setting="normal",
            model_name="gpt2",
            device="cpu",
            results_path=results_path,
            model_cache_path=model_cache_path,
            batch_size=32,
            ks=[4],
            binarize=binarize,
            selection_method=selection_method,
        )

    activations = captured_activations[0]
    # continuous probes select on the continuous activations
    indices = select_latents(
        activations.X_train, activations.y_train, [4], selection_method
    )[4]
    torch.testing.assert_close(
        captured_probe_inputs[0]["X_train"], activations.X_train[:, indices]
    )
    # binarized probes select on the binarized activations the probe is trained on
    indices_binarized = select_latents(
        activations.X_train != 0, activations.y_train, [4], selection_method
    )[4]
    # every method other than the default validates without a leak from selection
    assert all(call["cv_fold_inputs"] is not None for call in captured_probe_inputs)
    torch.testing.assert_close(
        captured_probe_inputs[1]["X_train"],
        activations.X_train[:, indices_binarized] != 0,
    )

    for binarize in (False, True):
        save_path = get_save_metrics_path(
            dataset=TEST_DATASET_NAME,
            hook_name=hook_name,
            reg_type="l2",
            model_name="gpt2",
            sae_results_path=results_path,
            binarize=binarize,
            selection_method=selection_method,
        )
        assert save_path.name.endswith(f"_sel-{selection_method}.json")
        with open(save_path) as f:
            results = json.load(f)
        assert [item["selection_method"] for item in results] == [selection_method]
        assert [item["leak_free_validation"] for item in results] == [True]
        assert [item["binarize"] for item in results] == [binarize]
    # the default method's result file is not written
    assert not get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        model_name="gpt2",
        sae_results_path=results_path,
    ).exists()


def test_run_sae_eval_default_selection_is_recorded_as_norm_mean_diff(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer
) -> None:
    model_cache_path = tmp_path / "model_cache"
    results_path = tmp_path / "sae_cache"
    layer: int = 4
    hook_name = f"blocks.{layer}.hook_resid_post"
    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    run_sae_eval(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        setting="normal",
        model_name="gpt2",
        device="cpu",
        results_path=results_path,
        model_cache_path=model_cache_path,
        batch_size=32,
        ks=[2],
    )
    save_path = get_save_metrics_path(
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        model_name="gpt2",
        sae_results_path=results_path,
    )
    with open(save_path) as f:
        results = json.load(f)
    assert results[0]["selection_method"] == "norm_mean_diff"
    assert results[0]["leak_free_validation"] is False


def test_run_sae_eval_deprecated_mean_diff_normalization_maps_to_selection_method(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer
) -> None:
    model_cache_path = tmp_path / "model_cache"
    results_path = tmp_path / "sae_cache"
    layer: int = 4
    hook_name = f"blocks.{layer}.hook_resid_post"
    generate_model_activations(gpt2_model, model_cache_path, layers=[layer])
    common = dict(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        setting="normal",
        model_name="gpt2",
        device="cpu",
        model_cache_path=model_cache_path,
        batch_size=32,
        ks=[16],
    )
    with pytest.warns(DeprecationWarning, match="mean_diff_normalization"):
        run_sae_eval(
            **common,  # type: ignore[arg-type]
            results_path=results_path / "deprecated",
            mean_diff_normalization="none",
        )
    run_sae_eval(
        **common,  # type: ignore[arg-type]
        results_path=results_path / "new",
        selection_method="raw_mean_diff",
    )
    results = []
    for folder in ("deprecated", "new"):
        save_path = get_save_metrics_path(
            dataset=TEST_DATASET_NAME,
            hook_name=hook_name,
            reg_type="l2",
            model_name="gpt2",
            sae_results_path=results_path / folder,
            selection_method="raw_mean_diff",
        )
        with open(save_path) as f:
            results.append(json.load(f))
    assert results[0][0]["indices"] == results[1][0]["indices"]
    assert results[0][0]["selection_method"] == "raw_mean_diff"


def test_resolve_selection_method() -> None:
    assert resolve_selection_method() == "norm_mean_diff"
    assert resolve_selection_method("beam") == "beam"
    with pytest.raises(ValueError, match="Invalid selection_method"):
        resolve_selection_method("auc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs a name"):
        resolve_selection_method(lambda X, y, ks: {k: torch.arange(k) for k in ks})  # noqa: ARG005
    with pytest.warns(DeprecationWarning):
        assert resolve_selection_method("norm_mean_diff", "mean") == "norm_mean_diff"
    with pytest.warns(DeprecationWarning):
        assert resolve_selection_method("norm_mean_diff", "none") == "raw_mean_diff"

    def double(X: torch.Tensor) -> torch.Tensor:
        return 2 * X

    with pytest.warns(DeprecationWarning):
        selection_fn = resolve_selection_method("norm_mean_diff", double)
    assert callable(selection_fn)
    X = torch.tensor([[0.0, 1.0], [0.0, 3.0], [4.0, 1.0], [2.0, 1.0]])
    y = torch.tensor([0, 0, 1, 1])
    # class-mean differences of 2 * X are [6, 2]
    assert selection_fn(X, y, [1, 2])[2].tolist() == [0, 1]  # type: ignore[operator]

    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="not both"):
        resolve_selection_method("beam", "mean")
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="Invalid mean_diff_normalization"),
    ):
        resolve_selection_method("norm_mean_diff", "bad")  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# train_k_sparse_probes and leak-free validation
# ----------------------------------------------------------------------------


def _probe_task(
    n_train: int, n_test: int = 60, n_latents: int = 40, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sparse activations with balanced labels. Latent 0 is not an activation but the
    number of the row (training rows are 1..n_train, test rows follow), so that a
    selection function can tell which rows it was given. Latents 1 and 2 carry the
    label.
    """
    generator = torch.Generator().manual_seed(seed)
    n = n_train + n_test
    y = (torch.arange(n) % 2).long()
    X = torch.rand(n, n_latents, generator=generator)
    X = X * (torch.rand(n, n_latents, generator=generator) < 0.3)
    X[:, 1] = X[:, 1] + 0.8 * y
    X[:, 2] = X[:, 2] + 0.5 * (1 - y)
    X[:, 0] = torch.arange(1, n + 1)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _row_numbers(X: torch.Tensor) -> list[int]:
    return X[:, 0].long().tolist()


def _validation_splits(y_train: torch.Tensor, seed: int = 42) -> list:
    placeholder = np.zeros((len(y_train), 1))
    cv = get_cv(placeholder, seed=seed)
    return list(get_splits(cv, placeholder, y_train))  # type: ignore[arg-type]


@pytest.mark.parametrize("n_train", [10, 60, 300])
def test_leak_free_validation_never_selects_on_validation_or_test_rows(
    n_train: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(n_train)
    seen_rows: list[list[int]] = []
    probe_calls = []

    def record_rows(X, y, ks):
        seen_rows.append(_row_numbers(X))
        order = torch.argsort(correlation_scores(X[:, 1:], y), descending=True) + 1
        return {k: order[:k] for k in ks}

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)
    ks = [1, 3]
    results = train_k_sparse_probes(
        X_train, y_train, X_test, y_test, ks, "l2", selection_method=record_rows
    )

    # leave-two-out for n <= 12, 6 folds for n < 128, one held-out block otherwise
    splits = _validation_splits(y_train)
    assert len(splits) == {10: 25, 60: 6, 300: 1}[n_train]
    # one selection on all training rows, and one for each validation split
    assert len(seen_rows) == 1 + len(splits)
    assert seen_rows[0] == list(range(1, n_train + 1))
    for (train_index, val_index), rows in zip(splits, seen_rows[1:]):
        assert rows == [int(i) + 1 for i in train_index]
        assert not set(rows) & {int(i) + 1 for i in val_index}
    # test rows are numbered after the training rows
    assert max(max(rows) for rows in seen_rows) == n_train
    assert min(_row_numbers(X_test)) == n_train + 1

    # each split is validated on the latents selected inside it; the final probe uses
    # the latents selected on all training rows
    for k, result, call in zip(ks, results, probe_calls):
        selected = record_rows(X_train, y_train, [k])[k]
        assert result.k == k and result.indices == selected.tolist()
        torch.testing.assert_close(call["X_train"], X_train[:, selected])
        torch.testing.assert_close(call["X_test"], X_test[:, selected])
        assert len(call["cv_fold_inputs"]) == len(splits)
        for (train_index, val_index), fold in zip(splits, call["cv_fold_inputs"]):
            train_index = torch.as_tensor(np.asarray(train_index))
            val_index = torch.as_tensor(np.asarray(val_index))
            in_split = record_rows(X_train[train_index], y_train[train_index], [k])[k]
            torch.testing.assert_close(fold[0], X_train[train_index][:, in_split])
            torch.testing.assert_close(fold[1], X_train[val_index][:, in_split])
        assert 0.0 <= result.metrics.val_auc <= 1.0


def test_default_method_keeps_the_original_validation_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(300, n_latents=120)
    probe_calls = []

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)
    ks = [1, 4, 16]
    results = train_k_sparse_probes(X_train, y_train, X_test, y_test, ks, "l1")
    assert all(call["cv_fold_inputs"] is None for call in probe_calls)

    # the pipeline as it was before selection methods existed
    X_normalized = mean_act_normalization(X_train)
    diff = X_normalized[y_train == 1].mean(dim=0) - X_normalized[y_train == 0].mean(
        dim=0
    )
    sorted_indices = torch.argsort(torch.abs(diff), descending=True, stable=True)
    for k, result in zip(ks, results):
        top = sorted_indices[:k]
        expected = find_best_reg(
            X_train=X_train[:, top],
            y_train=y_train,
            X_test=X_test[:, top],
            y_test=y_test,
            n_jobs=-1,
            parallel=False,
            penalty="l1",
            seed=42,
        )
        assert result.indices == top.tolist()
        # exactly the same numbers, not approximately
        assert asdict(result.metrics) == asdict(expected.metrics)

    explicit = train_k_sparse_probes(
        X_train,
        y_train,
        X_test,
        y_test,
        ks,
        "l1",
        selection_method="norm_mean_diff",
        leak_free_validation=False,
    )
    assert explicit == results


def test_leak_free_validation_can_be_turned_on_for_the_default_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(300)
    seen_rows: list[list[int]] = []
    original_scores = latent_selection.norm_mean_diff_scores

    def record_rows(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        seen_rows.append(_row_numbers(X))
        return original_scores(X, y)

    monkeypatch.setattr(latent_selection, "norm_mean_diff_scores", record_rows)
    args = (X_train, y_train, X_test, y_test, [2, 8], "l2")

    default = train_k_sparse_probes(*args)
    assert seen_rows == [list(range(1, 301))]

    seen_rows.clear()
    leak_free = train_k_sparse_probes(*args, leak_free_validation=True)
    # validation holds out the last 60 of the 300 training rows: the latents it uses are
    # selected on the first 240 only
    assert seen_rows == [list(range(1, 301)), list(range(1, 241))]
    # the latents of the final probe do not change
    assert [r.indices for r in leak_free] == [r.indices for r in default]


@pytest.mark.parametrize("selection_method", ["correlation", "beam", "callable"])
def test_leak_free_validation_can_be_turned_off(
    selection_method, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(300)
    probe_calls = []

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    def first_latents(X, y, ks):  # noqa: ARG001
        return {k: torch.arange(1, k + 1) for k in ks}

    if selection_method == "callable":
        selection_method = first_latents
    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)
    args = (X_train, y_train, X_test, y_test, [2], "l2", selection_method)
    for leak_free_validation, expected in ((None, True), (True, True), (False, False)):
        probe_calls.clear()
        train_k_sparse_probes(*args, leak_free_validation=leak_free_validation)
        assert (probe_calls[0]["cv_fold_inputs"] is not None) is expected


def test_leak_free_validation_removes_the_optimism_from_selection() -> None:
    # labels that have nothing to do with the activations
    generator = torch.Generator().manual_seed(0)
    X_train = torch.rand(300, 3000, generator=generator)
    X_test = torch.rand(200, 3000, generator=generator)
    y_train = (torch.randperm(300, generator=generator) % 2).long()
    y_test = (torch.randperm(200, generator=generator) % 2).long()
    args = (X_train, y_train, X_test, y_test, [16], "l2", "correlation")

    (original,) = train_k_sparse_probes(*args, leak_free_validation=False)
    (leak_free,) = train_k_sparse_probes(*args)

    assert original.indices == leak_free.indices
    # 16 latents picked out of 3,000 for their correlation with the labels of all
    # training rows also "predict" the held-out training rows
    assert original.metrics.val_auc > leak_free.metrics.val_auc + 0.15
    assert leak_free.metrics.val_auc < 0.7
    assert abs(original.metrics.test_auc - 0.5) < 0.15


def test_train_k_sparse_probes_with_few_rows_and_binarized_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe_calls = []

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)

    # 3 or fewer training rows: no validation at all, so nothing to select again
    X_train, y_train, X_test, y_test = _probe_task(3)
    train_k_sparse_probes(X_train, y_train, X_test, y_test, [2], "l2", "correlation")
    assert probe_calls[0]["cv_fold_inputs"] is None

    probe_calls.clear()
    X_train, y_train, X_test, y_test = _probe_task(200)
    (result,) = train_k_sparse_probes(
        X_train, y_train, X_test, y_test, [3], "l2", "beam", binarize=True
    )
    selected = select_latents(X_train != 0, y_train, [3], "beam")[3]
    assert result.indices == selected.tolist()
    in_split = select_latents(X_train[:160] != 0, y_train[:160], [3], "beam")[3]
    (fold,) = probe_calls[0]["cv_fold_inputs"]
    assert probe_calls[0]["X_train"].dtype == torch.bool
    torch.testing.assert_close(fold[0], X_train[:160][:, in_split] != 0)
    torch.testing.assert_close(fold[1], X_train[160:][:, in_split] != 0)


def test_leak_free_validation_limits_the_beam_by_the_rows_of_each_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(300)
    probe_calls = []

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)
    k = 14
    (result,) = train_k_sparse_probes(
        X_train, y_train, X_test, y_test, [k], "l2", "beam"
    )

    # 150 training rows per class: up to 15 latents are searched, so all 14 are
    searched = beam_search(X_train, y_train, [k], rows_per_searched_latent=None)[k]
    assert result.indices == searched.tolist()

    # validation holds out the last 60 rows. The 240 rows the selection is given
    # there have 120 per class: 12 latents are searched, and 2 follow in order of
    # correlation with the labels of those rows
    X_inner, y_inner = X_train[:240], y_train[:240]
    searched_inner = beam_search(X_inner, y_inner, [12], rows_per_searched_latent=None)
    base = searched_inner[12].tolist()
    by_correlation = torch.argsort(
        correlation_scores(X_inner, y_inner), descending=True, stable=True
    )
    rest = [i for i in by_correlation.tolist() if i not in set(base)]
    in_split = base + rest[:2]
    (fold,) = probe_calls[0]["cv_fold_inputs"]
    torch.testing.assert_close(fold[0], X_inner[:, in_split])
    torch.testing.assert_close(fold[1], X_train[240:][:, in_split])


# ----------------------------------------------------------------------------
# the target metric
# ----------------------------------------------------------------------------

STRENGTHS = np.logspace(5, -5, 10)


def _validation_table(
    X_train: torch.Tensor, y_train: torch.Tensor, seed: int = 42
) -> list[dict[str, float]]:
    """
    For each regularization strength (weakest first), the validation AUC, accuracy
    and F1 of an L2 probe fitted on the rows before the held-out block, computed
    without find_best_reg.
    """
    ((train_index, val_index),) = _validation_splits(y_train, seed)
    y_val = y_train[val_index].numpy()
    table = []
    for C in STRENGTHS:
        model = LogisticRegression(C=C, random_state=seed, max_iter=1000)
        # (fitted on tensors, as find_best_reg does: scikit-learn then works in float64)
        model.fit(X_train[train_index], y_train[train_index])
        predicted = model.predict(X_train[val_index])
        table.append(
            {
                "C": float(C),
                "auc": float(
                    roc_auc_score(y_val, model.predict_proba(X_train[val_index])[:, 1])
                ),
                "accuracy": float(accuracy_score(y_val, predicted)),
                "f1": float(
                    f1_score(y_val, predicted, average="weighted", zero_division=0)  # type: ignore[arg-type]
                ),
            }
        )
    return table


def _documented_choice(table: list[dict[str, float]], target_metric: str) -> dict:
    """The row of the table that the documented rule chooses."""
    if target_metric == "auc":
        # the highest validation AUC; of exact ties, the weakest regularization
        return max(table, key=lambda row: row["auc"])
    # the highest validation metric, then the highest validation AUC, then the
    # weakest regularization
    best = max(row[target_metric] for row in table)
    tied = [row for row in table if row[target_metric] >= best - 1e-12]
    best_auc = max(row["auc"] for row in tied)
    tied = [row for row in tied if row["auc"] >= best_auc - 1e-12]
    return max(tied, key=lambda row: row["C"])


def _fit(X_train, y_train, X_test, y_test, **kwargs):
    return find_best_reg(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        penalty="l2",
        seed=42,
        **kwargs,
    )


def test_find_best_reg_with_target_auc_is_the_original_rule() -> None:
    X_train, y_train, X_test, y_test = _probe_task(300)
    X_train, X_test = X_train[:, 1:8], X_test[:, 1:8]
    original = _fit(X_train, y_train, X_test, y_test)
    explicit = _fit(X_train, y_train, X_test, y_test, target_metric="auc")
    chosen = _documented_choice(_validation_table(X_train, y_train), "auc")

    assert original.classifier.C == explicit.classifier.C == chosen["C"]  # type: ignore[attr-defined]
    assert original.metrics == explicit.metrics
    assert original.metrics.val_auc == pytest.approx(chosen["auc"], abs=1e-12)
    # the validation value of the target metric is the validation AUC itself
    assert original.val_target_metric == original.metrics.val_auc
    assert explicit.val_target_metric == explicit.metrics.val_auc
    with pytest.raises(ValueError, match="Invalid target_metric"):
        _fit(X_train, y_train, X_test, y_test, target_metric="precision")


@pytest.mark.parametrize("target_metric", ["accuracy", "f1"])
def test_find_best_reg_breaks_ties_by_auc_and_then_weaker_regularization(
    target_metric: str,
) -> None:
    # noisy labels: the documented rule, applied to a table computed independently
    X_train, y_train, X_test, y_test = _probe_task(300)
    X_train, X_test = X_train[:, 1:8], X_test[:, 1:8]
    table = _validation_table(X_train, y_train)
    chosen = _documented_choice(table, target_metric)
    result = _fit(X_train, y_train, X_test, y_test, target_metric=target_metric)
    assert result.classifier.C == chosen["C"]  # type: ignore[attr-defined]
    assert result.val_target_metric == pytest.approx(chosen[target_metric], abs=1e-12)
    assert result.metrics.val_auc == pytest.approx(chosen["auc"], abs=1e-12)

    # a latent that separates the classes: at least three strengths are perfect on
    # the validation rows, in the metric and in AUC. The target metric then takes
    # the weakest regularization among them (the first of the grid), as AUC does
    generator = torch.Generator().manual_seed(0)
    y = (torch.arange(260) % 2).long()
    X = torch.rand(260, 3, generator=generator)
    X[:, 0] = X[:, 0] + 3.0 * y
    X_train, y_train, X_test, y_test = X[:200], y[:200], X[200:], y[200:]
    table = _validation_table(X_train, y_train)
    perfect = [row for row in table if row[target_metric] == 1.0 and row["auc"] == 1.0]
    assert len(perfect) >= 3 and table[0] in perfect
    chosen = _documented_choice(table, target_metric)
    assert chosen["C"] == max(row["C"] for row in perfect) == STRENGTHS[0]
    by_metric = _fit(X_train, y_train, X_test, y_test, target_metric=target_metric)
    by_auc = _fit(X_train, y_train, X_test, y_test, target_metric="auc")
    assert by_metric.classifier.C == chosen["C"]  # type: ignore[attr-defined]
    assert by_auc.classifier.C == STRENGTHS[0]  # type: ignore[attr-defined]
    assert by_metric.val_target_metric == 1.0 and by_metric.metrics.val_auc == 1.0


def _task_where_auc_and_accuracy_disagree() -> tuple[torch.Tensor, ...]:
    """
    Two latents. The second has a small scale, so the probe only uses it under weak
    regularization. In the 160 rows the probe is fitted on for validation, both carry
    the label. The 40 held-out rows are built so that using the second latent puts
    ten more of them on the right side of the decision threshold (better accuracy),
    but ranks six negatives above positives (worse AUC).
    """
    generator = torch.Generator().manual_seed(0)
    first = torch.randn(160, generator=generator)
    second = torch.randn(160, generator=generator)
    logits = 1.5 * first + 3.0 * second
    y_fit = (torch.rand(160, generator=generator) < torch.sigmoid(logits)).long()
    # held-out rows as (first latent, second latent, label)
    groups = [
        (3.0, 0.0, 1, 10),  # clear positives
        (-3.0, 0.0, 0, 10),  # clear negatives
        (-1.0, 1.0, 1, 10),  # positives that only the second latent gets right
        (-2.0, 0.0, 1, 4),  # positives that are always wrong
        (-5.0, 7.0, 0, 6),  # negatives that the second latent ranks too high
    ]
    held_out = torch.tensor(
        [[a, b, label] for a, b, label, count in groups for _ in range(count)]
    )
    X_train = torch.cat([torch.stack([first, second], dim=1), held_out[:, :2]])
    y_train = torch.cat([y_fit, held_out[:, 2].long()])
    X_test = torch.randn(100, 2, generator=generator)
    y_test = (1.5 * X_test[:, 0] + 3.0 * X_test[:, 1] > 0).long()
    scale = torch.tensor([1.0, 1 / 30])
    return X_train * scale, y_train, X_test * scale, y_test


def test_each_target_metric_chooses_its_own_regularization_strength() -> None:
    X_train, y_train, X_test, y_test = _task_where_auc_and_accuracy_disagree()
    table = _validation_table(X_train, y_train)
    best_auc = _documented_choice(table, "auc")
    best_accuracy = _documented_choice(table, "accuracy")
    # the best validation AUC needs stronger regularization than the best accuracy,
    # and each strength is worse on the other metric
    assert best_auc["C"] < best_accuracy["C"]
    assert best_auc["auc"] > best_accuracy["auc"]
    assert best_accuracy["accuracy"] > best_auc["accuracy"]

    chosen = {
        target_metric: _fit(
            X_train, y_train, X_test, y_test, target_metric=target_metric
        )
        for target_metric in ("auc", "accuracy", "f1")
    }
    assert chosen["auc"].classifier.C == best_auc["C"]  # type: ignore[attr-defined]
    assert chosen["accuracy"].classifier.C == best_accuracy["C"]  # type: ignore[attr-defined]
    assert chosen["f1"].classifier.C == _documented_choice(table, "f1")["C"]  # type: ignore[attr-defined]
    assert chosen["auc"].metrics.val_auc == pytest.approx(best_auc["auc"])
    assert chosen["accuracy"].metrics.val_auc == pytest.approx(best_accuracy["auc"])
    assert chosen["accuracy"].val_target_metric == pytest.approx(
        best_accuracy["accuracy"]
    )

    # the same through the pipeline, for a selection function
    def both_latents(X, y, ks):  # noqa: ARG001
        return {k: torch.arange(k) for k in ks}

    for target_metric, leak_free_validation in product(
        ("auc", "accuracy", "f1"), (False, True)
    ):
        (result,) = train_k_sparse_probes(
            X_train,
            y_train,
            X_test,
            y_test,
            [2],
            "l2",
            both_latents,
            leak_free_validation=leak_free_validation,
            target_metric=target_metric,  # type: ignore[arg-type]
        )
        assert result.metrics == chosen[target_metric].metrics
        assert result.val_target_metric == chosen[target_metric].val_target_metric


@pytest.mark.parametrize("target_metric", ["auc", "accuracy", "f1"])
def test_the_target_metric_reaches_the_beam_and_the_probe(
    target_metric, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_train, y_train, X_test, y_test = _probe_task(200)
    probe_calls = []

    def capture_probe_inputs(**kwargs):
        probe_calls.append(kwargs)
        return find_best_reg(**kwargs)

    monkeypatch.setattr(run_sae_evals_module, "find_best_reg", capture_probe_inputs)
    ks = [1, 3]
    results = train_k_sparse_probes(
        X_train, y_train, X_test, y_test, ks, "l2", "beam", target_metric=target_metric
    )
    searched = beam_search(X_train, y_train, ks, criterion=target_metric)
    in_split = beam_search(X_train[:160], y_train[:160], ks, criterion=target_metric)
    for k, result, call in zip(ks, results, probe_calls):
        assert result.indices == searched[k].tolist()
        assert call["target_metric"] == target_metric
        (fold,) = call["cv_fold_inputs"]
        torch.testing.assert_close(fold[0], X_train[:160][:, in_split[k]])
    # a ranking ignores the target metric when selecting, but not when validating
    probe_calls.clear()
    (ranked,) = train_k_sparse_probes(
        X_train,
        y_train,
        X_test,
        y_test,
        [3],
        "l2",
        "correlation",
        target_metric=target_metric,
    )
    assert (
        ranked.indices
        == select_latents(X_train, y_train, [3], "correlation")[3].tolist()
    )
    assert probe_calls[0]["target_metric"] == target_metric
    with pytest.raises(ValueError, match="Invalid target_metric"):
        train_k_sparse_probes(
            X_train,
            y_train,
            X_test,
            y_test,
            ks,
            "l2",
            target_metric="precision",  # type: ignore[arg-type]
        )


def test_run_sae_eval_records_the_target_metric(
    gpt2_l4_sae: SAE, tmp_path: Path, gpt2_model: HookedTransformer
) -> None:
    model_cache_path = tmp_path / "model_cache"
    results_path = tmp_path / "sae_cache"
    hook_name = "blocks.4.hook_resid_post"
    generate_model_activations(gpt2_model, model_cache_path, layers=[4])
    common = dict(
        sae=gpt2_l4_sae,
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        setting="normal",
        model_name="gpt2",
        device="cpu",
        results_path=results_path,
        model_cache_path=model_cache_path,
        batch_size=32,
        ks=[2],
    )
    path = dict(
        dataset=TEST_DATASET_NAME,
        hook_name=hook_name,
        reg_type="l2",
        model_name="gpt2",
        sae_results_path=results_path,
    )
    run_sae_eval(**common)  # type: ignore[arg-type]
    run_sae_eval(**common, target_metric="f1")  # type: ignore[arg-type]

    default_path = get_save_metrics_path(**path)  # type: ignore[arg-type]
    f1_path = get_save_metrics_path(**path, target_metric="f1")  # type: ignore[arg-type]
    assert default_path.name.endswith("_l2.json")
    assert f1_path.name.endswith("_l2_metric-f1.json")
    with open(default_path) as f:
        (default,) = json.load(f)
    with open(f1_path) as f:
        (for_f1,) = json.load(f)
    assert default["target_metric"] == "auc"
    assert default["val_target_metric"] == default["val_auc"]
    assert for_f1["target_metric"] == "f1"
    assert 0.0 <= for_f1["val_target_metric"] <= 1.0
    assert 0.0 <= for_f1["val_auc"] <= 1.0
    # the latents do not depend on the target metric for a ranking
    assert for_f1["indices"] == default["indices"]


def test_best_strength_index_breaks_ties_by_auc_and_then_weaker_regularization() -> (
    None
):
    # strengths are listed from the weakest to the strongest regularization
    # a single best value of the target metric: nothing to break
    assert _best_strength_index([0.7, 0.9, 0.8], [0.99, 0.50, 0.99]) == 1
    # three strengths share the best accuracy: the one with the highest AUC
    assert _best_strength_index([0.9, 0.9, 0.9, 0.8], [0.70, 0.75, 0.72, 0.99]) == 1
    # two of them also share that AUC: the weaker regularization (the first listed)
    assert _best_strength_index([0.9, 0.9, 0.9, 0.8], [0.75, 0.70, 0.75, 0.99]) == 0
    assert _best_strength_index([0.9, 0.8, 0.9, 0.9], [0.70, 0.99, 0.75, 0.75]) == 2
    assert _best_strength_index([0.9, 0.9, 0.9, 0.9], [0.75, 0.75, 0.75, 0.75]) == 0
    # values within 1e-12 of each other count as tied, larger differences do not
    assert _best_strength_index([0.9, 0.9 - 1e-14, 0.8], [0.6, 0.7, 0.9]) == 1
    assert _best_strength_index([0.9, 0.9 - 1e-9, 0.8], [0.6, 0.7, 0.9]) == 0
    assert _best_strength_index([0.9, 0.9], [0.7, 0.7 + 1e-14]) == 0
    assert _best_strength_index([0.9, 0.9], [0.7, 0.7 + 1e-9]) == 1
    assert _best_strength_index([0.9, 0.9], [0.7 + 1e-9, 0.7]) == 0

from functools import partial
from itertools import product

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from sae_probes.constants import TARGET_METRICS
from sae_probes.latent_selection import (
    DEFAULT_SELECTION_METHOD,
    RANKING_METHODS,
    SELECTION_METHODS,
    _fit_logistic,
    _max_searched_latents,
    _ProbeBeam,
    accuracy_scores,
    auc_scores,
    beam_search,
    correlation_scores,
    f1_scores,
    firing_rate_scores,
    get_sorted_indices,
    mean_act_normalization,
    mean_diff_scores,
    mean_diff_selection_fn,
    norm_mean_diff_scores,
    rank_by,
    raw_mean_diff_scores,
    select_latents,
    selection_method_name,
    uses_leak_free_validation,
)
from sae_probes.run_sae_evals import get_save_metrics_path


def _sparse_activations(
    n_samples: int = 200, n_latents: int = 30, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-negative activations where most entries are exactly zero, like SAE codes."""
    generator = torch.Generator().manual_seed(seed)
    y = (torch.rand(n_samples, generator=generator) < 0.4).long()
    X = torch.rand(n_samples, n_latents, generator=generator)
    X = X * (torch.rand(n_samples, n_latents, generator=generator) < 0.3)
    # make some latents informative about the label
    X[:, 0] = X[:, 0] + 2.0 * y
    X[:, 1] = (0.5 + torch.rand(n_samples, generator=generator)) * (y == 0)
    return X, y


def _brute_force_accuracy(x: np.ndarray, y: np.ndarray) -> float:
    best = max(float(y.mean()), 1 - float(y.mean()))
    for threshold in np.unique(x):
        pred = (x > threshold).astype(int)
        acc = float((pred == y).mean())
        best = max(best, acc, 1 - acc)
    return float(best)


def test_auc_scores_match_sklearn_on_sparse_activations() -> None:
    X, y = _sparse_activations()
    scores = auc_scores(X, y)
    for i in range(X.shape[1]):
        auc = roc_auc_score(y.numpy(), X[:, i].numpy())
        assert scores[i].item() == pytest.approx(max(auc, 1 - auc), abs=1e-6)


def test_auc_scores_match_sklearn_on_binarized_activations() -> None:
    X, y = _sparse_activations()
    X_binary = X != 0
    scores = auc_scores(X_binary, y)
    for i in range(X.shape[1]):
        auc = roc_auc_score(y.numpy(), X_binary[:, i].numpy().astype(float))
        assert scores[i].item() == pytest.approx(max(auc, 1 - auc), abs=1e-6)


def test_auc_scores_are_the_same_across_chunk_sizes() -> None:
    X, y = _sparse_activations()
    torch.testing.assert_close(auc_scores(X, y, chunk_size=7), auc_scores(X, y))
    torch.testing.assert_close(
        accuracy_scores(X, y, chunk_size=7), accuracy_scores(X, y)
    )


def test_auc_scores_ignore_monotonic_rescaling_of_a_latent() -> None:
    X, y = _sparse_activations()
    rescaled = X.clone()
    rescaled[:, 0] = rescaled[:, 0] ** 3 * 100
    rescaled[:, 2] = torch.log1p(rescaled[:, 2])
    torch.testing.assert_close(auc_scores(rescaled, y), auc_scores(X, y))
    torch.testing.assert_close(accuracy_scores(rescaled, y), accuracy_scores(X, y))


def test_auc_scores_constant_and_perfect_latents() -> None:
    y = torch.tensor([0, 0, 1, 1, 1])
    X = torch.tensor(
        [
            [0.0, 0.0, 3.0],
            [0.0, 0.5, 2.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 9.0, 0.0],
        ]
    )
    scores = auc_scores(X, y)
    assert scores.tolist() == pytest.approx([0.5, 1.0, 1.0])


def test_auc_scores_with_a_single_class_are_uninformative() -> None:
    X, _ = _sparse_activations()
    y = torch.ones(X.shape[0], dtype=torch.long)
    assert auc_scores(X, y).tolist() == pytest.approx([0.5] * X.shape[1])


def test_accuracy_scores_match_brute_force() -> None:
    X, y = _sparse_activations()
    scores = accuracy_scores(X, y)
    for i in range(X.shape[1]):
        expected = _brute_force_accuracy(X[:, i].numpy(), y.numpy())
        assert scores[i].item() == pytest.approx(expected, abs=1e-6)


def test_accuracy_scores_match_brute_force_on_binarized_activations() -> None:
    X, y = _sparse_activations()
    X_binary = X != 0
    scores = accuracy_scores(X_binary, y)
    for i in range(X.shape[1]):
        expected = _brute_force_accuracy(
            X_binary[:, i].numpy().astype(float), y.numpy()
        )
        assert scores[i].item() == pytest.approx(expected, abs=1e-6)


def test_accuracy_scores_constant_latent_gets_majority_class_accuracy() -> None:
    y = torch.tensor([0, 0, 0, 1])
    X = torch.zeros(4, 2)
    assert accuracy_scores(X, y).tolist() == pytest.approx([0.75, 0.75])


def _brute_force_f1(x: np.ndarray, y: np.ndarray) -> float:
    """The best weighted F1 of a threshold on x, predicting either class above it."""
    best = 0.0
    for threshold in np.concatenate([[-np.inf], np.unique(x)]):
        pred = (x > threshold).astype(int)
        for prediction in (pred, 1 - pred):
            best = max(
                best,
                float(f1_score(y, prediction, average="weighted", zero_division=0)),  # type: ignore[arg-type]
            )
    return best


@pytest.mark.parametrize("binarized", [False, True])
def test_f1_scores_match_brute_force_with_sklearn(binarized: bool) -> None:
    for seed, share in ((0, 0.4), (1, 0.1), (2, 0.8)):
        generator = torch.Generator().manual_seed(seed)
        X, _ = _sparse_activations(n_samples=120, n_latents=20, seed=seed)
        y = (torch.rand(120, generator=generator) < share).long()
        X[:, 0] = X[:, 0] + 1.5 * y
        X_select = (X != 0).float() if binarized else X
        scores = f1_scores(X_select != 0 if binarized else X, y)
        for i in range(X.shape[1]):
            expected = _brute_force_f1(X_select[:, i].numpy(), y.numpy())
            assert scores[i].item() == pytest.approx(expected, abs=1e-6)
        torch.testing.assert_close(f1_scores(X_select, y, chunk_size=7), scores)


def test_f1_scores_constant_perfect_and_unbalanced_latents() -> None:
    # 3 of 12 rows are positive
    y = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    constant = torch.zeros(12)
    perfect = y.float() * 2.0
    reversed_ = 5.0 - perfect
    X = torch.stack([constant, perfect, reversed_], dim=1)
    scores = f1_scores(X, y)
    # a constant latent can only predict one class for every row: the larger one
    majority_only = float(
        f1_score(y.numpy(), np.zeros(12), average="weighted", zero_division=0)  # type: ignore[arg-type]
    )
    assert scores.tolist() == pytest.approx([majority_only, 1.0, 1.0])
    # unlike accuracy (0.75 here), which does not see that a class is never predicted
    assert majority_only == pytest.approx(0.75 * (2 * 9 / (2 * 9 + 3)))
    assert accuracy_scores(X, y)[0].item() == pytest.approx(0.75)


def _original_default_order(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The selection rule as it was written before selection methods existed."""
    X = X.float()
    col_means = X.abs().sum(dim=0) / ((X != 0).sum(dim=0) + 1e-6)
    X_normalized = X / (col_means + 1e-6)
    diff = X_normalized[y == 1].mean(dim=0) - X_normalized[y == 0].mean(dim=0)
    return torch.argsort(torch.abs(diff), descending=True, stable=True)


def _train_accuracy(X: torch.Tensor, y: torch.Tensor, indices: torch.Tensor) -> float:
    features = X[:, indices].numpy().astype(np.float64)
    probe = LogisticRegression(C=1.0, max_iter=1000).fit(features, y.numpy())
    return float(probe.score(features, y.numpy()))


def _redundant_task(
    n_samples: int = 400, n_noise: int = 20, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The label is the sign of a + b. Latents 0 and 1 are two copies of a (the stronger
    signal, so they are the two latents most correlated with the label), latent 2 is
    b, and the rest are noise.
    """
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n_samples, generator=generator)
    b = 0.6 * torch.randn(n_samples, generator=generator)
    y = (a + b > 0).long()
    noise = torch.randn(n_samples, n_noise, generator=generator)
    a_copy = a + 0.01 * torch.randn(n_samples, generator=generator)
    return torch.cat([torch.stack([a, a_copy, b], dim=1), noise], dim=1), y


def test_mean_diff_scores_match_the_original_rule() -> None:
    X, y = _sparse_activations()
    X_normalized = mean_act_normalization(X)
    expected = (
        X_normalized[y == 1].mean(dim=0) - X_normalized[y == 0].mean(dim=0)
    ).abs()
    torch.testing.assert_close(mean_diff_scores(X, y, mean_act_normalization), expected)
    torch.testing.assert_close(norm_mean_diff_scores(X, y), expected)


def test_raw_mean_diff_scores_use_unnormalized_activations() -> None:
    X, y = _sparse_activations()
    expected = (X[y == 1].mean(dim=0) - X[y == 0].mean(dim=0)).abs()
    torch.testing.assert_close(raw_mean_diff_scores(X, y), expected)


def test_firing_rate_scores_are_the_difference_in_firing_rates() -> None:
    X, y = _sparse_activations()
    active = (X != 0).float()
    expected = (active[y == 1].mean(dim=0) - active[y == 0].mean(dim=0)).abs()
    torch.testing.assert_close(firing_rate_scores(X, y), expected)
    # activation strength is ignored
    torch.testing.assert_close(firing_rate_scores(X * 100, y), expected)


def test_correlation_scores_match_numpy() -> None:
    X, y = _sparse_activations()
    X_np, y_np = X.numpy().astype(np.float64), y.numpy().astype(np.float64)
    expected = np.array(
        [abs(np.corrcoef(X_np[:, i], y_np)[0, 1]) for i in range(X_np.shape[1])]
    )
    np.testing.assert_allclose(correlation_scores(X, y).numpy(), expected, atol=1e-5)


def test_correlation_scores_rank_like_cohens_d() -> None:
    X, y = _sparse_activations()
    X_np, y_np = X.numpy().astype(np.float64), y.numpy()
    pos, neg = X_np[y_np == 1], X_np[y_np == 0]
    # pooled within-class variance, weighted by class size
    pooled_var = (len(pos) * pos.var(axis=0) + len(neg) * neg.var(axis=0)) / len(X_np)
    cohens_d = np.abs(pos.mean(axis=0) - neg.mean(axis=0)) / np.sqrt(pooled_var)
    assert (
        get_sorted_indices(X, y, "correlation").tolist()
        == np.argsort(-cohens_d, kind="stable").tolist()
    )


def test_correlation_scores_are_zero_for_constant_latents() -> None:
    y = torch.tensor([0, 0, 1, 1])
    X = torch.tensor([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    assert correlation_scores(X, y).tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    "score_fn",
    [
        norm_mean_diff_scores,
        raw_mean_diff_scores,
        correlation_scores,
        firing_rate_scores,
        auc_scores,
        accuracy_scores,
        f1_scores,
    ],
)
def test_scores_treat_both_directions_alike(score_fn) -> None:
    X, y = _sparse_activations()
    scores = score_fn(X, y)
    torch.testing.assert_close(scores, score_fn(X, 1 - y))
    assert scores.shape == (X.shape[1],)
    assert (scores >= 0).all()


def test_magnitude_outliers_mislead_the_mean_difference_rules_only() -> None:
    n = 100
    y = torch.cat([torch.zeros(n), torch.ones(n)]).long()
    # latent 0 fires on every example of class 1 and never on class 0
    clean = y.float() * 1.0
    # latent 1 fires weakly on everything, and very strongly on a few class 1 examples
    spiky = torch.full((2 * n,), 0.1)
    spiky[n : n + 5] = 500.0
    X = torch.stack([clean, spiky], dim=1)

    assert select_latents(X, y, [1], "norm_mean_diff")[1].tolist() == [1]
    assert select_latents(X, y, [1], "raw_mean_diff")[1].tolist() == [1]
    for selection_method in ("correlation", "beam"):
        assert select_latents(X, y, [1], selection_method)[1].tolist() == [0]
    for target_metric in TARGET_METRICS:
        selected = select_latents(X, y, [1], "beam", target_metric=target_metric)
        assert selected[1].tolist() == [0]
    for score_fn in (firing_rate_scores, auc_scores, accuracy_scores):
        assert select_latents(X, y, [1], rank_by(score_fn))[1].tolist() == [0]


# ----------------------------------------------------------------------------
# select_latents and the named methods
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("binarized", [False, True])
def test_default_selection_reproduces_the_original_rule_exactly(
    seed: int, binarized: bool
) -> None:
    X, y = _sparse_activations(n_samples=300, n_latents=200, seed=seed)
    X_select = X != 0 if binarized else X
    expected = _original_default_order(X_select, y)
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

    selected = select_latents(X_select, y, ks)
    assert list(selected) == ks
    for k in ks:
        assert torch.equal(selected[k], expected[:k])
    named = select_latents(X_select, y, ks, "norm_mean_diff")
    assert all(torch.equal(named[k], selected[k]) for k in ks)
    assert torch.equal(get_sorted_indices(X_select, y), expected)
    assert DEFAULT_SELECTION_METHOD == "norm_mean_diff"


def test_selection_methods_are_the_five_documented_ones() -> None:
    assert SELECTION_METHODS == (
        "norm_mean_diff",
        "raw_mean_diff",
        "correlation",
        "beam",
    )


@pytest.mark.parametrize("selection_method", SELECTION_METHODS)
@pytest.mark.parametrize("binarized", [False, True])
def test_named_methods_return_k_distinct_latents_for_every_k(
    selection_method, binarized: bool
) -> None:
    X, y = _sparse_activations(n_samples=120, n_latents=30)
    X_select = X != 0 if binarized else X
    # 40 is more than the number of latents: every latent is selected
    ks = [3, 1, 2, 5, 12, 30, 40]
    selected = select_latents(X_select, y, ks, selection_method)
    assert list(selected) == ks
    for k in ks:
        indices = selected[k]
        assert indices.dtype == torch.long
        assert indices.device == X.device
        assert indices.shape == (min(k, 30),)
        assert indices.unique().numel() == min(k, 30)
        assert 0 <= int(indices.min()) and int(indices.max()) < 30
    assert sorted(selected[40].tolist()) == list(range(30))
    # the two informative latents are found by every method
    assert set(selected[2].tolist()) == {0, 1}


@pytest.mark.parametrize("selection_method", SELECTION_METHODS)
def test_named_methods_use_what_they_are_given(selection_method) -> None:
    """Binarized probing selects on the binarized activations."""
    X, y = _sparse_activations(n_samples=150, n_latents=25)
    on_binary = select_latents(X != 0, y, [1, 2, 6], selection_method)
    on_binary_as_float = select_latents(
        (X != 0).float(), y, [1, 2, 6], selection_method
    )
    for k in (1, 2, 6):
        assert torch.equal(on_binary[k], on_binary_as_float[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("selection_method", SELECTION_METHODS)
def test_named_methods_return_indices_on_the_device_of_the_activations(
    selection_method,
) -> None:
    X, y = _sparse_activations(n_samples=200, n_latents=300)
    ks = [1, 2, 4, 16, 70]
    on_cpu = select_latents(X, y, ks, selection_method)
    on_gpu = select_latents(X.cuda(), y.cuda(), ks, selection_method)
    searched_on_gpu = select_latents(X, y, ks, selection_method, device="cuda")
    for k in ks:
        assert on_gpu[k].device.type == "cuda"
        assert searched_on_gpu[k].device.type == "cpu"
        for indices in (on_gpu[k], searched_on_gpu[k]):
            assert indices.shape == (k,)
            assert indices.unique().numel() == k
        if selection_method in RANKING_METHODS:
            # (float differences between devices may reorder near-ties far down)
            assert on_gpu[k][:2].tolist() == on_cpu[k][:2].tolist()
    assert set(on_gpu[2].tolist()) == set(on_cpu[2].tolist()) == {0, 1}


def test_select_latents_rejects_unknown_methods_and_bad_ks() -> None:
    X, y = _sparse_activations()
    for removed in ("not-a-method", "mean_diff", "auc", "accuracy", "forward"):
        with pytest.raises(ValueError, match="Invalid selection_method") as error:
            select_latents(X, y, [1], removed)  # type: ignore[arg-type]
        assert "target_metric" not in str(error.value)
    # the two beam methods of an earlier draft: now one method and a target metric
    for removed, metric in (("acc_beam", "accuracy"), ("auc_beam", "auc")):
        with pytest.raises(ValueError, match="Invalid selection_method") as error:
            select_latents(X, y, [1], removed)  # type: ignore[arg-type]
        assert f'selection_method="beam" with target_metric="{metric}"' in str(
            error.value
        )
    with pytest.raises(ValueError, match="Invalid target_metric"):
        select_latents(X, y, [1], "beam", target_metric="precision")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 1"):
        select_latents(X, y, [0, 2])


def test_get_sorted_indices_is_only_for_rankings() -> None:
    X, y = _sparse_activations()
    for selection_method in RANKING_METHODS:
        order = get_sorted_indices(X, y, selection_method)
        assert sorted(order.tolist()) == list(range(X.shape[1]))
        assert torch.equal(order[:7], select_latents(X, y, [7], selection_method)[7])
    with pytest.raises(ValueError, match="select_latents"):
        get_sorted_indices(X, y, "beam")


def test_rank_by_takes_the_top_scores_and_is_nested() -> None:
    X, y = _sparse_activations()

    def prefer_last_latents(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # noqa: ARG001
        return torch.arange(X.shape[1], dtype=torch.float32)

    select = rank_by(prefer_last_latents)
    assert selection_method_name(select) == "prefer_last_latents"
    assert selection_method_name(rank_by(prefer_last_latents, "mine")) == "mine"
    selected = select(X, y, [1, 3, 10])
    assert selected[3].tolist() == [X.shape[1] - 1, X.shape[1] - 2, X.shape[1] - 3]
    assert selected[10][:3].tolist() == selected[3].tolist()
    assert selected[3][:1].tolist() == selected[1].tolist()
    for score_fn in (correlation_scores, auc_scores, accuracy_scores):
        by_score = select_latents(X, y, [2, 5, 9], rank_by(score_fn))
        assert by_score[9][:5].tolist() == by_score[5].tolist()
        assert by_score[5][:2].tolist() == by_score[2].tolist()


def test_rank_by_breaks_ties_by_latent_index_and_checks_the_scores() -> None:
    X, y = _sparse_activations()

    def all_equal(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # noqa: ARG001
        return torch.zeros(X.shape[1])

    def one_score(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # noqa: ARG001
        return torch.zeros(1)

    assert rank_by(all_equal)(X, y, [4])[4].tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="one score per latent"):
        rank_by(one_score)(X, y, [4])


def test_mean_diff_selection_fn_applies_a_custom_normalization() -> None:
    X, y = _sparse_activations()

    def only_latent_seven(X: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(X.shape[1])
        mask[7] = 1.0
        return X * mask

    custom = mean_diff_selection_fn(only_latent_seven)
    assert selection_method_name(custom) == "custom_mean_diff"
    assert select_latents(X, y, [1], custom)[1].tolist() == [7]
    same_as_default = mean_diff_selection_fn(mean_act_normalization)
    assert torch.equal(
        select_latents(X, y, [10], same_as_default)[10],
        select_latents(X, y, [10])[10],
    )


# ----------------------------------------------------------------------------
# custom selection functions
# ----------------------------------------------------------------------------


def test_a_custom_selection_fn_is_called_once_with_all_ks() -> None:
    X, y = _sparse_activations(n_latents=30)
    calls = []

    def first_latents(
        X_train: torch.Tensor, y_train: torch.Tensor, ks: list[int]
    ) -> dict[int, torch.Tensor]:
        calls.append((X_train, y_train, list(ks)))
        return {k: torch.arange(k) for k in ks}

    selected = select_latents(X, y, [8, 2, 2, 100, 30], first_latents)
    assert len(calls) == 1
    assert calls[0][0] is X and calls[0][1] is y
    # distinct, ascending, and never more than the number of latents
    assert calls[0][2] == [2, 8, 30]
    assert list(selected) == [8, 2, 100, 30]
    assert selected[8].tolist() == list(range(8))
    assert selected[100].tolist() == list(range(30))
    assert selection_method_name(first_latents) == "first_latents"


def test_a_custom_selection_fn_may_return_lists_or_arrays() -> None:
    X, y = _sparse_activations()

    def as_lists(X_train, y_train, ks):  # noqa: ARG001
        return {k: list(range(k)) if k % 2 else np.arange(k) for k in ks}

    selected = select_latents(X, y, [3, 4], as_lists)  # type: ignore[arg-type]
    assert selected[3].tolist() == [0, 1, 2]
    assert selected[4].tolist() == [0, 1, 2, 3]
    assert selected[4].dtype == torch.long


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        (lambda ks: torch.arange(max(ks)), "must return a dict"),
        (
            lambda ks: {k: torch.arange(k) for k in ks[:-1]},
            "returned no latents for k=5",
        ),
        (lambda ks: {k: torch.arange(k + 1) for k in ks}, "returned 3 latents for k=2"),
        (
            lambda ks: {k: torch.zeros(k, dtype=torch.long) for k in ks},
            "same latent twice",
        ),
        (lambda ks: {k: torch.arange(k) + 28 for k in ks}, "outside 0..29"),
        (lambda ks: {k: torch.arange(k) - 1 for k in ks}, "outside 0..29"),
        (lambda ks: {k: torch.rand(k) for k in ks}, "1-D tensor of latent indices"),
        (lambda ks: {k: torch.ones(k, dtype=torch.bool) for k in ks}, "1-D tensor"),
        (lambda ks: {k: torch.arange(k).reshape(1, k) for k in ks}, "1-D tensor"),
    ],
)
def test_what_a_custom_selection_fn_returns_is_checked(returned, message: str) -> None:
    X, y = _sparse_activations(n_latents=30)

    def broken(X_train, y_train, ks):  # noqa: ARG001
        return returned(ks)

    with pytest.raises(ValueError, match=message) as error:
        select_latents(X, y, [2, 5], broken)
    assert "'broken'" in str(error.value)


def test_selection_method_name() -> None:
    def my_selection(X_train, y_train, ks):  # noqa: ARG001
        return {k: torch.arange(k) for k in ks}

    for selection_method in SELECTION_METHODS:
        assert selection_method_name(selection_method) == selection_method
    assert selection_method_name(my_selection) == "my_selection"
    assert selection_method_name(beam_search) == "beam_search"

    # a `name` attribute wins over `__name__`, and names what has no `__name__`
    wider = partial(beam_search, beam_width=32)
    with pytest.raises(ValueError, match="needs a name"):
        selection_method_name(wider)
    wider.name = "beam-w32"  # type: ignore[attr-defined]
    assert selection_method_name(wider) == "beam-w32"
    my_selection.name = "renamed"  # type: ignore[attr-defined]
    assert selection_method_name(my_selection) == "renamed"

    with pytest.raises(ValueError, match="needs a name"):
        selection_method_name(lambda X, y, ks: {k: torch.arange(k) for k in ks})  # noqa: ARG005
    my_selection.name = "has/slash"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="needs a name"):
        selection_method_name(my_selection)
    my_selection.name = "correlation"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="built-in"):
        selection_method_name(my_selection)
    with pytest.raises(ValueError, match="Invalid selection_method"):
        selection_method_name("forward")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid selection_method"):
        selection_method_name(3)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# beam search
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("binarized", [False, True])
def test_beam_search_at_k_1_is_the_exact_single_latent_rule(binarized: bool) -> None:
    for seed in range(5):
        X, y = _sparse_activations(n_samples=150, n_latents=40, seed=seed)
        # no single latent stands out
        X[:, 0] = X[:, 2]
        X[:, 1] = X[:, 3]
        X_select = X != 0 if binarized else X
        exact = {
            "auc": int(auc_scores(X_select, y).argmax()),
            "accuracy": int(accuracy_scores(X_select, y).argmax()),
            "f1": int(f1_scores(X_select, y).argmax()),
        }
        for target_metric in TARGET_METRICS:
            selected = select_latents(
                X_select, y, [1], "beam", target_metric=target_metric
            )
            assert selected[1].tolist() == [exact[target_metric]]
            # also when larger sets are searched in the same call
            together = beam_search(X_select, y, [1, 2, 3], criterion=target_metric)
            assert together[1].tolist() == [exact[target_metric]]


@pytest.mark.parametrize("target_metric", TARGET_METRICS)
def test_beam_search_beats_correlation_ranking_on_redundant_latents(
    target_metric,
) -> None:
    X, y = _redundant_task()
    by_correlation = select_latents(X, y, [2, 3], "correlation")
    by_beam = select_latents(X, y, [2, 3], "beam", target_metric=target_metric)

    # the two latents most correlated with the label carry the same information
    assert set(by_correlation[2].tolist()) == {0, 1}
    # the beam pairs one of them with the complementary latent
    assert set(by_beam[2].tolist()) in ({0, 2}, {1, 2})
    assert 2 in by_beam[3].tolist()
    assert (
        _train_accuracy(X, y, by_beam[2])
        > _train_accuracy(X, y, by_correlation[2]) + 0.1
    )
    assert _train_accuracy(X, y, by_beam[2]) > 0.97


def test_beam_search_pairs_are_the_best_of_all_pairs_under_the_probe() -> None:
    X, y = _sparse_activations(n_samples=150, n_latents=24, seed=3)
    X[:, 0] = X[:, 0] - 1.5 * y  # weaken the dominant latent
    pos = y == 1
    for criterion in TARGET_METRICS:
        scorer = _ProbeBeam(X.double(), pos, criterion, 1.0, 1e8)  # type: ignore[arg-type]
        all_pairs = torch.combinations(torch.arange(X.shape[1]), 2)
        key, _ = scorer.score(all_pairs)
        best = all_pairs[int(key.argmax())]
        found = beam_search(X, y, [2], criterion=criterion)[2]  # type: ignore[arg-type]
        assert sorted(found.tolist()) == sorted(best.tolist())


def test_beam_search_probe_matches_sklearn() -> None:
    X, y = _sparse_activations(n_samples=120, n_latents=6)
    A = torch.cat([X.double(), torch.ones(X.shape[0], 1, dtype=torch.float64)], dim=1)
    theta, logits = _fit_logistic(A[None], (y == 1).double(), C=1.0)
    reference = LogisticRegression(C=1.0, tol=1e-10, max_iter=10_000).fit(
        X.numpy().astype(np.float64), y.numpy()
    )
    np.testing.assert_allclose(theta[0, :-1].numpy(), reference.coef_[0], atol=1e-4)
    np.testing.assert_allclose(theta[0, -1].item(), reference.intercept_[0], atol=1e-4)
    np.testing.assert_allclose(
        logits[0].numpy(),
        reference.decision_function(X.numpy().astype(np.float64)),
        atol=1e-3,
    )


@pytest.mark.parametrize("target_metric", TARGET_METRICS)
def test_beam_search_is_deterministic_and_ignores_the_random_seed(
    target_metric,
) -> None:
    X, y = _sparse_activations(n_samples=150, n_latents=60, seed=5)
    ks = [1, 2, 3, 6, 10]
    torch.manual_seed(0)
    first = select_latents(X, y, ks, "beam", target_metric=target_metric)
    torch.manual_seed(123)
    second = select_latents(X, y, ks, "beam", target_metric=target_metric)
    for k in ks:
        assert torch.equal(first[k], second[k])
    # the set for one k does not depend on which other values of k are asked for
    alone = select_latents(X, y, [6], "beam", target_metric=target_metric)
    assert torch.equal(alone[6], first[6])


def test_beam_search_extends_in_correlation_order_beyond_the_largest_beam() -> None:
    X, y = _sparse_activations(n_samples=200, n_latents=40, seed=2)
    by_correlation = torch.argsort(
        correlation_scores(X, y), descending=True, stable=True
    )
    selected = beam_search(X, y, [4, 6, 11, 40], max_beam_size=4)
    base = selected[4]
    rest = [i for i in by_correlation.tolist() if i not in set(base.tolist())]
    for k in (6, 11, 40):
        assert selected[k][:4].tolist() == base.tolist()
        assert selected[k][4:].tolist() == rest[: k - 4]
    # without a limit from the number of rows, sets of up to 64 latents are searched
    # and returned in index order
    searched = beam_search(X, y, [11], rows_per_searched_latent=None)[11]
    assert torch.equal(searched.sort().values, searched)


def test_beam_search_handles_small_pools_few_rows_and_constant_latents() -> None:
    X, y = _sparse_activations(n_samples=12, n_latents=40, seed=1)
    X[:, 5] = 0.0  # never active
    X[:, 6] = 3.0  # always the same
    assert 0 < int(y.sum()) < 12
    ks = [1, 2, 3, 8, 11, 12, 20, 40]
    # with and without the limit on searched latents that so few rows give (1 here)
    for criterion, rows in product(TARGET_METRICS, (None, 10)):
        # the default pool (4,096) is larger than the number of latents; more latents
        # are asked for than there are rows
        selected = beam_search(
            X,
            y,
            ks,
            criterion=criterion,  # type: ignore[arg-type]
            rows_per_searched_latent=rows,
        )
        for k in ks:
            assert selected[k].shape == (k,)
            assert selected[k].unique().numel() == k
        assert not {5, 6} & set(selected[8].tolist())
        # tiny pools: the search stops when the pool is used up
        tiny = beam_search(
            X,
            y,
            [2, 5, 9],
            criterion=criterion,  # type: ignore[arg-type]
            pool_size=6,
            late_pool_size=2,
            rows_per_searched_latent=rows,
        )
        assert [tiny[k].unique().numel() for k in (2, 5, 9)] == [2, 5, 9]
    one_latent = beam_search(X[:, :1], y, [1])
    assert one_latent[1].tolist() == [0]
    with pytest.raises(ValueError, match="between 1 and the number of latents"):
        beam_search(X, y, [41])
    with pytest.raises(ValueError, match="criterion"):
        beam_search(X, y, [2], criterion="precision")  # type: ignore[arg-type]


def test_beam_search_with_a_single_class_falls_back_to_correlation_order() -> None:
    X, _ = _sparse_activations(n_latents=10)
    y = torch.ones(X.shape[0], dtype=torch.long)
    selected = beam_search(X, y, [1, 3])
    assert selected[3].tolist() == [0, 1, 2]
    assert selected[1].tolist() == [0]


def test_beam_search_late_pool_restricts_later_proposals() -> None:
    X, y = _sparse_activations(n_samples=200, n_latents=50, seed=4)
    by_correlation = torch.argsort(
        correlation_scores(X, y), descending=True, stable=True
    )
    late_pool = set(by_correlation[:6].tolist())
    selected = beam_search(
        X, y, [2, 5], pool_size=50, late_pool_size=6, late_pool_after=2
    )
    # latents added after the second come from the 6 most correlated
    assert len(set(selected[5].tolist()) - late_pool) <= 2


# ----------------------------------------------------------------------------
# validation and result files
# ----------------------------------------------------------------------------


def test_leak_free_validation_defaults_to_on_except_for_the_default_method() -> None:
    def custom(X_train, y_train, ks):  # noqa: ARG001
        return {k: torch.arange(k) for k in ks}

    for selection_method in (*SELECTION_METHODS, custom):
        assert uses_leak_free_validation(selection_method, True) is True
        assert uses_leak_free_validation(selection_method, False) is False
        expected = selection_method != "norm_mean_diff"
        assert uses_leak_free_validation(selection_method, None) is expected
        assert uses_leak_free_validation(selection_method) is expected


def test_get_save_metrics_path_keeps_default_names_and_separates_other_methods(
    tmp_path,
) -> None:
    common = dict(
        dataset="ds",
        hook_name="hook",
        reg_type="l1",
        model_name="gpt2",
        sae_results_path=tmp_path,
    )

    def name(**kwargs) -> str:
        return get_save_metrics_path(**common, **kwargs).name  # type: ignore[arg-type]

    assert name() == "ds_hook_l1.json"
    assert name(selection_method="norm_mean_diff") == "ds_hook_l1.json"
    assert name(binarize=True) == "ds_hook_l1_binarized.json"
    for selection_method in SELECTION_METHODS[1:]:
        assert name(selection_method=selection_method) == (
            f"ds_hook_l1_sel-{selection_method}.json"
        )
    assert name(selection_method="beam", binarize=True) == (
        "ds_hook_l1_binarized_sel-beam.json"
    )
    custom = mean_diff_selection_fn(mean_act_normalization)
    assert name(selection_method=custom) == "ds_hook_l1_sel-custom_mean_diff.json"

    # a validation that is not the method's default gets its own file
    assert name(leak_free_validation=False) == "ds_hook_l1.json"
    assert name(leak_free_validation=True) == "ds_hook_l1_leakfree.json"
    assert name(selection_method="beam", leak_free_validation=True) == (
        "ds_hook_l1_sel-beam.json"
    )
    assert name(selection_method="beam", leak_free_validation=False) == (
        "ds_hook_l1_sel-beam_origval.json"
    )
    assert name(selection_method=custom, leak_free_validation=False) == (
        "ds_hook_l1_sel-custom_mean_diff_origval.json"
    )

    with pytest.raises(ValueError, match="needs a name"):
        name(selection_method=lambda X, y, ks: {k: torch.arange(k) for k in ks})  # noqa: ARG005
    with pytest.raises(ValueError, match="Invalid selection_method"):
        name(selection_method="forward")


# ----------------------------------------------------------------------------
# beam search: fewer searched latents with few rows in the smaller class
# ----------------------------------------------------------------------------


def _task_with_class_sizes(
    n_pos: int, n_neg: int, n_latents: int = 30, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse activations (positives first) where ten latents each carry a little of the label."""
    generator = torch.Generator().manual_seed(seed)
    n = n_pos + n_neg
    y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)]).long()
    X = torch.rand(n, n_latents, generator=generator)
    X = X * (torch.rand(n, n_latents, generator=generator) < 0.4)
    boost = torch.linspace(0.6, 0.1, 10) * torch.rand(n, 10, generator=generator)
    X[:, :10] = X[:, :10] + boost * y[:, None]
    return X, y


def _correlation_order(X: torch.Tensor, y: torch.Tensor) -> list[int]:
    scores = correlation_scores(X, y)
    return torch.argsort(scores, descending=True, stable=True).tolist()


def test_max_searched_latents() -> None:
    # at most one searched latent for every 10 rows of the smaller class, at least 1
    expected = {0: 1, 5: 1, 10: 1, 19: 1, 20: 2, 99: 9, 512: 51, 639: 63, 640: 64}
    for n_minority, limit in expected.items():
        assert _max_searched_latents(n_minority, 10, 64) == limit
    # and never more than the largest beam
    assert _max_searched_latents(5000, 10, 64) == 64
    assert _max_searched_latents(5000, 10, 8) == 8
    assert _max_searched_latents(99, 5, 64) == 19
    assert _max_searched_latents(99, 1, 64) == 64
    assert _max_searched_latents(3, None, 64) == 64
    with pytest.raises(ValueError, match="rows_per_searched_latent"):
        _max_searched_latents(100, 0, 64)


@pytest.mark.parametrize("criterion", TARGET_METRICS)
@pytest.mark.parametrize(
    ("n_pos", "n_neg", "limit"),
    [(30, 200, 3), (120, 45, 4), (200, 12, 1), (4, 6, 1)],
)
def test_beam_search_searches_fewer_latents_when_the_smaller_class_is_small(
    criterion, n_pos: int, n_neg: int, limit: int
) -> None:
    X, y = _task_with_class_sizes(n_pos, n_neg)
    ks = [1, 2, 3, 4, 5, 9, 30]
    limited = beam_search(X, y, ks, criterion=criterion)
    unlimited = beam_search(
        X, y, ks, criterion=criterion, rows_per_searched_latent=None
    )

    base = limited[limit]
    rest = [i for i in _correlation_order(X, y) if i not in set(base.tolist())]
    for k in ks:
        if k <= limit:
            # up to the limit, the searched sets
            assert torch.equal(limited[k], unlimited[k])
        else:
            # beyond it, the searched set at the limit and then the most correlated
            assert limited[k][:limit].tolist() == base.tolist()
            assert limited[k][limit:].tolist() == rest[: k - limit]
    # k = 1 is the exact single-latent rule whatever the limit
    single = {"auc": auc_scores, "accuracy": accuracy_scores, "f1": f1_scores}[
        criterion
    ](X, y)
    assert limited[1].tolist() == [int(single.argmax())]
    # the named methods use the default limit
    named = select_latents(X, y, ks, "beam", target_metric=criterion)
    assert all(torch.equal(named[k], limited[k]) for k in ks)


def test_beam_search_limit_combines_with_the_largest_beam_and_can_be_changed() -> None:
    X, y = _task_with_class_sizes(60, 60)
    order = _correlation_order(X, y)
    unlimited = beam_search(X, y, [2, 3, 6, 12], rows_per_searched_latent=None)
    # 60 rows in the smaller class: 6 searched latents by default
    default = beam_search(X, y, [6, 12])
    assert torch.equal(default[6], unlimited[6])
    assert default[12][:6].tolist() == unlimited[6].tolist()
    # 20 rows per searched latent: 3; the smaller of that and a largest beam of 2: 2
    for kwargs, limit in (
        (dict(rows_per_searched_latent=20), 3),
        (dict(rows_per_searched_latent=20, max_beam_size=2), 2),
        (dict(rows_per_searched_latent=5, max_beam_size=3), 3),
    ):
        selected = beam_search(X, y, [12], **kwargs)[12]  # type: ignore[arg-type]
        base = unlimited[limit].tolist()
        rest = [i for i in order if i not in set(base)]
        assert selected.tolist() == base + rest[: 12 - limit]
    # 5 rows per searched latent: 12, so all 12 are searched
    assert torch.equal(
        beam_search(X, y, [12], rows_per_searched_latent=5)[12], unlimited[12]
    )
    with pytest.raises(ValueError, match="rows_per_searched_latent"):
        beam_search(X, y, [2], rows_per_searched_latent=0)


def test_default_limit_changes_nothing_up_to_51_latents_at_1024_balanced_rows() -> None:
    X, y = _task_with_class_sizes(512, 512, n_latents=80)
    ks = [1, 2, 3, 8, 20, 51, 52, 64, 70]
    # (a narrow beam keeps this fast; the limit does not depend on the width)
    default = beam_search(X, y, ks, beam_width=4, n_extensions=8)
    unlimited = beam_search(
        X, y, ks, beam_width=4, n_extensions=8, rows_per_searched_latent=None
    )
    for k in (1, 2, 3, 8, 20, 51):
        assert torch.equal(default[k], unlimited[k])
    base = default[51].tolist()
    rest = [i for i in _correlation_order(X, y) if i not in set(base)]
    for k in (52, 64, 70):
        assert default[k].tolist() == base + rest[: k - 51]
    # without the limit, 64 latents are searched (and returned in index order)
    assert torch.equal(unlimited[64].sort().values, unlimited[64])
    assert unlimited[70][:64].tolist() == unlimited[64].tolist()


def test_get_save_metrics_path_separates_target_metrics(tmp_path) -> None:
    common = dict(
        dataset="ds",
        hook_name="hook",
        reg_type="l1",
        model_name="gpt2",
        sae_results_path=tmp_path,
    )

    def name(**kwargs) -> str:
        return get_save_metrics_path(**common, **kwargs).name  # type: ignore[arg-type]

    def custom(X_train, y_train, ks):  # noqa: ARG001
        return {k: torch.arange(k) for k in ks}

    # the default target metric keeps the existing names
    assert name(target_metric="auc") == "ds_hook_l1.json"
    assert name(selection_method="beam", target_metric="auc") == (
        "ds_hook_l1_sel-beam.json"
    )
    assert name(target_metric="accuracy") == "ds_hook_l1_metric-accuracy.json"
    assert name(selection_method="beam", target_metric="f1") == (
        "ds_hook_l1_sel-beam_metric-f1.json"
    )
    assert name(target_metric="accuracy", leak_free_validation=True) == (
        "ds_hook_l1_metric-accuracy_leakfree.json"
    )
    assert name(
        selection_method="beam",
        target_metric="f1",
        binarize=True,
        leak_free_validation=False,
    ) == ("ds_hook_l1_binarized_sel-beam_metric-f1_origval.json")

    # every combination of settings has a file of its own
    names = {
        name(
            selection_method=selection_method,
            target_metric=target_metric,
            leak_free_validation=leak_free_validation,
            binarize=binarize,
        )
        for selection_method in (*SELECTION_METHODS, custom)
        for target_metric in TARGET_METRICS
        for leak_free_validation in (True, False)
        for binarize in (False, True)
    }
    assert len(names) == 5 * 3 * 2 * 2

    with pytest.raises(ValueError, match="Invalid target_metric"):
        name(target_metric="precision")
    # a custom name that could be read as another setting is refused
    for reserved in ("mine_metric-f1", "mine_origval", "mine_leakfree"):
        custom.name = reserved  # type: ignore[attr-defined]
        with pytest.raises(ValueError, match="result file names"):
            name(selection_method=custom)

"""Choosing which SAE latents a k-sparse probe is trained on.

A selection method takes the training activations ``X_train`` (n_samples x n_latents),
the binary training labels ``y_train`` and the list of probe sizes ``ks``, and returns,
for each k, the indices of the k latents the k-sparse probe is trained on. It never
sees test data. `select_latents` runs a method (named or a callable) and checks what
it returns.

Named methods:

- ``norm_mean_diff`` (default): rank latents by the absolute difference between the
  class means of each latent's activation, after dividing the latent by its mean
  nonzero activation, and take the top k. This is the method from the original paper.
  It is sensitive to the magnitude of activations: a latent that fires on both classes
  but fires strongly on a few examples of one class can outrank a latent that fires on
  only one class.
- ``raw_mean_diff``: the same without the normalization, so latents with larger
  activations are preferred. This is the rule SAEBench uses.
- ``correlation``: rank by the absolute Pearson correlation between the latent's
  activation and the label. This is the mean difference divided by the latent's
  standard deviation, and gives the same ranking as Cohen's d. A latent whose class
  difference comes from a few very large activations has a large standard deviation,
  so it is ranked lower than by the mean-difference rules.
- ``beam``: search for the set of k latents on which a probe has the best training
  AUC, accuracy or F1, whichever is the run's ``target_metric`` (see `beam_search`).
  The three rankings score every latent on its own, so their k best latents are often
  redundant (several latents that fire on the same examples); the beam scores whole
  sets. With few training rows in the smaller class it searches for only a few
  latents and takes the rest in order of correlation.

A custom method is any callable ``select(X_train, y_train, ks) -> {k: indices}``.

A method may be called on a subset of the training rows: with leak-free validation
(`uses_leak_free_validation`), the latents used to validate the probe's
regularization strength are selected without the validation rows.

This module also has the per-latent scores the rankings are built from, and a few
more (`auc_scores`, `accuracy_scores`, `f1_scores`, `firing_rate_scores`): each takes ``(X, y)`` and
returns one non-negative score per latent, larger meaning the latent separates the two
classes better on its own. All of them are symmetric in the direction of the
association (a latent that is active on class 0 scores the same as an otherwise
identical latent that is active on class 1).
"""

import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Literal

import torch

from sae_probes.constants import (
    DEFAULT_TARGET_METRIC,
    TargetMetric,
    check_target_metric,
)

SelectionMethod = Literal[
    "norm_mean_diff",
    "raw_mean_diff",
    "correlation",
    "beam",
]
# (X, y) -> one score per latent
ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
# select(X_train, y_train, ks) -> {k: indices of the k chosen latents}
SelectionFn = Callable[
    [torch.Tensor, torch.Tensor, list[int]], Mapping[int, torch.Tensor]
]
BeamCriterion = TargetMetric

SELECTION_METHODS: tuple[SelectionMethod, ...] = (
    "norm_mean_diff",
    "raw_mean_diff",
    "correlation",
    "beam",
)
DEFAULT_SELECTION_METHOD: SelectionMethod = "norm_mean_diff"
# methods that score each latent on its own and take the top k
RANKING_METHODS: tuple[SelectionMethod, ...] = (
    "norm_mean_diff",
    "raw_mean_diff",
    "correlation",
)

# number of latents sorted at once by the rank-based scorers
_CHUNK_SIZE = 4096
_VALID_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")
# names that cannot be told apart from other settings in a result file name
_RESERVED_NAME_ENDINGS = ("_leakfree", "_origval")
# names of an earlier draft, and the target metric that now selects the same search
_FORMER_BEAM_NAMES = {"acc_beam": "accuracy", "auc_beam": "auc"}


# ----------------------------------------------------------------------------
# per-latent scores
# ----------------------------------------------------------------------------


def mean_act_normalization(X_sae: torch.Tensor) -> torch.Tensor:
    # take abs to handle negative values in the SAE activations for novel architectures.
    col_sums = X_sae.abs().sum(dim=0)
    col_nonzero_counts = (X_sae != 0).sum(dim=0)
    col_means = col_sums / (col_nonzero_counts + 1e-6)
    return X_sae / (col_means + 1e-6)


def mean_diff_scores(
    X: torch.Tensor,
    y: torch.Tensor,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """|mean of class 1 - mean of class 0| of the (optionally normalized) activations."""
    X = _as_float(X)
    X_normalized = normalize_fn(X) if normalize_fn else X
    diff = X_normalized[y == 1].mean(dim=0) - X_normalized[y == 0].mean(dim=0)
    return diff.abs()


def norm_mean_diff_scores(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """`mean_diff_scores` after dividing each latent by its mean nonzero activation."""
    return mean_diff_scores(X, y, mean_act_normalization)


def raw_mean_diff_scores(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """`mean_diff_scores` of the activations as they are."""
    return mean_diff_scores(X, y)


def correlation_scores(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """|Pearson correlation| between each latent's activation and the label."""
    X = _as_float(X)
    label = (y == 1).to(X.dtype).to(X.device)
    label_centered = label - label.mean()
    covariance = (X * label_centered.unsqueeze(1)).mean(dim=0)
    denominator = X.std(dim=0, unbiased=False) * label.std(unbiased=False)
    scores = covariance.abs() / (denominator + 1e-12)
    # constant latents (or a single class) carry no information
    return torch.where(denominator > 0, scores, torch.zeros_like(scores))


def firing_rate_scores(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """|fraction of class 1 on which the latent is active - the same for class 0|."""
    return mean_diff_scores((X != 0).to(torch.float32), y)


def auc_scores(
    X: torch.Tensor, y: torch.Tensor, chunk_size: int = _CHUNK_SIZE
) -> torch.Tensor:
    """
    max(AUC, 1 - AUC) of each latent's activation as a classifier score, with tied
    activations given their average rank (so inactive latents and binarized
    activations are handled exactly).
    """
    X = _as_float(X)
    pos = (y == 1).to(X.device)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return torch.full((X.shape[1],), 0.5, dtype=X.dtype, device=X.device)
    scores = torch.empty(X.shape[1], dtype=X.dtype, device=X.device)
    for start in range(0, X.shape[1], chunk_size):
        values, order = X[:, start : start + chunk_size].sort(dim=0)
        ranks = _average_ranks_of_sorted(values)
        pos_sorted = pos[order]
        rank_sum = (ranks * pos_sorted).sum(dim=0)
        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        scores[start : start + chunk_size] = torch.maximum(auc, 1 - auc).to(X.dtype)
    return scores


def accuracy_scores(
    X: torch.Tensor, y: torch.Tensor, chunk_size: int = _CHUNK_SIZE
) -> torch.Tensor:
    """
    The best training accuracy of a single threshold on each latent's activation,
    predicting either class above the threshold.
    """
    X = _as_float(X)
    pos = (y == 1).to(X.device)
    n = pos.numel()
    n_pos = int(pos.sum())
    scores = torch.empty(X.shape[1], dtype=X.dtype, device=X.device)
    for start in range(0, X.shape[1], chunk_size):
        values, order = X[:, start : start + chunk_size].sort(dim=0)
        pos_sorted = pos[order]
        # number of positives / negatives with an activation at or below each sorted value
        pos_below = pos_sorted.cumsum(dim=0)
        neg_below = (~pos_sorted).cumsum(dim=0)
        # predict class 1 above the threshold, class 0 at or below it
        correct = (n_pos - pos_below) + neg_below
        correct = torch.maximum(correct, n - correct)
        # a threshold can only sit between two distinct activation values
        is_boundary = torch.ones_like(pos_sorted)
        is_boundary[:-1] = values[1:] != values[:-1]
        correct = torch.where(is_boundary, correct, torch.zeros_like(correct))
        scores[start : start + chunk_size] = (correct.max(dim=0).values / n).to(X.dtype)
    return scores


def f1_scores(
    X: torch.Tensor, y: torch.Tensor, chunk_size: int = _CHUNK_SIZE
) -> torch.Tensor:
    """
    The best training F1 of a single threshold on each latent's activation,
    predicting either class above the threshold. F1 is the one the library reports
    as `test_f1`, scikit-learn's `f1_score(average="weighted")`: the F1 of each class,
    weighted by the class's share of the rows (so it does not depend on which class
    is called positive).
    """
    X = _as_float(X)
    pos = (y == 1).to(X.device)
    n_pos = int(pos.sum())
    n_neg = pos.numel() - n_pos
    scores = torch.empty(X.shape[1], dtype=X.dtype, device=X.device)
    for start in range(0, X.shape[1], chunk_size):
        values, order = X[:, start : start + chunk_size].sort(dim=0)
        pos_sorted = pos[order]
        # number of positives / negatives with an activation at or below each sorted value
        pos_below = pos_sorted.cumsum(dim=0)
        neg_below = (~pos_sorted).cumsum(dim=0)
        # predict class 1 above the threshold and class 0 at or below it, or the reverse
        f1 = torch.maximum(
            _weighted_f1(n_pos - pos_below, neg_below, n_pos, n_neg),
            _weighted_f1(pos_below, n_neg - neg_below, n_pos, n_neg),
        )
        # a threshold can only sit between two distinct activation values
        is_boundary = torch.ones_like(pos_sorted)
        is_boundary[:-1] = values[1:] != values[:-1]
        f1 = torch.where(is_boundary, f1, torch.zeros_like(f1))
        scores[start : start + chunk_size] = f1.max(dim=0).values.to(X.dtype)
    return scores


def _weighted_f1(
    true_pos: torch.Tensor, true_neg: torch.Tensor, n_pos: int, n_neg: int
) -> torch.Tensor:
    """
    scikit-learn's `f1_score(average="weighted")` from the number of correctly
    predicted rows of each class: the F1 of each class (0 where it is undefined),
    weighted by the class's share of the rows.
    """
    true_pos = true_pos.to(torch.float64)
    true_neg = true_neg.to(torch.float64)
    # false positives + false negatives: the same for both classes
    errors = (n_pos - true_pos) + (n_neg - true_neg)
    f1_pos = 2 * true_pos / (2 * true_pos + errors).clamp_min(1)
    f1_neg = 2 * true_neg / (2 * true_neg + errors).clamp_min(1)
    return (n_pos * f1_pos + n_neg * f1_neg) / max(n_pos + n_neg, 1)


# ----------------------------------------------------------------------------
# rankings
# ----------------------------------------------------------------------------


def rank_by(score_fn: ScoreFn, name: str | None = None) -> SelectionFn:
    """
    Turn a per-latent score into a selection method: the k latents with the largest
    `score_fn(X_train, y_train)`, ties going to the lower latent index. The sets are
    nested (the latents for a smaller k are the first ones for a larger k). The method
    is named `name`, or after `score_fn`.
    """

    def select(
        X_train: torch.Tensor, y_train: torch.Tensor, ks: Sequence[int]
    ) -> dict[int, torch.Tensor]:
        scores = score_fn(X_train, y_train)
        if scores.shape != (X_train.shape[1],):
            raise ValueError(
                f"A score function must return one score per latent "
                f"({X_train.shape[1]}), got shape {tuple(scores.shape)}"
            )
        order = torch.argsort(scores, descending=True, stable=True)
        return {k: order[:k] for k in ks}

    select.__name__ = name or getattr(score_fn, "__name__", "select")
    return select


def mean_diff_selection_fn(
    normalize_fn: Callable[[torch.Tensor], torch.Tensor],
) -> SelectionFn:
    """A selection method that ranks latents by the mean difference after `normalize_fn`."""

    def custom_mean_diff(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return mean_diff_scores(X, y, normalize_fn)

    return rank_by(custom_mean_diff)


# ----------------------------------------------------------------------------
# beam search
# ----------------------------------------------------------------------------


@torch.no_grad()
def beam_search(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    ks: Sequence[int],
    *,
    criterion: BeamCriterion = DEFAULT_TARGET_METRIC,
    beam_width: int = 16,
    n_extensions: int = 32,
    pool_size: int = 4096,
    late_pool_size: int = 256,
    late_pool_after: int = 8,
    n_pairs: int = 2048,
    max_beam_size: int = 64,
    rows_per_searched_latent: int | None = 10,
    C: float = 1.0,
    device: str | torch.device | None = None,
    max_batch_elements: float = 1.2e8,
) -> dict[int, torch.Tensor]:
    """
    For each k, search for the k latents on which a logistic-regression probe has the
    best training AUC (`criterion="auc"`, the default), accuracy (`"accuracy"`) or F1
    (`"f1"`: the weighted F1 the library reports as `test_f1`; accuracy and F1 are
    those of the probe's predictions at its 0.5 threshold). `selection_method="beam"`
    is this function with its default arguments and the run's `target_metric` as the
    criterion.

    - k = 1: the exact single-latent rule: the latent with the best AUC
      (`auc_scores`), or the best single-threshold training accuracy
      (`accuracy_scores`) or F1 (`f1_scores`).
    - k = 2: every pair among the `pool_size` latents most correlated with the label
      is screened in closed form by the R^2 of a least-squares fit of the label, and
      the `n_pairs` best pairs are scored by the probe.
    - k = 3 to `max_beam_size`: a beam of `beam_width` sets, seeded with the best
      pairs. Each set proposes the `n_extensions` latents that most improve its
      least-squares fit, the probe scores every proposal, and the `beam_width` best
      sets are kept. Proposals come from the `pool_size` most correlated latents for
      sets of up to `late_pool_after` latents and from the `late_pool_size` most
      correlated latents after that (with about 1,000 training rows, searching the
      large pool for longer overfits). The sets for different k are not nested.
    - k > `max_beam_size`: the largest beam set, extended with the remaining latents
      in order of correlation with the label.

    With few training rows a search over many latents fits noise, and the sets it
    finds test worse than the most correlated latents. So the search chooses at most
    max(1, n_minority // `rows_per_searched_latent`) latents, where n_minority is the
    number of rows of the smaller class in `y_train` (None: no such limit). With the
    default of 10, sets of up to 64 latents are only searched with 640 or more rows
    in the smaller class, and 1,024 balanced rows give searched sets of up to 51. A
    larger k gets the searched set at the limit, extended in order of correlation as
    above (the limit that applies is the smaller of this one and `max_beam_size`).
    k = 1 is always the exact single-latent rule. The limit depends on the rows this
    call is given, so it is lower for a selection inside a validation split.

    The probe that scores candidate sets is an L2-regularized logistic regression
    (strength `C`, as in scikit-learn) fitted by Newton's method in torch, on the
    activations as they are. It stands in for the library's final probe during the
    search: fitting the final probe (with its cross-validated regularization) on
    every candidate would be far too slow. Only training rows are used. Ties in the
    criterion go to the lower training log-loss. The search uses no random numbers,
    so it returns the same sets every time.

    The search runs on `device` (default: where `X_train` is). It wants a GPU: a few
    seconds per task there, minutes on a CPU. `max_batch_elements` bounds the size of
    the batched probe fits (and so the memory used). Returns, for each k, latent
    indices on the device of `X_train`.
    """
    if criterion not in ("auc", "accuracy", "f1"):
        raise ValueError(
            f'criterion must be "auc", "accuracy" or "f1", got {criterion!r}'
        )
    out_device = X_train.device
    X = _as_float(X_train)
    if device is not None:
        X = X.to(device)
    n_latents = X.shape[1]
    ks = [int(k) for k in ks]
    if any(k < 1 or k > n_latents for k in ks):
        raise ValueError(
            f"Every k must be between 1 and the number of latents ({n_latents}), got {ks}"
        )
    if not ks:
        return {}
    pos = (y_train == 1).to(X.device)
    by_correlation = torch.argsort(
        correlation_scores(X, pos), descending=True, stable=True
    )
    n_pos = int(pos.sum())
    if n_pos == 0 or n_pos == pos.numel():
        # a single class: nothing to search for
        return {k: by_correlation[:k].to(out_device) for k in ks}

    pool = by_correlation[:pool_size]
    n_minority = min(n_pos, pos.numel() - n_pos)
    max_searched = _max_searched_latents(
        n_minority, rows_per_searched_latent, max_beam_size
    )
    largest = min(max(ks), max_searched, pool.numel())
    sets: dict[int, torch.Tensor] = {}
    if 1 in ks or largest < 2:
        single_latent_score = {
            "auc": auc_scores,
            "accuracy": accuracy_scores,
            "f1": f1_scores,
        }[criterion]
        single = single_latent_score(X, pos)
        sets[1] = torch.argsort(single, descending=True, stable=True)[:1]
    if largest >= 2:
        dtype = torch.float32 if X.device.type == "mps" else torch.float64
        search = _ProbeBeam(X[:, pool].to(dtype), pos, criterion, C, max_batch_elements)
        limit = lambda size: pool_size if size <= late_pool_after else late_pool_size
        found = search.run(largest, beam_width, n_extensions, n_pairs, limit)
        for size, columns in found.items():
            sets[size] = pool[columns].sort().values
        del search
    largest = max(largest, 1)

    if any(k > largest for k in ks):
        base = sets[largest]
        in_base = torch.zeros(n_latents, dtype=torch.bool, device=X.device)
        in_base[base] = True
        rest = by_correlation[~in_base[by_correlation]]
        for k in ks:
            if k > largest:
                sets[k] = torch.cat([base, rest[: k - largest]])
    return {k: sets[k].to(out_device) for k in ks}


def _max_searched_latents(
    n_minority: int, rows_per_searched_latent: int | None, max_beam_size: int
) -> int:
    """
    The largest set `beam_search` searches for: `max_beam_size`, and with a limit on
    the rows per searched latent no more than max(1, n_minority // that many rows).
    """
    if rows_per_searched_latent is None:
        return max_beam_size
    if rows_per_searched_latent < 1:
        raise ValueError(
            "rows_per_searched_latent must be at least 1 (or None for no limit), got "
            f"{rows_per_searched_latent}"
        )
    return min(max_beam_size, max(1, n_minority // int(rows_per_searched_latent)))


class _ProbeBeam:
    """
    Beam search over the columns of a pool matrix whose columns are ordered by
    |correlation| with the label, so its first L columns are the L-latent pool.
    """

    def __init__(
        self,
        X_pool: torch.Tensor,
        pos: torch.Tensor,
        criterion: BeamCriterion,
        C: float,
        max_batch_elements: float,
    ):
        self.X = X_pool
        self.pos = pos
        self.y = pos.to(X_pool.dtype)
        self.criterion = criterion
        self.C = C
        self.max_batch_elements = max_batch_elements
        self.n, self.n_pool = X_pool.shape
        # centered columns of unit norm (constant columns are 0), and the same for the label
        Z = X_pool - X_pool.mean(dim=0)
        norms = Z.norm(dim=0)
        Z = Z / norms.clamp_min(1e-12)
        Z[:, norms <= 1e-10] = 0.0
        self.Z = Z
        label = self.y - self.y.mean()
        self.label = label / label.norm().clamp_min(1e-12)

    def run(
        self,
        max_size: int,
        beam_width: int,
        n_extensions: int,
        n_pairs: int,
        limit: Callable[[int], int],
    ) -> dict[int, torch.Tensor]:
        """The best set found (pool columns) for every size from 2 to `max_size`."""
        device = self.X.device
        pairs = self._best_pairs_by_least_squares(n_pairs)
        key, thetas = self.score(pairs)
        top = torch.argsort(key, descending=True, stable=True)[:beam_width]
        kept, thetas = pairs[top], thetas[top]
        best = {2: kept[0].clone()}
        for size in range(3, max_size + 1):
            n_prefix = min(limit(size), self.n_pool)
            gain = self._least_squares_gain(kept)
            if bool((gain[:, :n_prefix] >= 0).any()):
                gain[:, n_prefix:] = -1.0
            # (otherwise the prefix is used up: propose from the whole pool)
            n_proposals = min(n_extensions, self.n_pool)
            proposed = torch.argsort(gain, dim=1, descending=True, stable=True)
            proposed = proposed[:, :n_proposals]
            proposed_gain = gain.gather(1, proposed)
            candidates = torch.cat(
                [kept.repeat_interleave(n_proposals, 0), proposed.reshape(-1, 1)], 1
            )
            parent = torch.arange(kept.shape[0], device=device)
            parent = parent.repeat_interleave(n_proposals)
            is_new = proposed_gain.reshape(-1) >= 0
            candidates, parent = candidates[is_new], parent[is_new]
            # one copy of each set, keeping its columns in the order they were added
            _, inverse = torch.unique(
                candidates.sort(1).values, dim=0, return_inverse=True
            )
            first = torch.full(
                (int(inverse.max()) + 1,),
                candidates.shape[0],
                dtype=torch.long,
                device=device,
            ).scatter_reduce(
                0, inverse, torch.arange(candidates.shape[0], device=device), "amin"
            )
            candidates, parent = candidates[first], parent[first]
            key, new_thetas = self.score(candidates, parent, thetas)
            top = torch.argsort(key, descending=True, stable=True)[:beam_width]
            kept, thetas = candidates[top], new_thetas[top]
            best[size] = kept[0].clone()
        return best

    def score(
        self,
        sets: torch.Tensor,
        parent: torch.Tensor | None = None,
        parent_thetas: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Fit the probe on each set of columns [n_sets, size] (the newest column last).
        Returns the criterion [n_sets] (larger is better) and the fitted coefficients
        [n_sets, size + 1]. The fits start from the coefficients of each set's parent
        (`parent_thetas[parent]`) when given.
        """
        n_sets, size = sets.shape
        chunk = int(max(32, self.max_batch_elements / (self.n * (size + 1))))
        keys, thetas = [], []
        for start in range(0, n_sets, chunk):
            A = self.X[:, sets[start : start + chunk]].permute(1, 0, 2)
            ones = torch.ones(A.shape[0], self.n, 1, dtype=A.dtype, device=A.device)
            A = torch.cat([A, ones], 2)
            init = None
            if parent is not None and parent_thetas is not None:
                theta0 = parent_thetas[parent[start : start + chunk]]
                init = torch.cat(
                    [theta0[:, :-1], torch.zeros_like(theta0[:, :1]), theta0[:, -1:]], 1
                )
            theta, logits = _fit_logistic(A, self.y, self.C, init)
            log_loss = torch.nn.functional.softplus(logits) - self.y * logits
            log_loss = log_loss.mean(1)
            if self.criterion == "accuracy":
                accuracy = ((logits > 0) == self.pos).to(A.dtype).mean(1)
                keys.append(accuracy - 1e-6 * torch.tanh(log_loss))
            elif self.criterion == "f1":
                predicted = logits > 0
                f1 = _weighted_f1(
                    (predicted & self.pos).sum(1),
                    (~predicted & ~self.pos).sum(1),
                    int(self.pos.sum()),
                    int((~self.pos).sum()),
                ).to(A.dtype)
                keys.append(f1 - 1e-6 * torch.tanh(log_loss))
            else:
                auc = _auc_of_logits(logits, self.pos).to(A.dtype)
                keys.append(auc - 1e-9 * torch.tanh(log_loss))
            thetas.append(theta)
        return torch.cat(keys), torch.cat(thetas)

    def _best_pairs_by_least_squares(
        self, n_pairs: int, chunk: int = 1024
    ) -> torch.Tensor:
        """The `n_pairs` pairs of pool columns [n, 2] with the largest R^2, best first."""
        Z, n_pool = self.Z, self.n_pool
        r = Z.T @ self.label
        r2 = r * r
        best_value = torch.empty(0, dtype=Z.dtype, device=Z.device)
        best_pairs = torch.empty(0, 2, dtype=torch.long, device=Z.device)
        columns = torch.arange(n_pool, device=Z.device)
        for start in range(0, n_pool, chunk):
            stop = start + chunk
            rho = Z[:, start:stop].T @ Z
            denominator = 1 - rho * rho
            numerator = (
                r2[start:stop, None]
                + r2[None, :]
                - 2 * r[start:stop, None] * r[None, :] * rho
            )
            value = torch.where(
                denominator > 1e-3,
                numerator / denominator.clamp_min(1e-3),
                torch.maximum(r2[start:stop, None], r2[None, :]),
            ).clamp(max=1.0)
            # each pair once
            value[columns[None, :] <= columns[start:stop, None]] = -1.0
            top_value, flat = value.flatten().topk(min(n_pairs, value.numel()))
            pairs = torch.stack([flat // n_pool + start, flat % n_pool], 1)
            best_value = torch.cat([best_value, top_value])
            best_pairs = torch.cat([best_pairs, pairs])
            if best_value.numel() > n_pairs:
                keep = best_value.topk(n_pairs).indices
                best_value, best_pairs = best_value[keep], best_pairs[keep]
        order = torch.argsort(best_value, descending=True, stable=True)
        return best_pairs[order][best_value[order] >= 0]

    def _least_squares_gain(self, kept: torch.Tensor) -> torch.Tensor:
        """
        For every kept set [n_sets, size], the increase in the R^2 of the least-squares
        fit of the label from adding each pool column [n_sets, n_pool]; -1 for the
        columns already in the set.
        """
        Z, label = self.Z, self.label
        Q = torch.linalg.qr(Z[:, kept].permute(1, 0, 2)).Q
        residual = label[None, :] - (
            Q @ (Q.transpose(1, 2) @ label).unsqueeze(-1)
        ).squeeze(-1)
        projection = Q.transpose(1, 2) @ Z
        norm2 = 1 - (projection * projection).sum(1)
        numerator = (residual @ Z) ** 2
        gain = torch.where(
            norm2 > 1e-6,
            numerator / norm2.clamp_min(1e-6),
            torch.zeros_like(numerator),
        )
        # rounding noise is no gain (once a set fits the labels exactly, its
        # proposals are the remaining columns most correlated with the label)
        gain[gain < 1e-12] = 0.0
        gain.scatter_(1, kept, -1.0)
        return gain


def _fit_logistic(
    A: torch.Tensor,
    y: torch.Tensor,
    C: float,
    theta: torch.Tensor | None = None,
    max_iter: int = 12,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    A batch of L2-regularized logistic regressions by Newton's method with step
    halving: scikit-learn's objective, C * sum of log-losses + |w|^2 / 2, with an
    unpenalized intercept. A is [n_fits, n_samples, n_features + 1] with a last column
    of ones and y is [n_samples] of 0 / 1. Returns the coefficients
    [n_fits, n_features + 1] and the logits [n_fits, n_samples].
    """
    n_fits, _, n_params = A.shape
    penalty = torch.ones(n_params, dtype=A.dtype, device=A.device)
    penalty[-1] = 0.0
    if theta is None:
        theta = torch.zeros(n_fits, n_params, dtype=A.dtype, device=A.device)
    else:
        theta = theta.clone()
    jitter = 1e-9 * torch.eye(n_params, dtype=A.dtype, device=A.device)
    y = y.to(A.dtype)[None, :]

    def objective(coefficients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = (A @ coefficients.unsqueeze(-1)).squeeze(-1)
        log_loss = (torch.nn.functional.softplus(logits) - y * logits).sum(1)
        ridge = 0.5 * (penalty * coefficients * coefficients).sum(1)
        return C * log_loss + ridge, logits

    value, logits = objective(theta)
    for _ in range(max_iter):
        p = torch.sigmoid(logits)
        gradient = C * (A.transpose(1, 2) @ (p - y).unsqueeze(-1)).squeeze(-1)
        gradient = gradient + penalty * theta
        weight = (p * (1 - p)).clamp_min(1e-12)
        hessian = C * (A * weight.unsqueeze(-1)).transpose(1, 2) @ A
        hessian = hessian + torch.diag(penalty) + jitter
        step = torch.linalg.solve(hessian, gradient.unsqueeze(-1)).squeeze(-1)
        if float((step.abs() / (1 + theta.abs())).max()) < tol:
            break
        scale = torch.ones(n_fits, dtype=A.dtype, device=A.device)
        done = torch.zeros(n_fits, dtype=torch.bool, device=A.device)
        new_theta, new_value, new_logits = theta, value, logits
        for _ in range(10):
            candidate = theta - scale[:, None] * step
            candidate_value, candidate_logits = objective(candidate)
            accept = (candidate_value <= value + 1e-12) & ~done
            new_theta = torch.where(accept[:, None], candidate, new_theta)
            new_value = torch.where(accept, candidate_value, new_value)
            new_logits = torch.where(accept[:, None], candidate_logits, new_logits)
            done |= accept
            if bool(done.all()):
                break
            scale = torch.where(done, scale, scale * 0.5)
        theta, value, logits = new_theta, new_value, new_logits
    return theta, logits


def _auc_of_logits(logits: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """The AUC of each row of logits [n_fits, n_samples], ties given their average rank."""
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    values, order = logits.T.sort(dim=0)
    ranks = _average_ranks_of_sorted(values)
    rank_sum = (ranks * pos[order]).sum(dim=0)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1)


# ----------------------------------------------------------------------------
# running a selection method
# ----------------------------------------------------------------------------


def selection_method_name(selection_method: SelectionMethod | SelectionFn) -> str:
    """
    The name a selection method is recorded under (in results and result file names):
    the method itself if it is one of `SELECTION_METHODS`; for a callable, its `name`
    attribute if it has one and its `__name__` otherwise.
    """
    if isinstance(selection_method, str):
        if selection_method not in SELECTION_METHODS:
            hint = ""
            if selection_method in _FORMER_BEAM_NAMES:
                hint = (
                    ' For a beam search use selection_method="beam" with '
                    f'target_metric="{_FORMER_BEAM_NAMES[selection_method]}".'
                )
            raise ValueError(
                f"Invalid selection_method: {selection_method!r}. Use one of "
                f"{list(SELECTION_METHODS)} or a function "
                "select(X_train, y_train, ks) -> {k: indices}." + hint
            )
        return selection_method
    if not callable(selection_method):
        raise ValueError(f"Invalid selection_method: {selection_method!r}")
    name = getattr(selection_method, "name", None)
    if name is None:
        name = getattr(selection_method, "__name__", None)
    if not isinstance(name, str) or not _VALID_NAME.fullmatch(name):
        raise ValueError(
            "A custom selection_method needs a name, which is recorded in the results "
            "and used in result file names (letters, digits, '_', '-' and '.'). "
            f"{selection_method!r} has "
            + ("none" if name is None else f"the name {name!r}")
            + ". Use a named function (not a lambda or functools.partial), or set a "
            "`name` attribute on it."
        )
    if name in SELECTION_METHODS:
        raise ValueError(
            f"A custom selection_method cannot be named {name!r}, which is a built-in "
            "method. Rename the function or set a different `name` attribute on it."
        )
    if "_metric-" in name or name.endswith(_RESERVED_NAME_ENDINGS):
        raise ValueError(
            f"A custom selection_method cannot be named {name!r}: '_metric-' and the "
            f"endings {list(_RESERVED_NAME_ENDINGS)} mark other settings in result "
            "file names. Rename the function or set a different `name` attribute on it."
        )
    return name


def uses_leak_free_validation(
    selection_method: SelectionMethod | SelectionFn,
    leak_free_validation: bool | None = None,
) -> bool:
    """
    Whether the probe's regularization strength is validated without a leak from
    latent selection. `leak_free_validation=None` means yes for every selection method
    except "norm_mean_diff" (the default method), which keeps the library's original
    validation so that existing results reproduce exactly; True / False force it on /
    off for every method.

    The original validation selects latents on all training rows and then holds some
    of those rows out to choose the regularization strength, so the held-out rows have
    already influenced which latents the probe sees. Leak-free validation selects the
    latents again inside each validation split, on the rows the probe is fitted on.
    """
    if leak_free_validation is None:
        return selection_method != DEFAULT_SELECTION_METHOD
    return bool(leak_free_validation)


def select_latents(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    ks: Sequence[int],
    selection_method: SelectionMethod | SelectionFn = DEFAULT_SELECTION_METHOD,
    device: str | torch.device | None = None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
) -> dict[int, torch.Tensor]:
    """
    The latents each k-sparse probe is trained on: for every k in `ks`, the indices of
    the k latents chosen by `selection_method` on the training set.

    The method is called once, with all the distinct values of k in ascending order. A
    k larger than the number of latents selects every latent. What a custom method
    returns is checked: it must map every requested k to k distinct latent indices.

    `target_metric` is what "beam" searches for (the best training AUC, accuracy or
    F1); the other methods ignore it. `device` is where "beam" runs its search
    (default: where `X_train` is); the other methods ignore it too. The indices are
    returned on the device of `X_train`.
    """
    name = selection_method_name(selection_method)
    check_target_metric(target_metric)
    n_latents = X_train.shape[1]
    ks = [int(k) for k in ks]
    if any(k < 1 for k in ks):
        raise ValueError(f"Every k must be at least 1, got {ks}")
    requested = sorted({min(k, n_latents) for k in ks})
    select = _selection_fn(selection_method, device, target_metric)
    selected = _check_selection(
        select(X_train, y_train, requested), requested, n_latents, name
    )
    return {k: selected[min(k, n_latents)].to(X_train.device) for k in ks}


def get_sorted_indices(
    X_train_sae: torch.Tensor,
    y_train: torch.Tensor,
    selection_method: SelectionMethod = DEFAULT_SELECTION_METHOD,
) -> torch.Tensor:
    """
    All latent indices from best to worst under one of the rankings
    ("norm_mean_diff", "raw_mean_diff" or "correlation"); its first k are the latents
    of a k-sparse probe. The other methods choose a set for each k, not an order: use
    `select_latents`.
    """
    if selection_method not in RANKING_METHODS:
        raise ValueError(
            f"get_sorted_indices needs one of {list(RANKING_METHODS)}, got "
            f"{selection_method!r}; use select_latents for other selection methods"
        )
    n_latents = X_train_sae.shape[1]
    return select_latents(X_train_sae, y_train, [n_latents], selection_method)[
        n_latents
    ]


def _selection_fn(
    selection_method: SelectionMethod | SelectionFn,
    device: str | torch.device | None,
    target_metric: TargetMetric = DEFAULT_TARGET_METRIC,
) -> SelectionFn:
    if callable(selection_method):
        return selection_method
    if selection_method == "norm_mean_diff":
        return rank_by(norm_mean_diff_scores)
    if selection_method == "raw_mean_diff":
        return rank_by(raw_mean_diff_scores)
    if selection_method == "correlation":
        return rank_by(correlation_scores)
    if selection_method == "beam":
        return partial(beam_search, criterion=target_metric, device=device)
    raise ValueError(f"Invalid selection_method: {selection_method!r}")


def _check_selection(
    selected: object, ks: Sequence[int], n_latents: int, name: str
) -> dict[int, torch.Tensor]:
    prefix = f"selection_method {name!r}"
    if not isinstance(selected, Mapping):
        raise ValueError(
            f"{prefix} must return a dict mapping each k to the indices of the k "
            f"chosen latents, got {type(selected).__name__}"
        )
    checked: dict[int, torch.Tensor] = {}
    for k in ks:
        if k not in selected:
            raise ValueError(
                f"{prefix} returned no latents for k={k} "
                f"(it was asked for k in {list(ks)} and returned {list(selected)})"
            )
        indices = torch.as_tensor(selected[k])
        if (
            indices.ndim != 1
            or indices.is_floating_point()
            or indices.is_complex()
            or indices.dtype == torch.bool
        ):
            raise ValueError(
                f"{prefix} must return a 1-D tensor of latent indices for each k, got "
                f"shape {tuple(indices.shape)} and dtype {indices.dtype} for k={k}"
            )
        indices = indices.long()
        if indices.numel() != k:
            raise ValueError(f"{prefix} returned {indices.numel()} latents for k={k}")
        if int(indices.min()) < 0 or int(indices.max()) >= n_latents:
            raise ValueError(
                f"{prefix} returned latent indices outside 0..{n_latents - 1} for k={k}"
            )
        if indices.unique().numel() != k:
            raise ValueError(f"{prefix} returned the same latent twice for k={k}")
        checked[k] = indices
    return checked


def _as_float(X: torch.Tensor) -> torch.Tensor:
    return X if X.is_floating_point() else X.to(torch.float32)


def _average_ranks_of_sorted(values: torch.Tensor) -> torch.Tensor:
    """
    1-based ranks of values that are sorted ascending along dim 0, where tied values
    all get the average of the ranks they span.
    """
    n = values.shape[0]
    index = torch.arange(n, device=values.device).unsqueeze(1).expand_as(values)
    starts_group = torch.ones_like(values, dtype=torch.bool)
    starts_group[1:] = values[1:] != values[:-1]
    ends_group = torch.ones_like(starts_group)
    ends_group[:-1] = starts_group[1:]
    first = torch.where(starts_group, index, torch.zeros_like(index)).cummax(0).values
    last = (
        torch.where(ends_group, index, torch.full_like(index, n - 1))
        .flip(0)
        .cummin(0)
        .values.flip(0)
    )
    return (first + last).to(torch.float64) / 2 + 1

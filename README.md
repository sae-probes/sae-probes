# SAE Probes Benchmark

[![PyPI](https://img.shields.io/pypi/v/sae-probes?color=blue)](https://pypi.org/project/sae-probes/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![build](https://github.com/sae-probes/sae-probes/actions/workflows/ci.yaml/badge.svg)](https://github.com/sae-probes/sae-probes/actions/workflows/ci.yaml)

This repository contains the code for the paper [_Are Sparse Autoencoders Useful? A Case Study in Sparse Probing_](https://arxiv.org/pdf/2502.16681), but has been reformatted into a Python package that will work with any SAE that can be loaded in [SAELens](https://github.com/jbloomAus/SAELens). This makes it easy to use the sparse probing tasks from the paper as a standalone SAE benchmark.

# Installation

```
pip install sae-probes
```

## Running evaluations

You can run benchmarks directly; any missing model activations are generated on demand. If you don't pass a `model_cache_path`, a temporary directory is used and cleaned up when the function completes. To persist activations across runs (recommended for repeated experiments), provide a `model_cache_path`.

## Training Probes

Probes can be trained directly on the model activations (baselines) or on SAE activations. In both cases, the following test data-balance settings are available: `"normal"`, `"scarcity"`, and `"imbalance"`. For more details about these settings, see the original paper. For the most standard sparse-probing benchmark, use the `normal` setting.

### SAE Probes

The most standard use of this library is as a sparse probing benchmark for SAEs using the `normal` setting. This is demonstrated below:

```python
from sae_probes import run_sae_evals
from sae_lens import SAE

# run the benchmark on a Gemma Scope SAE
release = "gemma-scope-2b-pt-res-canonical"
sae_id = "layer_12/width_16k/canonical"
sae = SAE.from_pretrained(release, sae_id)

run_sae_evals(
  sae=sae,
  model_name="gemma-2-2b",
  hook_name="blocks.12.hook_resid_post",
  reg_type="l1",
  setting="normal",
  results_path="/results/output/path",
  # model_cache_path is optional; if omitted, a temp dir is used and cleared after
  model_cache_path="/path/to/saved/activations",
  ks=[1, 16],
  # how the k latents of each probe are chosen; see "Choosing which latents to probe"
  selection_method="norm_mean_diff",  # the default
)
```

The sparse probing results for each dataset will be saved to `results_path` as a JSON file per dataset.

#### Choosing which latents to probe

A k-sparse probe is trained on k SAE latents that are chosen on the training set. The `selection_method` argument of `run_sae_evals` controls how they are chosen:

- `"norm_mean_diff"` (default): rank latents by the absolute difference between the class means of their activation, after dividing each latent by its mean nonzero activation, and take the top k. This is the method from the original paper and what published results use, so use it to compare with them. It depends on activation magnitudes: a latent that fires on both classes but fires very strongly on a few examples of one class can outrank a latent that fires on only one class.
- `"raw_mean_diff"`: the same without the normalization. This is the rule SAEBench's sparse probing uses; use it to compare with SAEBench.
- `"correlation"`: rank latents by the absolute correlation between their activation and the label. This is the mean difference divided by the latent's standard deviation, so it is much less affected by a few very large activations. Use it when you want a ranking that is cheap and does not depend on the scale of each latent.
- `"acc_beam"`: search for the set of k latents on which a probe has the best training accuracy. The three rankings above score each latent on its own, so their k best latents are often redundant (several latents that fire on the same examples); the search scores whole sets. Use it when you want the most accurate k-sparse probe the SAE allows and report test accuracy.
- `"auc_beam"`: the same search for the best training AUC. Use it when you report AUC.
- a function `select(X_train, y_train, ks) -> {k: indices}` of your own (see below).

**How the two searches work.** For `k=1` they take the latent with the best single-threshold training accuracy (`"acc_beam"`) or the best AUC (`"auc_beam"`). For `k=2` they consider every pair among the 4,096 latents most correlated with the label. For `k` from 3 to 64 they run a beam search: 16 candidate sets are kept, and each is extended by the latents that most improve a least-squares fit of the label. Candidate sets are scored by a logistic-regression probe on the training rows. For `k` above 64, the 64 latents found are extended with the remaining latents in order of correlation. There is nothing to tune, and no random numbers are involved.

**What to expect.** On eight SAEs for Gemma-2-2b layer 12 (16k to 262k latents, the 113 datasets), compared with taking the k latents with the best individual training accuracy, `"acc_beam"` raised mean test accuracy by 0.013 at `k=2`, 0.014 at `k=4`, 0.013 at `k=8`, 0.012 at `k=16`, 0.009 at `k=32` and 0.005 at `k=64`. At `k=1` it is 0.002 more accurate than the latent most correlated with the label. In an earlier version of the search (up to `k=16`), searching for AUC instead of accuracy raised test AUC by about 0.012 at `k=2`, 0.010 to 0.012 at `k=4` and 0.005 to 0.008 at `k=16`, and lowered test accuracy by 0.006 at `k=2` and 0.002 at `k=4`.

**Small and unbalanced training sets.** With few training rows a search over many latents fits noise, so the searches choose at most one latent per 10 training rows of the smaller class (at least one) and fill a larger `k` in order of correlation: without this limit they were up to 0.010 worse than `"correlation"` in mean test AUC and accuracy with 20 to 275 balanced rows; with it they are within 0.001 on the measure they optimize, and unchanged up to `k=51` at 1,024 balanced rows. For AUC use `"auc_beam"`, also on unbalanced data: with 15% to 85% positives its mean test AUC was 0.007 to 0.015 above `"correlation"` and 0.003 to 0.011 above `"norm_mean_diff"`, and only when the smaller class is 10% of the rows or less is `"norm_mean_diff"` as good or better (about 0.010 ahead at 5%, 10% and 95% positives, level at 90%). `"acc_beam"` is for accuracy on roughly balanced data: its test accuracy was at or above that of `"correlation"` at every class balance, but its test AUC was 0.006 to 0.008 lower at 10%, 15%, 80% and 85% positives. (Measured on one Gemma Scope SAE for Gemma-2-9b with 16k latents and the 113 datasets; a 131k SAE on half of the datasets shows the same pattern.)

**The searches want a GPU.** They run on the `device` passed to `run_sae_evals`. One selection for every dataset and every `k` up to 64 takes about 75 seconds per SAE on a GPU, and about 3 hours on one CPU thread (1 hour up to `k=32`). With leak-free validation (next paragraph), which is the default for the searches, each dataset needs a second selection, so expect about twice that.

**Leak-free validation.** The probe's regularization strength is chosen on held-out training rows. Originally the latents were selected on all training rows first, so the held-out rows had already influenced which latents the probe sees: the validation score (`val_auc`) is too optimistic and the chosen regularization can be too weak, more so the more the selection method fits the training set. With leak-free validation the selection is repeated inside each validation split, on the rows the probe is fitted on (the final probe still uses the latents selected on all training rows). It is on for every `selection_method` except the default `"norm_mean_diff"`, which keeps the original validation so that existing results reproduce exactly; pass `leak_free_validation=True` to turn it on there too, or `leak_free_validation=False` to get the original validation with any method (for comparison with older results).

**Your own selection function.** Pass a function that takes the training activations (`n_samples x n_latents`), the training labels and the list of probe sizes, and returns the indices of the chosen latents for each size:

```python
import torch

def firing_rate_difference(X_train, y_train, ks):
    active = (X_train != 0).float()
    scores = (active[y_train == 1].mean(dim=0) - active[y_train == 0].mean(dim=0)).abs()
    order = torch.argsort(scores, descending=True)
    return {k: order[:k] for k in ks}

run_sae_evals(..., selection_method=firing_rate_difference)
```

The function is called once with all values of `k` (and once more per validation split, on a subset of the training rows, for leak-free validation). It never receives test data. It must return `k` distinct latent indices for every `k`, and it needs a name (a named function, or any callable with a `name` attribute), which is recorded in the results. The search behind the two beam methods (`beam_search`, whose settings are keyword arguments) and per-latent scores such as `auc_scores` and `accuracy_scores` can be imported from `sae_probes.latent_selection` to build on.

Results for a non-default `selection_method` are saved with a `_sel-<method>` suffix (e.g. `..._l1_sel-acc_beam.json`), so they never overwrite or get mistaken for results from the default method. Results with a validation that is not the method's default get a further suffix (`_leakfree` for `"norm_mean_diff"` with `leak_free_validation=True`, `_origval` for the other methods with `leak_free_validation=False`). Each result also records the `selection_method` and `leak_free_validation` used.

When `binarize=True`, latents are selected on the binarized activations that the probe is trained on, whichever method is used. (Versions up to 0.4.2 ranked latents on the continuous activations and binarized afterwards, which often selected latents that separate the classes by activation strength but fire on both.)

The `mean_diff_normalization` argument is deprecated in favor of `selection_method`: `"mean"` is `selection_method="norm_mean_diff"`, `"none"` is `selection_method="raw_mean_diff"`, and a custom normalization function can be passed as `selection_method=mean_diff_selection_fn(normalize_fn)` (from `sae_probes.latent_selection`).

### Baseline Probes

You can now run baseline probes using a unified API that matches the SAE evaluation interface:

```python
from sae_probes import run_baseline_evals

# Run baseline probes with consistent API
run_baseline_evals(
  model_name="gemma-2-2b",
  hook_name="blocks.12.hook_resid_post",
  setting="normal",  # or "scarcity", "imbalance"
  results_path="/results/output/path",
  # model_cache_path is optional; if omitted, a temp dir is used and cleared after
  model_cache_path="/path/to/saved/activations",
)
```

#### Output Format

Both SAE and baseline probes now save results as **JSON files** with consistent structure:

- **SAE results**: `sae_probes_{model_name}/{setting}_setting/{dataset}_{hook_name}_{reg_type}.json`
- **Baseline results**: `baseline_results_{model_name}/{setting}_setting/{dataset}_{hook_name}_{method}.json`

Each JSON file contains a list with metrics and metadata for easy comparison between SAE and baseline approaches.

#### Optional: Pre-generating model activations

Pre-generating can speed up repeated runs and lets you inspect the saved tensors. It's optional because benchmarks will auto-generate missing activations on their first run if missing.

```python
from sae_probes import generate_dataset_activations

generate_dataset_activations(
  model_name="gemma-2-2b", # the TransformerLens name of the model
  hook_names=["blocks.12.hook_resid_post"], # Any TLens hook names
  batch_size=64,
  device="cuda",
  model_cache_path="/path/to/save/activations",
)
```

If you skip pre-generation, the benchmarks will create any missing activations automatically. Passing a `model_cache_path` persists them; if omitted, activations will be written to a temporary directory that is deleted after the run.

## Citation

If you use this code in your research, please cite:

```
@inproceedings{kantamnenisparse,
  title={Are Sparse Autoencoders Useful? A Case Study in Sparse Probing},
  author={Kantamneni, Subhash and Engels, Joshua and Rajamanoharan, Senthooran and Tegmark, Max and Nanda, Neel},
  booktitle={Forty-second International Conference on Machine Learning}
}
```

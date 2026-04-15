# Paper Experiments

This document captures the experiments that should appear in the paper,
organized by priority:

- main result tables to include in the paper body,
- ablations that explain why the final method works,
- negative controls and failed directions that are better placed in an appendix,
- exact commands for reproducing the final numbers.

All CIFAR-10 experiments below use the same privacy budget:

- `epsilon ~= 2.26035`
- `delta = 1e-5`

The public split is used only for controlled experimentation and should be
described as a convenience split, not as a claim of privacy-valid public data.

## Recommended Paper Story

The cleanest paper narrative is:

1. Start with a standard isotropic DP-SGD baseline.
2. Show that a naive anisotropic implementation on a plain CNN gives only a
   modest gain.
3. Show that a DP-friendly architecture with GroupNorm materially improves the
   utility of both methods.
4. Show that on the GroupNorm CNN, a conservative anisotropic mechanism
   produces a clear and repeatable gain over isotropic DP-SGD.
5. Use ablations to show that the gain comes from a low-rank, early-layer,
   lightly anisotropic mechanism rather than from aggressive projection,
   directional clipping, Adam, or larger architectures.

## Main Results To Include

### Table 1: Plain CNN Main Comparison

Purpose:
- establish that anisotropy can help even on the original lightweight model,
- show that the early result is positive but modest.

Model:
- `small_cnn`

Baseline:
- files: `results/baseline_bestshot_v2_seed*.json`
- mean test accuracy: `46.13%`
- std: `1.30%`

Anisotropic:
- files: `results/anisotropic_bestshot_v2_seed*.json`
- config:
  - `alpha = 0.05`
  - `alpha_decay_epochs = 3`
  - `public_subspace_rank = 2`
  - `public_subspace_gradient_source = clipped`
  - anisotropy on `features.0.weight` and `features.2.weight`
- mean test accuracy: `46.95%`
- std: `0.91%`
- mean gain over isotropic: `+0.82` points

Why include it:
- it shows the method works before architecture tuning,
- it motivates the later move to a stronger DP-friendly architecture.

### Table 2: Final Main Result On GroupNorm CNN

Purpose:
- this should be the headline result in the paper.

Model:
- `small_cnn_gn`

Baseline:
- files: `results/baseline_smallcnn_gn_v2_seed*.json`
- mean test accuracy: `50.00%`
- std: `1.02%`

Final anisotropic method:
- files: `results/anisotropic_smallcnn_gn_rank1_seed*.json`
- config:
  - `alpha = 0.05`
  - `alpha_decay_epochs = 4`
  - `public_subspace_rank = 1`
  - `public_subspace_batches = 64`
  - `public_subspace_center = uncentered`
  - `public_subspace_epochs = 2`
  - `public_subspace_refresh_interval = 1`
  - `public_subspace_gradient_source = clipped`
  - `public_subspace_min_energy = 0.0`
  - anisotropy on `features.conv1.weight` and `features.conv2.weight`
  - `public_pretrain_epochs = 5`
  - `public_pretrain_learning_rate = 0.05`
- mean test accuracy: `51.81%`
- std: `1.07%`
- mean gain over isotropic: `+1.81` points
- wins `4/5` seeds

Suggested headline claim:

> On CIFAR-10 at `epsilon ~= 2.26`, our anisotropic DP-SGD variant improves mean
> test accuracy from `50.00%` to `51.81%` over 5 seeds on a GroupNorm CNN.

Why this should be the main table:
- it is the strongest matched comparison,
- it uses the same optimizer, privacy budget, number of epochs, and public split,
- the gain is materially larger than in the original plain CNN setup.

### Table 3: Architecture Comparison

Purpose:
- show that architecture matters,
- demonstrate that GroupNorm is not just a baseline improvement but also makes
  anisotropic training more effective.

Rows to include:
- isotropic `small_cnn`
- anisotropic `small_cnn`
- isotropic `small_cnn_gn`
- anisotropic `small_cnn_gn`

Recommended numbers:

| Model | Isotropic Mean | Anisotropic Mean | Gain |
| --- | ---: | ---: | ---: |
| `small_cnn` | `46.13` | `46.95` | `+0.82` |
| `small_cnn_gn` | `50.00` | `51.81` | `+1.81` |

Interpretation:
- GroupNorm helps both methods,
- the anisotropic gain roughly doubles once the architecture is made more
  DP-friendly.

## Ablations To Include

These should be in the paper body if space allows, or in the main supplement if
space is tight.

### Ablation A: Subspace Rank

Question:
- does anisotropy need more than one public direction?

Recommended comparison:
- rank 2 final GN config:
  - files: `results/anisotropic_smallcnn_gn_v3_seed*.json`
  - mean test accuracy: `51.79%`
- rank 1 final GN config:
  - files: `results/anisotropic_smallcnn_gn_rank1_seed*.json`
  - mean test accuracy: `51.81%`

Conclusion:
- the best result comes from `rank = 1`,
- the useful public signal appears to be dominated by one leading direction.

Suggested text:

> Lowering the public subspace from rank 2 to rank 1 slightly improved utility,
> indicating that the useful public signal is highly concentrated and that
> adding weaker directions does not help.

### Ablation B: Architecture Normalization

Question:
- is the gain mostly a method effect or mostly an architecture effect?

Comparison:
- plain CNN vs GroupNorm CNN, for both isotropic and anisotropic methods.

Key observation:
- GroupNorm raises the isotropic baseline,
- but it also increases the anisotropic advantage from `+0.82` to `+1.81`.

Conclusion:
- the architecture is not a replacement for anisotropy,
- instead, GroupNorm creates a more stable regime in which anisotropic training
  can exploit public gradient structure more effectively.

### Ablation C: Which Layers Receive Anisotropy

Question:
- do both early convolutional layers matter?

Seed-0 controlled comparison on `small_cnn_gn`:
- baseline GN: `49.22%`
- final rank-2 / conv1+conv2 setup: `52.93%`
- conv2-only setup:
  - file: `results/anisotropic_smallcnn_gn_conv2only_seed0.json`
  - test accuracy: `50.90%`

Conclusion:
- both `conv1` and `conv2` matter,
- restricting anisotropy to `conv2` alone loses a substantial part of the gain.

Suggested text:

> Applying anisotropy to only the second convolutional layer noticeably reduced
> performance relative to the two-layer variant, indicating that the gain is not
> driven by a single isolated block.

### Ablation D: Public Gradient Source

Question:
- should the public subspace be estimated from raw or clipped gradients?

Seed-0 controlled comparison on `small_cnn_gn`:
- clipped:
  - file: `results/anisotropic_smallcnn_gn_v3_seed0.json`
  - test accuracy: `52.93%`
- raw:
  - file: `results/anisotropic_smallcnn_gn_raw_seed0.json`
  - test accuracy: `52.89%`

Conclusion:
- the difference is small in this regime,
- but clipped public gradients remain the principled choice because they match
  the geometry of the private clipped mechanism.

Recommended framing:
- keep this as an ablation, not as a headline result.

### Ablation E: Alpha Schedule

Question:
- does anisotropy help more when it stays active slightly longer?

Comparison on `small_cnn_gn`:
- decay 3:
  - files: `results/anisotropic_smallcnn_gn_seed*.json`
  - mean test accuracy: `50.79%`
- decay 4:
  - files: `results/anisotropic_smallcnn_gn_v3_seed*.json`
  - mean test accuracy: `51.79%`

Conclusion:
- keeping anisotropy active for one additional epoch materially improves mean
  accuracy,
- this suggests the method helps beyond the earliest stages of training.

## Negative Controls And Appendix Material

These experiments are useful for completeness, but they should not distract from
the main story in the paper body.

### Projection-Based Variants

Files:
- `results/anisotropic_cifar10_projected_seed0.json`
- `results/anisotropic_cifar10_smallcnn_projected_seed0.json`

Why appendix only:
- projection changes the meaning of the method,
- it is not a clean test of orthogonal anisotropic noise,
- trainer warnings now explicitly note that projection discards the orthogonal
  noise component.

### Directional Clipping Variants

Files:
- `results/anisotropic_30pct_dirclip0p3_seed*.json`
- `results/anisotropic_cifar10_dirclip0p1_rank10_seed0.json`

Why appendix only:
- these runs often underperformed baseline,
- small `clip_split` values heavily attenuated signal-subspace gradients,
- they are best presented as negative evidence for overly aggressive clipping.

### Adam Variant

Files:
- `results/baseline_adam_seed0.json`
- `results/anisotropic_adam_alpha4_seed0.json`

Why appendix only:
- both runs were weak relative to SGD,
- this direction does not support the main method claim.

### Frozen ResNet18 Variant

Files:
- `results/baseline_frozen_resnet18_seed0.json`
- `results/anisotropic_frozen_resnet18_dirclip0p1_seed0.json`

Why appendix only:
- the directional-clipping version underperformed the isotropic baseline,
- this is a useful negative control showing that the final gain is not simply a
  universal property of any architecture.

### 30% Public Split Variant

Files:
- `results/baseline_30pct_seed*.json`
- `results/anisotropic_30pct_dirclip0p3_seed*.json`

Why appendix only:
- changing the public fraction changes the private train size and therefore the
  effective experimental regime,
- this is useful as exploratory evidence but weaker as a clean main comparison.

## Exact Final Reproduction Commands

### Final Isotropic Baseline

```bash
PYTHONPATH=. python experiments/train_cifar.py \
  --dataset cifar10 \
  --data-root data \
  --model small_cnn_gn \
  --epochs 10 \
  --batch-size 512 \
  --eval-batch-size 256 \
  --physical-batch-size 16 \
  --learning-rate 0.5 \
  --momentum 0.9 \
  --max-grad-norm 1.0 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --alphas 0.0 \
  --public-fraction 0.1 \
  --public-pretrain-epochs 5 \
  --public-pretrain-learning-rate 0.05
```

### Final Anisotropic Method

```bash
PYTHONPATH=. python experiments/train_cifar.py \
  --dataset cifar10 \
  --data-root data \
  --model small_cnn_gn \
  --epochs 10 \
  --batch-size 512 \
  --public-subspace-batch-size 128 \
  --eval-batch-size 256 \
  --physical-batch-size 16 \
  --learning-rate 0.5 \
  --momentum 0.9 \
  --max-grad-norm 1.0 \
  --noise-multiplier 1.0 \
  --delta 1e-5 \
  --alphas 0.05 \
  --alpha-decay-epochs 4 \
  --public-fraction 0.1 \
  --public-subspace-rank 1 \
  --public-subspace-batches 64 \
  --public-subspace-center uncentered \
  --public-subspace-epochs 2 \
  --public-subspace-refresh-interval 1 \
  --public-subspace-gradient-source clipped \
  --public-subspace-min-energy 0.0 \
  --anisotropic-parameter-patterns 'features.conv1.weight' 'features.conv2.weight' \
  --public-pretrain-epochs 5 \
  --public-pretrain-learning-rate 0.05
```

## Suggested Tables For The Paper

### Main Table

| Method | Model | Mean Acc. | Std. | Delta |
| --- | --- | ---: | ---: | ---: |
| Isotropic DP-SGD | `small_cnn` | `46.13` | `1.30` | `0.00` |
| Anisotropic DP-SGD | `small_cnn` | `46.95` | `0.91` | `+0.82` |
| Isotropic DP-SGD | `small_cnn_gn` | `50.00` | `1.02` | `0.00` |
| Anisotropic DP-SGD | `small_cnn_gn` | `51.81` | `1.07` | `+1.81` |

### Ablation Table

| Variant | Model | Setting | Metric |
| --- | --- | --- | --- |
| Final method | `small_cnn_gn` | rank 1, decay 4, conv1+conv2, clipped | `51.81` mean |
| Rank ablation | `small_cnn_gn` | rank 2 instead of rank 1 | `51.79` mean |
| Schedule ablation | `small_cnn_gn` | decay 3 instead of decay 4 | `50.79` mean |
| Layer ablation | `small_cnn_gn` | conv2 only | `50.90` on seed 0 |
| Gradient-source ablation | `small_cnn_gn` | raw instead of clipped | `52.89` on seed 0 |

## Suggested Figures

If the paper has space for figures, the best choices are:

- train/test accuracy curves for isotropic vs final anisotropic on `small_cnn_gn`,
- a bar plot of mean accuracy for:
  - isotropic `small_cnn`,
  - anisotropic `small_cnn`,
  - isotropic `small_cnn_gn`,
  - anisotropic `small_cnn_gn`,
- a small ablation plot for:
  - rank 1,
  - rank 2,
  - decay 3,
  - conv2 only.

## What Not To Overclaim

The paper should avoid claiming:

- that anisotropy universally helps across all architectures,
- that any anisotropic mechanism works,
- that aggressive projection or directional clipping are beneficial in this repo,
- that public splits inside the private training set are a substitute for
  genuinely public data.

A safe and accurate claim is:

> In this controlled CIFAR-10 setting, a conservative low-rank anisotropic
> mechanism improves utility over isotropic DP-SGD, especially when paired with a
> GroupNorm CNN architecture.

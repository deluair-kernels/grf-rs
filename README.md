# grf-rs

Honest generalized random forests, treatment effect evaluation and exact policy trees in Rust. The core accepts column-major `f64` slices. Rayon parallelizes independent trees, queries and policy root splits.

## Build and run

Use stable Rust with Cargo. Local verification also requires Clang, uv, R with development headers, rustfmt and Clippy. Run from the repository root on macOS or Linux.

```sh
cargo build --release
scripts/verify.sh
```

The verifier builds the R bridge, runs release tests, checks parity, regenerates [benchmark results](benchmarks/results.json) and rejects hosted workflows. It exports the bundled R trial to `target/trial.bin` for the examples below. No remote CI is configured.

### Rust

```rust
use grf_core::{Matrix, Result, forest::Config, model::{Method, Model, Prediction}};

fn estimate(features: &[f64], yw: &[f64], n: usize, query: &[f64], m: usize)
    -> Result<Vec<Prediction>>
{
    let fit = Model::fit(Matrix::new(features, n)?, Matrix::new(yw, n)?,
                         Method::Causal, None, Config::default())?;
    fit.predict(Matrix::new(query, m)?, true)
}
```

Here `yw` contains all outcomes followed by all binary treatments. Pass cluster IDs in place of `None` to keep sampling and inference at the cluster level. Call `fit.oob(training_features)` in original row order for out-of-bag estimates. Use `policy::dr_rewards` followed by `policy::optimize` to retain the decision tree, total reward and action predictor.

### Python, R and CLI

These calls estimate the effect of delivery method at each vitamin C dose in [R's ToothGrowth experiment](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/ToothGrowth.html). All three use the same seed, training data and query.

```python
import numpy as np
from bindings.grf import run

train = np.memmap("target/trial.bin", dtype="float64", mode="r", shape=(60, 3), order="F")
query = np.unique(train[:, 0])[:, None]
print(run(1, train, 1, query, trees=128, se=True))
```

```r
source("bindings/grf.R")
train <- with(ToothGrowth, cbind(dose, len, as.double(supp == "OJ")))
grf(1, train, 1, matrix(unique(train[,1])), trees = 128, se = TRUE)
```

```sh
# OP N P ARG TREES SEED CLUSTERED SE MIN_LEAF OUTPUT_COUNT TRAIN [QUERY]
target/release/grf 1 60 1 0 128 1 0 1 5 6 target/trial.bin target/query.bin
```

The CLI maps immutable native-endian binary doubles and prints one number per line in column order. Python requires aligned Fortran-contiguous float64 matrices. R uses double matrices through `.Call`. The boundary borrows inputs without copying. Residuals, model state, scratch space and outputs require memory. Avoid concurrent writes to borrowed buffers. These interfaces fit and predict in one call. Reuse the Rust model for repeated prediction.

### Column contract

Training starts with `p` feature columns, then the columns below. With `clustered=1`, append a nonnegative integer cluster ID. Queries contain only features. Omitting a query evaluates training rows using all trees. With `se=1`, append one standard error column per estimate for methods 0, 1, 2, 4 and 5.

| Op | Method | Columns after features | Result |
|---:|---|---|---|
| 0 | Regression | Y | Conditional mean |
| 1 | Causal | Y, W or Y, W, m, e | CATE |
| 2 | Instrumental | Y, W, Z or Y, W, m, e, Z, r | Local IV ratio |
| 3 | Quantile | Y | Conditional quantile at `arg` in (0,1) |
| 4 | Multi-arm | Y, arm, m, e₁, …, eₖ | K contrasts with arm 0 |
| 5 | Survival | U, W, m, e, Δ, G, Q, H | Restricted mean survival contrast |
| 6 | Policy | One DR reward per action | Zero-based action at maximum depth `arg` |
| 7 | BLP | DR score | p coefficients then p robust SEs |
| 8 | RATE | DR score | AUTOC, SE, Qini, SE |
| 9 | Binary DR | W, e, μ₀, μ₁ | Augmented treatment score |
| 10 | Action DR | arm, all μ, all propensities | One reward per action |

For BLP include an intercept explicitly. For RATE the sole feature is the priority, higher first. For 9 and 10 the sole feature is Y. Arms start at zero. All inputs must be finite. Use held-out or cross-fitted nuisances and independent evaluation rankings.

## Estimating equations

Each tree samples floor(G/2) of G clusters without replacement. The first floor(G/4) determine splits. The rest supply estimation outcomes. A split lacking honest support in either child collapses. Each tree places equal mass on observations in the query leaf. The average of these distributions gives weights α.

* **Forests.** Write y = Y − m(X), w = W − e(X) and z = Z − r(X) for residuals from conditional means. Causal forests set z = w. The [local moment](https://arxiv.org/abs/1610.01271) solves Σ αᵢ zᵢ(yᵢ − wᵢᵀθ) = 0. CART maximizes squared child mean separation of inverse-Jacobian-scaled scores times nL nR / n. Multi-arm scores use residualized nonbaseline indicators. Short causal and IV layouts fit cluster-out-of-bag regression forests and clip estimated binary treatment probabilities to [10⁻⁶, 1 − 10⁻⁶].
* **Quantiles.** Split on q − 1{Y ≤ node quantile}. Return the smallest outcome whose weighted empirical CDF reaches q.
* **Survival.** For horizon h, U = min(T,C,h), Δ = 1{min(T,h) ≤ C}. Supply conditional censoring survival G(U), conditional expected restricted lifetime Q(U) given survival beyond U, and H = ∫₀ᵁ Q(t) dΛc(t) / G(t), conditional on treatment and features. Use the [augmented outcome](https://arxiv.org/abs/2001.09887) [ΔU + (1 − Δ)Q]/G − H and m = E[min(T,h) given X]. G must be positive. The caller estimates the survival nuisances.
* **Inference.** For each tree linearize its leaf moment at the forest estimate using the forest Jacobian. The [IJ variance](https://arxiv.org/abs/1510.04342) sums squared covariances of this influence with cluster inclusion indicators, scaled by G(G − 1)/(G − s)² for s sampled clusters. This is the raw IJ. Finite tree counts can inflate it. Nuisance fits are held fixed.
* **Evaluation.** The reward for action a is μₐ + 1{W = a}(Y − μₐ)/eₐ. Binary scores subtract the control reward. BLP uses reorthogonalized QR and HC1 or cluster CR1 covariance. RATE integrates the top-u score mean minus the overall mean against 1 (AUTOC) or u (Qini). Tied priorities enter fractionally. Influence SEs account for estimating ranks.
* **Policy.** Maximize summed DR rewards over all distinct observed axis-aligned cuts up to depth d. Subtract rewards from the row maximum to obtain nonnegative regret. Prune a branch when a child exhausts the incumbent budget. Paired action lanes permit vectorization. Exact search remains combinatorial in depth and distinct cuts.

Identification requires overlap and appropriate causal assumptions. A CLATE interpretation also needs instrument validity, relevance and monotonicity. The solver rejects singular moments but supplies no weak-instrument diagnostic. Survival analysis assumes conditionally independent censoring. Quantile SEs are unavailable. Treatment effect estimates need independent validation before use in decisions.

## Kernel benchmark

[Measured results and versions](benchmarks/results.json) on an Apple M5 Max. Each implementation solves 32,768 local Robinson ratios over 32 rows apiece from cached residual products. The workload resamples 60 real observations without replacement within each neighborhood. Lengths are encoded in tenths for exact binary arithmetic. Each median uses nine in-process runs after three warmups. Compilation, startup, input preparation and output checks are excluded.

| Implementation | Median (µs) | Time / Rust |
|---|---:|---:|
| Rust | 189.125 | 1.00 |
| Clang -O3 | 283.000 | 1.50 |
| Python / NumPy | 1,284.500 | 6.79 |

All output vectors match bit for bit, with sum 1,213,010.5625. SciPy least squares independently checks the first 32 solves. The benchmark measures a cache-resident reduction. It does not establish end-to-end training speed, large-sample memory use or superiority to other forest implementations.

# Codebase ledger

## Verified 2026-12-30

| Module | Responsibility and invariants |
|---|---|
| `grf-core/src/lib.rs` | Borrowed finite column-major matrices |
| `forest.rs` | Seeded cluster sampling, vector CART, disjoint estimation leaves, empty-child pruning, thread-count reproducibility |
| `model.rs` | OOB nuisance means, residual products, local moment solves, weighted quantiles and cluster IJ. Identical treatment and instrument columns reuse the nuisance fit. |
| `stats.rs` | DR contrasts, QR projection with HC1/CR1, fractional ties and rank influence functions |
| `policy.rs` | Action rewards, presorted exact search, nonnegative regret bounds and parallel root cuts |
| `ffi.rs`, `bindings/`, `grf-cli/src/main.rs` | Common operation and column contract, borrowed inputs, mapped binary files |
| `grf-cli/src/bin/kernel.rs`, `benchmarks/` | In-process timers, C and NumPy vector parity, SciPy least squares and integration checks |

Local receipt from `scripts/verify.sh` on Apple M5 Max, macOS arm64. Formatting and strict Clippy passed. All 12 release tests passed, including an explicit cluster covariance calculation, censoring augmentation, unidentified IV rejection and exhaustive policy comparisons. R, Python and CLI produced identical causal estimates and SEs on `datasets::ToothGrowth`. The Python checks also recovered known algebraic contrasts, compared BLP with SciPy, and checked both RATE derivatives by perturbing observation weights. The [timing receipt](../benchmarks/results.json) records all samples, environment and output hashes. Hosted workflow count was zero.

## Limits recorded 2026-12-30

Raw IJ has finite-forest Monte Carlo noise. Cluster inclusion scans cost O(trees × sampled clusters) per scalar SE. Automatic nuisance estimation covers short causal and IV inputs. Survival curves, multi-arm propensities and DR nuisance predictions are caller inputs. No incumbent implementation equivalence, weak-IV coverage or full-scale performance claim has been verified.

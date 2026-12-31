"""Independent estimator identities and timed local moment reductions."""
import ctypes as ct
import hashlib
from datetime import datetime, timezone
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy import integrate, linalg

sys.path.insert(0, "bindings")
from grf import run

target = Path("target")
source = target / "trial.bin"
x, y, w = np.fromfile(source).reshape(3, -1)
n = len(x)
query = np.unique(x)[:, None]
one = np.ones(n)
e = one * w.mean()
m = one * y.mean()


def matrix(*cols):
    return np.asfortranarray(np.column_stack(cols))


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def estimators():
    def fit(op, *data, **kw):
        return run(op, matrix(x, *data), 1, query, trees=128, **kw)

    pred = fit(1, y, w, se=True)
    np.testing.assert_array_equal(pred.T.ravel(), np.fromfile(target / "r.bin"))
    query.tofile(target / "query.bin")
    cli = command("target/release/grf", "1", str(n), "1", "0", "128", "1",
                  "0", "1", "5", "6", str(source), "target/query.bin")
    np.testing.assert_array_equal(pred.T.ravel(), np.fromstring(cli, sep=" "))
    base = fit(1, y, w, m, e, se=True)
    np.testing.assert_array_equal(fit(2, y, w, m, e, w, e, se=True), base)
    np.testing.assert_array_equal(fit(2, y, w, w, se=True), pred)
    np.testing.assert_array_equal(fit(5, y, w, m, e, one, one, y, one*0, se=True), base)
    # Re-express the outcome as the observed-event part plus an imputed tail.
    uncensored = (y <= np.median(y)).astype(float)
    np.testing.assert_array_equal(
        fit(5, np.minimum(y, np.median(y)), w, m, e, uncensored, one, y, one*0), base[:, :1])
    np.testing.assert_allclose(fit(1, m + (w-e)*x.mean(), w, m, e).ravel(), x.mean(),
                               atol=1e-12)
    arm = np.searchsorted(query.ravel(), x)
    p = one / 3
    design = np.column_stack([arm == j for j in (1, 2)]) - 1/3
    slopes = np.diff(query.ravel())
    multi = run(4, matrix(w, design @ slopes, arm, one*0, p, p), 1, trees=128)
    np.testing.assert_allclose(multi, np.tile(slopes, (n, 1)))
    med = fit(3, y, arg=.5)
    assert np.isin(med, y).all()
    np.testing.assert_array_equal(fit(3, x, arg=.5), query)
    mu0, mu1 = one*y[w == 0].mean(), one*y[w == 1].mean()
    scores = run(9, matrix(y, w, e, mu0, mu1), 1).ravel()
    rewards = run(10, matrix(y, w, mu0, mu1, 1-e, e), 1)
    np.testing.assert_allclose(rewards[:, 1]-rewards[:, 0], scores)
    chosen = run(6, matrix(x, rewards), 1, query, arg=2)
    expected = [np.argmax(rewards[x == v].sum(axis=0)) for v in query.ravel()]
    np.testing.assert_array_equal(chosen.ravel(), expected)
    design = matrix(one, x)
    beta = linalg.lstsq(design, scores)[0]
    influence = linalg.pinv(design) * (scores-design @ beta)
    sums = np.array([influence[:, x == v].sum(axis=1) for v in query.ravel()])
    se = np.sqrt((sums*sums).sum(axis=0)*3/2*(n-1)/(n-2))
    np.testing.assert_allclose(run(7, matrix(design, scores, arm), 2, clustered=True),
                               matrix(beta, se), atol=1e-12)
    # Numerical integration of TOC with fractional inclusion inside dose ties.
    def rate(weights):
        mass = np.array([weights[x == v].sum() for v in query.ravel()[::-1]])
        values = np.array([weights[x == v] @ scores[x == v] for v in query.ravel()[::-1]])
        ranks = np.r_[0, mass.cumsum()/mass.sum()]
        totals = np.r_[0, values.cumsum()/mass.sum()]
        def toc(t):
            return np.interp(t, ranks, totals)/t - totals[-1]
        return np.array([integrate.quad(lambda u: u**j*toc(u), 0, 1,
                                        points=ranks[1:-1])[0] for j in (0, 1)])
    delta = np.eye(n)*1e-4
    deriv = np.array([(rate(one+h)-rate(one-h))/2e-4 for h in delta])
    expected = np.stack([rate(one), linalg.norm(deriv, axis=0)*np.sqrt(n/(n-1))], axis=1)
    np.testing.assert_allclose(run(8, matrix(x, scores), 1).ravel(), expected.ravel(),
                               rtol=1e-8, atol=1e-9)


def benchmark():
    count, width = 32768, 32
    # Use exact integer tenths and dyadic assignment residuals for bitwise parity.
    outcome = np.rint(10*y)
    residual = outcome - np.median(outcome)
    cache = np.column_stack(((w-e)*residual, (w-e)**2))
    rows = np.random.default_rng(2026).random((count, n)).argsort(axis=1)[:, :width].copy()
    data = target / "kernel.bin"
    with data.open("wb") as f:
        cache.tofile(f)
        rows.astype(np.uint64).tofile(f)
    rust = command("target/release/kernel", str(n), str(width), str(data), "target/rust.bin")
    times = {"rust": [int(line.split()[0]) for line in rust.splitlines()]}
    answers = {"rust": np.fromfile(target / "rust.bin")}
    c = ct.CDLL(str((target / "reference.so").resolve())).solve
    c.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p]
    c.restype = ct.c_uint64
    out = np.empty(count)
    args = (cache.ctypes.data, rows.ctypes.data, count, width, out.ctypes.data)
    def numpy_solve():
        a = cache[:, 0][rows].sum(axis=1)
        b = cache[:, 1][rows].sum(axis=1)
        np.divide(a, b, out=out)
    for name, fn in [("clang", lambda: c(*args)), ("numpy", numpy_solve)]:
        times[name] = []
        for rep in range(12):
            start = perf_counter_ns()
            internal = fn()
            elapsed = perf_counter_ns() - start if internal is None else internal
            if rep >= 3:
                times[name].append(elapsed)
            np.testing.assert_array_equal(out, answers["rust"])
        answers[name] = out.copy()
    for i in range(32):
        r = rows[i]
        np.testing.assert_allclose(linalg.lstsq((w-e)[r, None], residual[r])[0][0],
                                   out[i], atol=1e-12)
    digest = {k: hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
              for k, v in answers.items()}
    assert len(set(digest.values())) == 1
    assert all(len(t) == 9 for t in times.values())
    assert all(float(line.split()[1]) == out.sum() for line in rust.splitlines())
    medians = {k: statistics.median(v) for k, v in times.items()}
    meta = dict(measured_utc=datetime.now(timezone.utc).isoformat(), dataset="R datasets::ToothGrowth", observations=n, seed=2026,
                kernel="indexed local Robinson moment ratios", neighborhoods=count,
                width=width, warmups=3, samples_ns=times, median_ns=medians,
                speedup_vs={k: v/medians["rust"] for k, v in medians.items() if k != "rust"},
                sums={k: float(v.sum()) for k, v in answers.items()}, sha256=digest,
                host=platform.platform(), cpu=command("sysctl", "-n", "machdep.cpu.brand_string")
                if sys.platform == "darwin" else platform.processor() or platform.machine(),
                rustc=command("rustc", "-V"), clang=command("clang", "--version").splitlines()[0],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                r=command("Rscript", "--version").splitlines()[0])
    Path("benchmarks/results.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(medians, meta["speedup_vs"], meta["sums"])


if __name__ == "__main__":
    estimators()
    benchmark()

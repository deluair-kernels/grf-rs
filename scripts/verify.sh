#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
if [[ -x target/r/bin/Rscript ]]; then export PATH="$PATH:$PWD/target/r/bin"; fi
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print -quit | grep -q .; then
    echo "hosted workflows prohibited" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE)$'; then
    echo "runner artifacts tracked" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked
scripts/build-r.sh
Rscript --vanilla benchmarks/check.R
clang -O3 -shared -fPIC benchmarks/reference.c -o target/reference.so
uv run --no-project --with numpy==2.6.0 --with scipy==1.18.1 python benchmarks/check.py

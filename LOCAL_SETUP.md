# Local setup — from the tarball to a running repo

You downloaded one tarball from the hadoop machine:

- `voxzip-code.tar.gz` (~350 KB) — all VoxZip code (this goes to GitHub)

VoxZip uses only the public API of `transformers 4.57.2` (it inherits from
`Qwen3OmniMoe*` classes and rewrites the attention layer), so there is **no
patched fork** — the upstream wheel works.

## Step 1 — unpack

```bash
mkdir VoxZip-ACMMM2026 && cd VoxZip-ACMMM2026
tar xzf ../voxzip-code.tar.gz --strip-components=1
```

## Step 2 — install dependencies

```bash
conda create -n voxzip python=3.10 -y
conda activate voxzip
pip install -r requirements.txt     # includes transformers==4.57.2
```

## Step 3 — push to GitHub

A `.gitignore` is included that ignores `results/`, `__pycache__/`, and `*.pyc`:

```bash
git init
git add .
git commit -m "VoxZip: Semantic-Anchored Temporal KV Cache Compression (ACM MM 2026)"
git branch -M main
git remote add origin git@github.com:<you>/VoxZip-ACMMM2026.git
git push -u origin main
```

## Step 4 — run

See `README.md` for data/weights download and `scripts/` for the per-benchmark
run commands.

# Releasing Toile

## Build

`.github/workflows/release.yml` (Windows x64):
- **Tag push** `v*` -> builds the zip and creates a **draft pre-release** with it; review and publish on GitHub.
- **Run workflow** (manual) -> the zip as a workflow artifact only.

Steps: maturin builds the `tailor_rs` wheel (abi3, Python >= 3.11), then `scripts/package_windows.ps1` assembles
`dist/Toile-<version>-windows-x64.zip`:

```
Toile.bat                 launcher (opens http://127.0.0.1:8770/, PORT overrides)
runtime/                  embeddable CPython 3.11 + site-packages (tailor_rs, numpy, fastapi, uvicorn)
python/toile/             the server
web/                      the UI
tests/fixtures/patterns, tests/fixtures/garments   presets the server reads at runtime
data/garments, data/decals                         JSON garments and decal images
docs/, README.md, GARMENTS.md, LICENSE, NOTICE
```

Local build (same script):

```
.venv\Scripts\python.exe -m maturin build --release -m crates\tailor-py\Cargo.toml -o build\wheels
powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -Version 0.1.0-dev -Python .venv\Scripts\python.exe
```

Checklist per release: bump `version` in `Cargo.toml` (`[workspace.package]`) and `crates/tailor-py/pyproject.toml`
to the tag's version, commit, `git tag vX.Y.Z`, `git push origin vX.Y.Z`.

## Known limits

- **somax-char runtime dependency.** The app reads characters from a somax-char checkout (`jobs/`), plus its BVH loader
  (`scripts/anim_bvh.py`) and clips (`data/anims/*.bvh`). Documented as a requirement in the README.
- **Repo weight.** `tests/fixtures/sim/*.bin` = ~12.5 MB of test data (fine as is; Git LFS is an option).
- **Rename leftovers (on purpose):** crates `tailor-*`, Python module `tailor_rs`, wheel `tailor-rs`, localStorage key
  `tailor-theme`, the "tailor" tab. Internal; not shown to users except the tab name, which is the function.
- **CI.** No test workflow yet (`cargo test --workspace`; `tests/gpu_drape.rs` needs a GPU, so skip it on hosted runners).
- **Other platforms.** Windows only for now; Linux/macOS need a launcher and a Python runtime (e.g. python-build-standalone).

# Toile

Sew clothes for 3D characters: draft the pattern, drape it, animate it, export it to Blender.

<img src="docs/screenshot.png" alt="Toile: the dressed character, the sewing pattern and the settings" width="800">

A local web app that fits parametric sewing patterns to a character made with
[somax-char](https://github.com/staross333/somax-char), simulates the cloth, and turns the result into a
low-poly, skinned and textured game mesh. A *toile* is the test version of a garment, made in cheap muslin before the real one.

**Pre-release:** expect rough edges.

## Requirements

- Windows 10 or 11 (x64)
- [somax-char](https://github.com/staross333/somax-char) with at least one fitted character. Toile reads its characters
  and animations from there and has none of its own.
- [Blender](https://www.blender.org), to bake textures and export
- A GPU is optional: the simulation uses it when there is one, else the CPU

## Install

1. Install somax-char and fit a character with it. For animations, also run its `scripts\fetch_anims.py`.
2. Download `Toile-<version>-windows-x64.zip` from the
   [Releases](https://github.com/staross333/tailor-rs/releases) page and unzip it. Python is included.
3. Run `Toile.bat`. The app opens at http://127.0.0.1:8770 (set `PORT` to use another port).

Toile finds somax-char by itself when the two folders are next to each other. Otherwise, paste the path of the
somax-char folder under the body list and click **Set**.

## Usage

The tabs follow the order of the work:

1. **Tailor:** pick a body and click **Load body**, add garments with **+**, adjust their sizes or edit the shapes in the
   pattern view, then click **Simulate** to sew and drape them.
2. **Animate:** pick a clip and click **Record cloth** to simulate the clothes on the moving character.
3. **Retopo:** build the low-poly game mesh, then skin it to the body.
4. **Material:** pick colours and fabrics, click pieces to fill them, add decals, then **Bake textures**.
5. **Export:** write a `.blend` with the clothes, the body, the skeleton and the animation.

Save your work under **Projects** in the Tailor tab. Once a project is open, changes are saved automatically.

Included garments: T-shirt, blouse, men's shirt, trousers, A-line skirt, pleated skirt, socks, leggings, sports bra,
open-back dress and shell top.

To add your own:

- **Garments:** a JSON file in `data/garments`, see [GARMENTS.md](GARMENTS.md)
- **Decals:** a PNG, JPG or WebP image in `data/decals`

## Build from source

You need Python 3.11, [Rust](https://rustup.rs) and the Visual Studio C++ build tools.

```bat
git clone https://github.com/staross333/tailor-rs.git
cd tailor-rs
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install maturin numpy fastapi "uvicorn[standard]"
.venv\Scripts\python.exe -m maturin develop --release -m crates\tailor-py\Cargo.toml
run_app.bat
```

Run the tests with `cargo test --workspace --release`.

- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): code layout, solver, server API
- [RELEASING.md](RELEASING.md): how to build the release zip

## Licence

Apache-2.0, see [LICENSE](LICENSE). Third-party work is listed in [NOTICE](NOTICE).

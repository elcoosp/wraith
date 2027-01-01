<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/elcoosp/wraith@main/docs/logo.png" alt="Wraith Logo" width="300"/>
  <p>
    <strong>A PNG-to-SVG tracer that fits sub-pixel Bézier geometry and gradients — 1.6–3.5× lower reconstruction error than vtracer on the 512² benchmark fixtures.</strong><br/>
    Wraith converts raster PNGs into small, clean, optimised SVG in memory: a geometric colour engine for logos, icons and illustrations, plus a black-and-white threshold mode. It ships as one CLI binary with prebuilt releases for macOS, Linux and Windows, and exposes the same pipeline as a Rust library.
  </p>
  <p>
    <a href="https://github.com/elcoosp/wraith/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/elcoosp/wraith/ci.yml?style=flat-square&label=ci" alt="CI status"/></a>
    <a href="https://github.com/elcoosp/wraith/releases"><img src="https://img.shields.io/github/v/release/elcoosp/wraith?style=flat-square&label=release" alt="Latest release"/></a>
    <a href="LICENSE-MIT"><img src="https://img.shields.io/github/license/elcoosp/wraith?style=flat-square" alt="License"/></a>
    <img src="https://img.shields.io/badge/rust-1.90%2B-orange?style=flat-square&logo=rust" alt="Rust 1.90+"/>
    <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-blue?style=flat-square" alt="Platforms"/>
  </p>
  <p>
    <a href="#quickstart">Quickstart</a> •
    <a href="#installation">Installation</a> •
    <a href="#features">Features</a> •
    <a href="#usage">Usage</a> •
    <a href="#benchmarks">Benchmarks</a>
  </p>
</div>

## Quickstart

Grab the prebuilt binary (macOS Apple Silicon shown; other platforms in [Installation](#installation)) and trace a PNG:

```bash
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-aarch64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin
wraith -m color docs/logo.png -o logo.svg --stats
```

```text
✓ 1/1 converted in 357.2ms
  ✓ docs/logo.png  424141 → 222658 B  (-47.5%)  355.8ms [decode 4.92ms, preprocess 0.00ms, palette 81.44ms, trace 185.58ms, serialize 31.71ms, minify 52.18ms, paths 1994, palette 6]
```

Without `-m color`, `wraith` runs in black-and-white mode (the default), which thresholds art on a white background and never traces the white background itself.

## Features

- **Sub-pixel geometric colour engine**: recovers anti-aliased coverage from the raster, places boundaries at sub-pixel precision, fits error-bounded Bézier curves and composes layers with trapping underlays. On the benchmark fixtures it cuts 1× RMSE by 1.6–3.5× against vtracer 0.6.5 and produces 3.0–4.4× smaller SVGs on four of five fixtures ([Benchmarks](#benchmarks)).
- **Linear and radial gradient fitting**: palette bands whose colour varies smoothly are merged into `<linearGradient>` / `<radialGradient>` regions instead of hundreds of flat bands; the roadmap's 512² gradient fixture fits as one linear gradient, one radial gradient and 19 paths at 18.8 kB, where flat banding takes 1,575 paths and 226 kB ([docs/multicolor-roadmap.md](docs/multicolor-roadmap.md)).
- **Primitives**: circles, ellipses and rounded rectangles detected on fitted rings are emitted as `<circle>`, `<ellipse>` and `<rect rx>` — roughly 40 bytes instead of 150–400 for Bézier paths.
- **Alpha-first backgrounds**: `--background alpha` treats the PNG alpha channel as authoritative; `--background #RRGGBB` flood-removes border-connected colour backgrounds (replacing 0.1.x `--strip-white`).
- **Built-in serialisation and minification**: a canonical serializer hoists shared fills onto one `<g>`, drops empty paths and controls coordinate precision (`-p 1-8`); the OXVG optimiser runs after it (`--minify default|safe|off`).
- **Rayon-parallel batches**: `wraith dir/ -o out/` converts every PNG across all cores and reports results in input order.
- **Single binary, no runtime**: the release build uses fat LTO, one codegen unit, `panic = "abort"` and stripped symbols; prebuilt binaries cover macOS (arm64, x86_64), Linux (x86_64 glibc, x86_64 musl, arm64) and Windows x86_64.

## How it works

```mermaid
flowchart LR
  PNG["PNG bytes"] --> DEC["decode"]
  DEC --> PRE["preprocess"]
  PRE --> BW["BlackWhite mode"]
  PRE --> COL["Color mode — geometric engine"]
  BW --> VTR["vtracer threshold"]
  COL --> PIP["palette → model → gradients → layers → contour → fit → refine → primitives"]
  VTR --> SER["canonical serialize"]
  PIP --> SER
  SER --> MIN["OXVG minify"]
  MIN --> SVG["SVG"]
```

The workspace has three crates: `wraith-core` (library pipeline, `palette → model → gradients → layers → contour → fit → refine → primitives → write`), `wraith` (CLI: clap arguments, engine dispatch, rayon batch, reports) and `wraith-eval` (ground-truth harness that rasterises SVG fixtures with resvg and scores RMSE, bad-pixel share, ΔE, SSIM, bytes and stage time).

## Installation

### Prebuilt binaries

Each [GitHub Release](https://github.com/elcoosp/wraith/releases) publishes one archive per target, each with a matching `.sha256` file:

| Platform | Asset |
| --- | --- |
| macOS Apple Silicon | `wraith-aarch64-apple-darwin.tar.gz` |
| macOS Intel | `wraith-x86_64-apple-darwin.tar.gz` |
| Linux x86_64 (glibc) | `wraith-x86_64-unknown-linux-gnu.tar.gz` |
| Linux x86_64 (static musl) | `wraith-x86_64-unknown-linux-musl.tar.gz` |
| Linux arm64 (glibc) | `wraith-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x86_64 | `wraith-x86_64-pc-windows-msvc.zip` |

```bash
mkdir -p ~/.local/bin

# macOS (Apple Silicon)
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-aarch64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin

# macOS (Intel)
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-x86_64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin

# Linux x86_64 (glibc)
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C ~/.local/bin

# Linux x86_64 (static musl)
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-x86_64-unknown-linux-musl.tar.gz | tar -xz -C ~/.local/bin

# Linux arm64 (glibc)
curl -sSfL https://github.com/elcoosp/wraith/releases/latest/download/wraith-aarch64-unknown-linux-gnu.tar.gz | tar -xz -C ~/.local/bin
```

On Windows, download `wraith-x86_64-pc-windows-msvc.zip` from the [latest release](https://github.com/elcoosp/wraith/releases/latest) and put `wraith.exe` on your `PATH`.

To verify a download, fetch the archive and its checksum under the names GitHub serves, then check:

```bash
curl -sSfLO https://github.com/elcoosp/wraith/releases/latest/download/wraith-aarch64-apple-darwin.tar.gz
curl -sSfLO https://github.com/elcoosp/wraith/releases/latest/download/wraith-aarch64-apple-darwin.sha256
sha256sum -c wraith-aarch64-apple-darwin.sha256   # shasum -a 256 -c … on macOS
```

### From source

Requires Rust 1.90+ (edition 2024). The crates are not published on crates.io, so install from a checkout:

```bash
cargo install --path crates/wraith
```

## Usage

```bash
wraith logo.png                       # black-and-white → logo.svg next to it
wraith -m color logo.png              # geometric colour trace
wraith --color --preset icon icon.png # icon-tuned knobs
wraith -m color --engine legacy a.png # byte-compatible 0.1.x vtracer output
wraith --background alpha a.png       # alpha channel is authoritative
wraith --background '#fafafa' a.png   # flood-remove a colour background
wraith logo.png -o out.svg            # explicit output
wraith assets/*.png -o dist/          # batch into a directory (parallel)
cat logo.png | wraith -o -            # stdin → stdout
wraith dir/ --stats                   # recursive scan, per-stage timings
wraith dir/ --json -o out/            # machine-readable stats on stderr
wraith completions bash >> ~/.bashrc
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `-m, --mode <bw\|color>`, `--color` | `bw` | Threshold to black/white, or trace colour regions |
| `--engine <geometric\|legacy>` | `geometric` | Colour engine (`legacy` = vtracer 0.1.x behaviour) |
| `--preset <logo\|icon\|illustration\|cel-art>` | `logo` | Content-tuned knob layer; explicit flags win |
| `--colors <auto\|1-64>` | `auto` | Geometric palette cap |
| `--tolerance <px>` | `0.3` | Curve-fit error bound |
| `--corner-angle <deg>` | `40` | Minimum turn recognised as a corner |
| `--trap <px>` | `1` | Trapping underlay width (`0` disables) |
| `--no-edge-bands` | off | Disable midtone bridge bands on wide anti-aliased transitions |
| `--gradients <off\|linear\|linear-radial>` | `linear-radial` | Gradient detection and fitting |
| `--background <none\|alpha\|#RRGGBB>` | `none` | Background removal policy |
| `--minify <default\|safe\|off>` | `default` | OXVG job set |
| `-p, --precision <1-8>` | `2` | Decimal digits kept for path coordinates |
| `-j, --jobs <N>` | all cores | Parallel conversions for batch input |
| `--stats` / `--json` | off | Byte counts, stage timings, palette size, path count on **stderr** |
| `-q, --quiet` | off | Suppress the summary; failures are always printed |

`wraith --help` lists every flag, including the geometric engine's field/smoothing knobs and the legacy engine's `--color-precision`, `--layer-difference`, `--hierarchy` and `-Q/--quality`.

> [!IMPORTANT]
> Exit codes: `0` success · `1` conversion failure · `2` usage error.

### Library

```rust
use wraith_core::{convert, Mode, Settings};

let png = std::fs::read("input.png")?;
let settings = Settings {
    mode: Mode::Color,
    ..Settings::new()
};
let out = convert(&png, &settings)?;
std::fs::write("output.svg", out.svg)?;
println!("{} paths, palette {}", out.stats.path_count, out.stats.palette_size);
```

### Evaluation harness

`wraith-eval` rasterises ground-truth SVG fixtures with resvg, runs every engine, and scores RMSE (1×/4×), the share of large-error pixels, mean ΔE (Oklab), SSIM, bytes and per-stage time:

```bash
cargo run --release -p wraith-eval --bin wraith-eval -- run
cargo run --release -p wraith-eval --bin wraith-eval -- check docs/baseline.json
```

`check` compares against the committed [docs/baseline.json](docs/baseline.json) and exits non-zero on a >5% RMSE or byte regression.

## Benchmarks

Measured on an Apple M4, 32 GB RAM, macOS 26.6.2, with the v0.3.2 release build (`lto = "fat"`, `codegen-units = 1`, stripped). Fixtures are the five 512×512 PNGs generated by `wraith-eval` (`… run --out DIR`); the reference raster is the rasterised ground-truth SVG. Times are best-of-seven interleaved CLI invocations (process start-up included); error is RMSE against the reference RGB render at 1× (resvg 0.51.0), lower is better.

| Fixture | Wraith ms | vtracer ms | Wraith bytes | vtracer bytes | Wraith RMSE | vtracer RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat_logo` | 41.1 | 26.3 | 3,137 | 9,727 | 4.39 | 9.54 |
| `gradient_logo` | 56.6 | 21.7 | 14,197 | 3,542 | 5.03 | 17.71 |
| `illustration` | 33.2 | 25.4 | 4,003 | 11,894 | 3.25 | 5.33 |
| `transparent_logo` | 34.3 | 15.8 | 1,424 | 6,321 | 5.64 | 13.36 |
| `icons` | 46.5 | 17.5 | 1,558 | 5,336 | 2.27 | 5.91 |

"Wraith" is `wraith -m color` (geometric engine, gradients on, OXVG minify on); "vtracer" is the `vtracer` 0.6.5 CLI with its defaults (`vtracer --input IN --output OUT`, no minification). Wraith is 1.3–2.6× slower here, but traces with 1.6–3.5× lower error; its SVGs are smaller on four fixtures and larger on `gradient_logo`, where it spends bytes fitting the gradient that vtracer approximates with flat bands.

Reproduce the quality table in-process with `cargo run --release -p wraith-eval --bin wraith-eval -- run`; it also includes the `legacy_balanced`, `legacy_quality` and `geometric_nograd` configurations. On the same harness, `wraith-eval check docs/baseline.json` gates regressions.

> [!TIP]
> Add `--stats` to any CLI run to get the same per-stage breakdown the harness times: `decode`, `preprocess`, `palette`, `trace`, `serialize`, `minify`.

## Compared to alternatives

| Tool | Colour | Gradients | Speed on fixtures | Where it wins |
| --- | --- | --- | --- | --- |
| wraith 0.3.1 | geometric colour + B/W | linear + radial | 55–257 ms per 512² fixture | lower reconstruction error and smaller files; Rust library + CLI |
| [vtracer](https://github.com/visioncortex/vtracer) 0.6.5 | colour + B/W | no | 22–33 ms per 512² fixture | fastest by 2–10× on these fixtures; mature standalone tracer |
| [potrace](https://potrace.sourceforge.net) 1.16 | 1-bit B/W only | n/a | not measured | pure black-and-white line art |

Wraith embeds vtracer for its black-and-white mode and for the `--engine legacy` colour path, so vtracer is the direct baseline. If raw throughput matters more than fidelity, vtracer's defaults are the faster choice; if output size and accuracy matter, wraith's geometric engine wins on these fixtures.

## Status and support

> [!NOTE]
> **Status: pre-1.0 (v0.3.2).** The CLI and the `wraith-core` API may change between minor versions. `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo test --workspace --locked` pass locally; CI runs fmt, clippy, tests, benches and a 100% line-coverage gate, and the coverage job currently fails on `main`. Releases are cut from `v*` tags and publish the six targets listed above.

- **Platforms:** prebuilt binaries for macOS arm64/x86_64, Linux x86_64 (glibc and static musl) and arm64, Windows x86_64. Source builds need Rust 1.90+ (edition 2024).
- **Known limits:** the geometric engine is slower than vtracer (see [Benchmarks](#benchmarks)); `--engine legacy` is the compatibility path for 0.1.x output.
- **Issues and questions:** open an issue at [github.com/elcoosp/wraith/issues](https://github.com/elcoosp/wraith/issues).

## Learn more

- [docs/multicolor-roadmap.md](docs/multicolor-roadmap.md) — geometric engine design, fixture measurements and roadmap milestones
- [docs/baseline.json](docs/baseline.json) — checked-in quality and size baseline
- [`crates/wraith-core`](crates/wraith-core) — pipeline library; [`crates/wraith`](crates/wraith) — CLI; [`crates/wraith-eval`](crates/wraith-eval) — evaluation harness

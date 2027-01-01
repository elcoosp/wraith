# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.3.2] — 2027-01-01

### Performance

- Speed up the colour pipeline: integer coordinate sampling, shared gradient fit
  samples, smaller pairwise fit samples, fewer radial Gauss–Newton iterations,
  fast-path interior pixels in the label scatter, block-cached unit lookups for
  edge bands, histogram medians for palette refinement, precomputed Oklab
  tables, and parallel palette/quantisation work. Fixture outputs are unchanged
  except `gradient_logo`, which now resolves one extra gradient region
  (5.03 vs 5.07 RMSE)

## [0.3.1] — 2026-12-31

### Bug Fixes

- *(cli)* Add `--no-edge-bands` flag to disable midtone bridge bands
- *(color)* Skip the silhouette trapping underlay when `trap_px = 0`

## [0.3.0] — 2026-12-30

### Bug Fixes

- *(core)* Prevent trapping bloom and filter low-contrast micro-islands — 01b63d4

- *(core)* Composite semi-transparent fringe pixels over white before vtracer — 51962a4

- *(core)* Clamp runaway Schneider bezier handles on near-parallel tangents — a4e753b

- *(core)* Preserve exact sub-pixel linear alpha on dark anti-aliased fringe — 54d29b0

- *(stats)* Chain stopwatch laps without explicit restarts — e82665d

- *(pipeline)* Lap serialization for the geometric path — f0631fe

- Primitives evidence gates (area/radius/aspect/dominance — mascot 131→1 primitives, regression test added), stray-coverage pruning in layers.rs, bridge width measured on the raw t-field, and a gradient-gate rework (population-representative sampling, per-pixel bin-profile residual, rank-ordering gate) that fixes the chest to Δ1. Proven-good-in-isolation state (primitives+prune+raw-width): all 8 mascots improved (e.g. danger 8.65→7.69, glyip 9.29→8.98). — 90446ce

- *(color)* Balance gradient fit samples and drop pairwise overlap gate — ab2d370

- *(cel-art)* Preserve medium low-poly facets while keeping clean palette — ecece09

- Clippy cast_possible_truncation in trace.rs — d86a27f

- Clippy pedantic - single_char_binding_names in contour.rs, fit.rs, layers.rs (partial) — 97ddb71

- Clippy pedantic - contour.rs cast fixes, fit.rs function renames, contour.rs f64::from fix — 521c160

### Features

- *(fit)* Add corner-proximity damping to ring smoothing — a27b309

- *(layers)* Wire smooth_iterations into contour fitting pipeline — e73dbf0

- *(palette)* Preserve subtle tonal steps in achromatic highlights — b9d8ab1

- *(settings)* Add smooth_iterations setting and const fn helpers — 69d5a97

- *(cli)* Add --smooth flag for contour smoothing — 7d9573a

- *(core)* Add linear-light anti-aliasing fringe decontamination — 524e5b6

- *(core)* Honor explicit corner-angle override in legacy color mode — 9ce12aa

- *(core)* Use weighted Oklab bin centroids, unconditional ghost pruning, and interior median palette refinement — 75acdb0

- *(core)* Add 2-pass edge-preserving bilateral pre-filter for flat/cel-shaded color traces — 06df732

- *(core)* Absorb micro-components, use O(1) per-pixel scatter table, and seal interior holes with silhouette underlay — ce3174d

- *(core)* Add maximal-straight-run detector with sagitta arc test — 9ffb733

- *(core)* Add coverage-field separable blur and near-white fringe absorption — a6443c2

- *(core)* Add quadratic bow sagitta test and maximal straight-run snapping — 7189b39

- *(core)* Add 5x5 local mixture decomposition and binomial coverage-field blur — 5c42a43

- *(core)* Gate bilateral pre-filter behind settings.prefilter — 74edb8b

- *(core)* Add prefilter, field_blur, and local_mixture color settings — 79cce59

- *(cli)* Expose --prefilter, --field-blur, and --no-local-mixture flags — b56e50f

- *(settings)* Add edge_bands toggle for bridge-band emission — 69be6db

- *(contour)* Trace coverage fields at arbitrary iso levels — ec559bf

- *(color)* Emit midtone bridge bands along soft edges — c5ab125

- *(cli)* Expose palette and path counts in stats reports — a6a3fe4

- *(color)* Add Oklab conditional median prefilter and contrast-aware island absorption — da83c52

- *(color)* Paint flat regions with median fills and add constant-t edge bands — dd5e954

- *(cel-art)* Add 2x supersampled tracing, TopInkOverlay, and ink-edge anti-alias cleanup — 91d35d3

- *(cel-art)* Add continuous luminance opening for ink strokes and straight-facet snapping — 8f5529e

- *(cel-art)* Preserve bright facet highlights while absorbing darker enclosed specks — 17f515b

- *(cel-art)* Adaptive ink detection, solid interior ink mask, and hole preservation — 73d744c

- *(cel-art)* Seal interior ink strokes and absorb low-contrast shading blotches — 8b033ae

- *(cel-art)* Integrate tuned preset parameters, ss+gradient guard, and celab benchmark — 254058a

### Miscellaneous

- Update gitignore for generated example output — 4cd88a1

### Other

- *(contour)* Shorten first doc paragraph and modernize test assertions — 6d72297

- *(model)* Shorten first doc comment paragraph — b6cdfbc

- *(refine)* Shorten first doc comment paragraph — 1727edb

- Apply rustfmt to layers.rs and mod.rs — cf60807

- Remove temporary fix script — 544e133

### Performance

- *(color)* Fall back to coarse palette when no gradients are accepted — 17e49f1

### Refactor

- *(gradients)* Use hypot, midpoint, and iterator zip — 26463b0

- *(color)* Derive Eq on non-float region types — 5af75df

- *(primitives)* Use hypot and midpoint for numerical stability — febeada

- *(metrics)* Remove unnecessary numeric casts — 60aa4db

- *(stats)* Mark Stage::as_str const fn and use Self variants — 25599b7

- *(eval)* Use as_chunks::<3> instead of chunks_exact(3) — 5e089a2

- *(palette)* Extract oversegment cap behind named floor — c317eae

### Tests

- *(preprocess)* Remove redundant clone in threshold test — 3486583

- *(color)* Update detect_ring calls with pixel area parameter — 081e352

- Fix radial_ramp_prefers_radial_fit threshold for 3-channel quantization — 2efc8d2

- Add coverage tests for layers.rs supersampled path and mod.rs trace_color paths — 815a3ea

- Add coverage tests for layers.rs supersampled path and mod.rs trace_color paths — 1442e48

- Add coverage tests across core modules — 13b5a47

[0.3.0]: https://github.com/elcoosp/wraith/compare/79f2e85f74a214c5f3f92fab8d8658cf3ec3ca10...13b5a47325f7633edec495c80b308a3a574800ba
<!-- generated by git-cliff -->

## [0.1.0] — 2026-11-02

### Documentation

- Add README with pipeline, usage and benchmark data — d9c59ec

### Features

- Bootstrap wraith workspace with the four-stage pipeline — 7304b50

- *(cli)* Parallel batch CLI with stats, JSON and completions — c3005a7

### Tests

- Reach 100% line and function coverage — 707d2b9

<!-- generated by git-cliff -->

# Nagi Denoise

A blind denoiser for real high-ISO photographs, built to be safe on
linear-light HDR data.

You give it a float32 linear-light RGB image; it gives back the same array,
denoised. Values above 1.0 (specular highlights, light sources, blown skies)
are preserved rather than clipped. Images of any size are handled by tiling
that leaves no visible seams. The pipeline is deterministic: same input, same
output, every time.

It is aimed at the case a general-purpose denoiser handles badly — a 40MP raw
frame developed to linear EXR, where the noise is spatially correlated colour
grain sitting on top of fine structure (hair, fabric, foliage) that must
survive.

**What it is not:** a real-time filter, a general image restorer
(no deblur / super-resolution / JPEG artefact removal), or a detail
*generator*. It removes noise; it does not invent texture.

---

## Install

Requires macOS on Apple Silicon (the environment is pinned to `osx-arm64`) and
[pixi](https://pixi.sh).

```bash
pixi install
pixi run check-env     # torch / MPS sanity check
pixi run test          # unit tests
```

`coremltools` is optional. Without it everything works except
`backend="coreml"`. `huggingface_hub` is optional too — it is only needed to
*download* the weights, and only when they are not already present locally
(see [Where the weights come from](#where-the-weights-come-from)).

## Quick start

```python
import numpy as np
from nagi_denoise import denoise

img = np.load("noisy.npy")            # (H, W, 3) float32, linear-light RGB
out = denoise(img)                    # same shape, same dtype, HDR preserved
out = denoise(img, backend="coreml")  # ~3.6x faster model stage on Apple Silicon
```

That is the whole API for normal use. `denoise()` loads the production
checkpoint by default and caches it, so repeated calls in one process pay the
load cost once.

## Where the weights come from

The checkpoint and the exported Core ML packages are resolved **locally
first**. A download from the Hugging Face Hub
([`uniuyuni/nagi_denoise`](https://huggingface.co/uniuyuni/nagi_denoise)) is
the *last* resort, never the first. One shared chain
(`nagi_denoise/assets.py`) serves both backends, stopping at the first hit:

| # | source | needs the network? |
|---|---|---|
| 1 | an explicit path (`weights=` / `coreml_package=`) — always wins, never falls back | no |
| 2 | `$NAGI_DENOISE_WEIGHTS` / `$NAGI_DENOISE_COREML_PACKAGE` | no |
| 3 | the in-repo copy under `runs/` — the developer / trainer case | no |
| 4 | an already-populated Hugging Face cache (`local_files_only=True`) | no |
| 5 | download from the Hub, logged at INFO with repo id, filename and destination | **yes** |

So if you trained the checkpoint yourself, cloned the repo with its artifacts,
set the env var, or downloaded it once already, nothing is ever fetched.

To pre-fetch deliberately, or to point other tooling at the resolved file:

```python
from nagi_denoise.assets import resolve_weights, resolve_coreml_package

resolve_weights()                              # -> Path to the .pt
resolve_coreml_package()                       # -> Path to the fp16 .mlpackage
resolve_weights(allow_download=False)          # never touches the network
```

**Forbidding the network.** Pass `allow_download=False` to `denoise()` or to
either resolver, or set `NAGI_DENOISE_OFFLINE=1` (also `true`/`yes`/`on`) to
enforce it process-wide; the production CLI has `--offline`. Offline mode
still uses a populated cache — reading a local cache is not a fetch — but it
refuses step 5 and raises `nagi_denoise.assets.AssetNotFoundError` naming
every place it looked and how to supply the file.

`huggingface_hub` is an **optional** dependency (`pip install
'nagi-denoise[hub]'`). It is imported lazily and only if steps 4/5 are
actually reached, so `import nagi_denoise` and steps 1–3 work without it.
Downloads land in the standard HF cache (`$HF_HOME`), never inside this
repository.

## CLI

```bash
# Production pipeline. Reads .exr / .tif, writes .exr / .tif.
pixi run denoise --input noisy.exr --output clean.exr

# Same, through the Core ML backend.
pixi run denoise --input noisy.exr --output clean.exr --backend coreml

# Every Python knob has a flag:
pixi run denoise --input a.exr --output b.exr --input-blend 0.0 --highlight-guard off
```

Installed as the console script `nagi-denoise-pipeline`; `pixi run denoise` is
a shorthand for it. `pixi run denoise -- --help` lists all flags.

There is a second, *model-only* CLI (`nagi-denoise`, `pixi run denoise-model`)
that runs just the network on a single file and also accepts sRGB PNG/JPEG. It
skips the chroma pass, the highlight guard and `input_blend`, so it does **not**
produce production output. Use it for quick model checks only.

## Knobs

All are keyword-only arguments to `denoise()`.

| knob | default | change it when |
|---|---|---|
| `weights` | production checkpoint | you trained your own NagiV2 checkpoint |
| `device` | `"auto"` | you need to pin `"cpu"` / `"mps"` (auto prefers MPS, then CUDA, then CPU) |
| `backend` | `"torch"` | you want speed: `"coreml"` is ~3.6x faster on the model stage. `"torch"` is the reference — all quality numbers below were measured on it |
| `coreml_package` | exported production `.mlpackage` | you exported your own graph (`$NAGI_DENOISE_COREML_PACKAGE` also works) |
| `coreml_compute_units` | `"cpu_and_gpu"` | you want the Neural Engine: `"all"` is ~1.3x faster and correct with the shipped C0 package (ANE-safe export). Production ShadeWave uses `"all"`. Never with older exports such as ft2 — see below |
| `tile` | `768` | you are memory-constrained (smaller tiles, more of them). Must equal the exported tile size when `backend="coreml"` |
| `overlap` | `64` | practically never; 64px of Hann overlap is what makes tiling seamless |
| `chroma_cleanup` | `True` | you want the bare model output, e.g. to measure what the chroma pass contributes |
| `input_blend` | `0.20` | you want a cleaner or grittier result. `0.0` is the cleanest possible output; higher restores apparent detail *and* noise in proportion (measured on the K-5 Ice detail ROI: 0% → HF 0.00242 / chroma-noise 0.00186; 15% → 0.00316 / 0.00294; 30% → 0.00414 / 0.00443) |
| `detail_strength` | `None` | never, on the shipped checkpoint — the confidence gate is closed, so this is inert by design. It is wired up so a future checkpoint that opens the gate activates it automatically |
| `highlight_guard` | `True` | `False` disables it; a float pins an explicit luma threshold. Default is conditional: armed only when the image really contains above-SDR content |
| `highlight_guard_transition` | `0.15` | tuning the guard's blend softness (luma units) |
| `highlight_guard_strength` | `0.85` | tuning how hard the guard blends toward the input above the threshold |
| `batch_size` | `1` | benchmarking non-M1 hardware. On this M1 larger batches are *slower* (b2 273s, b4 1014s, vs b1 237s) |
| `amp_dtype` | `None` | benchmarking. fp16 autocast bought nothing here (247s vs 237s); use `backend="coreml"` for the real speedup |

### Core ML and the Neural Engine (`compute_units="all"`)

`ALL` lets Core ML dispatch to the Apple Neural Engine. The Neural Engine
gets two of this graph's ops wrong, and `scripts/export_coreml_nagi_v2.py`
now rewrites both at export time with identical maths (the "ANE-safe" export,
on by default; `--no-ane-safe` turns it off):

1. LayerNorm's `(x - mu).pow(2)` is miscomputed from the first block on —
   written as `d * d` it is correct.
2. The decoder's 1x1 conv + PixelShuffle, fused on the Neural Engine, drifts on
   extreme (hot-pixel class) inputs — written as reshape + permute it matches
   the GPU.

The shipped C0 package (`runs/phase5_speed/coreml/nagi_v2_l_ft2_t768_fp16.mlpackage`)
is an ANE-safe export. On the Neural Engine it differs from the GPU by at most
0.005–0.023 per pixel on the evaluation tiles (the same size as CPU vs GPU),
reproduces the PyTorch evaluation numbers, and passes the seam and highlight
checks. Speed is about 1.3x the GPU (40MP: 109 s vs 131 s model + pipeline;
through ShadeWave 1.3–1.4x). Production ShadeWave runs it with `"all"`.

Older exports (ft2, or `--no-ane-safe`) are corrupted by the Neural Engine:
peaks 1.25x–4.8x higher than PyTorch on every one of 23 validation tiles
(worst per-pixel error 8.7 on a scene whose true peak is 5.3). Run those only
with `cpu_and_gpu`, which is still the library default because the Hugging
Face copy may be such an older export.

## Measured quality and speed

**Production model: C0** (since 2026-12-16). Same NagiV2-L architecture, 15.43M
parameters; ft2 fine-tuned for 1500 iterations at learning rate 2e-5 on
colour-correlated synthetic noise. File names stay `nagi_v2_l_ft2_*` because the
loaders use them (`runs/nagi_v2_l_ft2/nagi_v2_l_ft2_final.pt` is C0; ft2 is kept in
`runs/ft2_backup_20261216/`).

C0 against ft2 on real tripod-burst pairs (noisy frame vs the mean of the other
31 frames, hot pixels excluded; K-70 and X-T5 at ISO 1600–12800):

| | ft2 | **C0** |
|---|---|---|
| PSNR, K-70 (20 tiles) | 41.30 dB | **42.67 dB** |
| PSNR, K-70 held-out scenes | 44.21 dB | **45.68 dB** |
| PSNR, X-T5 (20 tiles) | 39.00 dB | **42.25 dB** |
| shadows lifted +4 stops, K-70 / X-T5 | 25.56 / 19.23 | **26.95 / 21.68** |
| SIDD Validation | 39.030 dB | 38.982 dB |
| fine 2–8 px pattern, K-70 / X-T5 | **0.607 / 0.628** | 0.557 / 0.518 |

C0 is cleaner in flat areas and darks; ft2 keeps a little more fine
low-contrast pattern (along with more noise). Faint 1–4 px texture that is
buried in the noise of a single frame is not recovered by either (see the
research record in `STATUS.md`).

The figures below were measured on ft2 (v1.0) and are kept for reference.

| benchmark | result |
|---|---|
| SIDD Validation (sRGB PSNR) | **39.030 dB** |
| — NAFNet-w64 teacher, for reference | 40.21 dB, at 116M parameters (7.5x the size) |
| — the retired in-house NagiNR-M | 37.46 dB |

**Structure-vs-noise selectivity**, X-T5 Occi hair ROI — how much more
high-frequency energy is kept on structure than on flat noise:

| pipeline | selectivity | retention on structure |
|---|---|---|
| NagiV2 (this) | **+11.2 pt** | **90.5%** |
| legacy v12 pipeline | +9.8 pt | 82.1% |

More detail retained *and* cleaner — not a trade. (A second mask definition
used by `scripts/phase5_gates.py` reports 20.6 pt for this same comparison.
The two definitions are not interchangeable; never mix numbers across them.)

**HDR highlight retention** ≥ 0.99 on every scene with true HDR content;
1.0000 on X-T5 Room.

**Seams**: across all 8 diagnostic scenes, the worst tile-boundary row is
*less* discontinuous than the top 0.1% of ordinary image rows — i.e. tile
boundaries are indistinguishable from normal image content.

**Speed**, 39.8MP frame, end to end:

| path | time |
|---|---|
| Core ML fp16 / `cpu_and_gpu` | **~83 s** (model 65 s + chroma 7.7 s + I/O ~10 s) (ft2, 2026-08) |
| C0, Core ML fp16 / `all` (Neural Engine) vs `cpu_and_gpu` | 105 s vs 137 s on the X-T5 Hydrangea 40MP frame through ShadeWave (2026-12-16, other load present) |
| pure PyTorch / MPS | ~261 s |

## Requirements the pipeline satisfies

These are hard requirements, verified on the 8 full-resolution diagnostic
scenes, not aspirations:

1. **HDR-safe.** Linear values above 1.0 pass through. The model works in a
   reversible `asinh`-compressed space, so a 10.0 highlight (K-5 Dance) comes
   out at 10.0, and nothing in the pipeline clips.
2. **Seam-free at any resolution.** Tiles are blended with a 2D Hann window
   and the highlight-guard threshold is computed once for the whole image, so
   no per-tile decision can print a boundary into the output.
3. **It never breaks an image.** Non-finite input is sanitised on the way in;
   the output is asserted finite on the way out. There is no adaptive branch
   that can behave differently on two halves of a picture.
4. **Deterministic.** No randomness, no auto-tuning. Same bytes in, same bytes
   out.

## Repo layout

```
nagi_denoise/                 # the package
├── __init__.py               # public API: denoise(), Denoiser, NagiV2, helpers
├── pipeline/denoise.py       # THE entry point: denoise() + the production CLI
├── assets.py                 # weight resolution: local first, Hugging Face Hub last
├── coreml.py                 # optional Core ML backend (lazy coremltools import)
├── infer.py                  # Denoiser: checkpoint load + Hann-window tiled inference
├── cli.py                    # legacy model-only CLI (`nagi-denoise`)
├── models/                   # nagi_v2.py (production), nagi_nr.py (retired)
├── transforms.py             # sRGB<->linear, asinh compress/decompress
├── losses.py                 # NagiV2Loss and friends
├── data.py                   # SIDD loader, augmentation
├── train/                    # trainers
├── bench/                    # SIDD Validation evaluator + vendored NAFNet/SCUNet
└── pipeline/…                # the chroma pass, plus research/diagnostic drivers
configs/                      # training configs (incl. abandoned routes, marked)
scripts/                      # Core ML export/validation, quality gates, supervisors
tests/                        # unit tests (`pixi run test`)
docs/                         # architecture + full research history — see docs/README.md
runs/                         # checkpoints and delivered outputs (see below)
benchmarks/                   # third-party teacher weights (moved out 2026-12-16)
data/                         # SIDD validation .mat (training sets moved out 2026-12-16)
```

`runs/` after the 2026-12-16 cleanup:

| path | what |
|---|---|
| `nagi_v2_l_ft2/nagi_v2_l_ft2_final.pt` | **the production checkpoint = C0** (name kept for the loaders) |
| `phase5_speed/coreml/*.mlpackage` | C0 exported to Core ML (fp16 ANE-safe and fp32, tile 768) |
| `ft2_backup_20261216/` | the previous production model ft2 (checkpoint, its Core ML exports, logs, validation reports) |

The Phase 1 base (`nagi_v2_l`), `final_full/`, `baseline_v12/`, `audit/`,
`benchmarks/` and the training datasets were moved out of the repo in the
2026-12-16 cleanup (`~/nagi_to_delete/`, see `STATUS.md`). The diagnostic
photos formerly in `~/ProjectData/test_photos` no longer exist there (only
RAW/TIFF and `X-T5 Hydrangea.EXR` remain in
`~/ResearchData/ShadeWave/Data used on App/test_photos`), so
`scripts/validate_coreml_nagi_v2.py` and the gate scripts need their paths
updated before they run again.

## Further reading

- `docs/architecture.md` — how the two stages work and why the design is what
  it is.
- `docs/nagi_v2_parameter_audit.md` — every quality-affecting parameter,
  measured across all 8 scenes.
- `docs/README.md` — index of everything in `docs/`, including which files are
  historical.

## Licence

Code and weights are licensed **separately**, because the training data forces
it.

| | licence | commercial use |
|---|---|---|
| source code (this repository) | **Apache-2.0** — `LICENSE` | yes |
| trained model weights, incl. exported Core ML graphs | **CC BY-NC 4.0** — `MODEL_LICENSE` | **no** |

The weights are non-commercial because they are a derived work of the PolyU
Real-World Noisy Images Dataset, which restricts use to non-commercial
purposes, and PolyU supplied 35% of the training mixture. `MODEL_LICENSE`
explains why that dataset could not simply be dropped, and how to retrain
without it if you need commercially usable weights. `MODEL_CARD.md` is the
same story in Hugging Face form — it is what gets published as the Hub repo's
`README.md` (see `scripts/upload_to_hf.py`, which is dry-run by default).

Third-party code vendored under `nagi_denoise/bench/third_party/` (NAFNet, MIT;
SCUNet, Apache-2.0) is attributed in `NOTICE`, with the original licence texts
in `third_party_licenses/`. Those two networks are used only as benchmark
comparators and, in NAFNet's case, as a distillation teacher during training —
neither is part of the inference path.

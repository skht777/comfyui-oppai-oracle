# ComfyUI-OppaiOracle

ComfyUI custom node for [OppaiOracle](https://huggingface.co/Grio43/OppaiOracle),
a multi-label anime image tagger by grio43 (released 2026-05). This node is
a thin port of the reference implementation in the
[HuggingFace Space `app.py`](https://huggingface.co/spaces/Grio43/OppaiOracle).

## Features

- V1 (320×320) and V1.1 (448×448) ONNX variants
- Auto-download from HuggingFace Hub on first run
- Device selection: `Auto` / `CPU` / `CUDA`
  - `Auto` falls back to CPU silently when CUDA session build fails, and
    memoizes the failure so subsequent calls go straight to CPU
  - `CUDA` is strict — raises `RuntimeError` if CUDA EP is unavailable or
    if the constructed session does not actually have CUDA
- Output: tag CSV (sorted by score desc) + dominant rating
- Thread-safe model cache keyed by `(variant, device)`

## Installation

```bash
cd ComfyUI/custom_nodes/
git clone <this repo> comfyui-oppai-oracle
cd comfyui-oppai-oracle
pip install -r requirements.txt
```

`requirements.txt` pins `onnxruntime-gpu==1.23.2`, which requires CUDA 12.x.
For CPU-only environments:

```bash
pip uninstall -y onnxruntime-gpu
pip install onnxruntime
```

If you use ComfyUI's bundled venv (e.g. Stability Matrix), install into that
venv. Restart ComfyUI after installation.

## Models

Models are auto-downloaded on first use to:

```
ComfyUI/models/onnx/oppai_oracle/
├── V1.1_onnx/{model.onnx, vocabulary.json}
└── V1_onnx/{model.onnx, vocabulary.json}
```

Approximately 1 GB per variant. To pre-stage, fetch from
[Grio43/OppaiOracle](https://huggingface.co/Grio43/OppaiOracle) and place
under the path above.

## Node: OppaiOracle Tagger

Category: `OppaiOracle`

### Inputs

| Name | Type | Default | Notes |
|---|---|---|---|
| `image` | IMAGE | — | Standard ComfyUI image tensor (batched) |
| `variant` | choice | `V1.1` | `V1` is faster (320×320); `V1.1` is more accurate (448×448) |
| `threshold` | FLOAT | `0.65` | Matches `app.py` Gradio UI default. PR break-even is ≈0.7596 |
| `exclude_tags` | STRING | `""` | Comma-separated tag names to drop |
| `replace_underscore` | BOOLEAN | `true` | If true, replace `_` with space in the `tags` output (e.g. `long_hair` → `long hair`). Matches WD14-Tagger convention for SD prompt compatibility |
| `device` | choice | `Auto` | See "Device behavior" below |

`device` is the last input so the runtime knob sits at the bottom of the
widget stack.

### Outputs

| Name | Type | Notes |
|---|---|---|
| `tags` | STRING | Comma-separated tags sorted by score descending. Newline-joined across batch. `rating:*` entries are **excluded** here and routed to `rating` instead |
| `rating` | STRING | Dominant rating suffix captured from `rating:(.*)`. For V1/V1.1 this is one of `general`, `sensitive`, `questionable`, `explicit` (Danbooru g/s/q/e tiers, vocab indices 19290–19293), but the exact set depends on the checkpoint. Empty if no `rating:*` clears `threshold` |

## Behavior

### Tag selection

Follows `app.py`:

1. Sort scores descending (`np.argsort(probs)[::-1]`).
2. Break as soon as `score < threshold`.
3. Skip `<PAD>` and `<UNK>` special tokens; skip names in `exclude_tags`.
4. `rating:*` entries are routed only to the `rating` output (captured via
   `rating:(.*)`) and are **not** added to the tag CSV. This diverges from
   `app.py`, which includes `rating:*` in the displayed label dict.

The ONNX model returns sigmoid-applied scores already — no re-sigmoid is
applied. Output dimension is `(1, 19294)`.

### Device behavior

- `Auto`: pick CUDA if `ort.get_available_providers()` reports it and this
  variant has not previously failed CUDA. On CUDA build failure or when the
  constructed session does not actually contain CUDA EP, log to `stderr`,
  fall back to CPU, and remember the failure for next time.
- `CPU`: force CPU only.
- `CUDA`: strict. Missing CUDA EP — at lookup or post-construction — raises
  `RuntimeError`. Cache hits are re-validated against the cached session's
  providers.
- `intra_op_num_threads` is capped at `min(os.cpu_count() or 1, 8)` to
  match `app.py` and avoid oversubscription on large hosts.
- ORT graph optimization tries `ORT_ENABLE_BASIC` then `ORT_DISABLE_ALL`
  (memoized OppaiOracle quirk: `ORT_ENABLE_ALL` raises `NOT_IMPLEMENTED`
  on the bool `padding_mask`'s `MemcpyToHost`).

## Known limitations

- **Transparent PNGs**: ComfyUI `IMAGE` tensors are always RGB float, so
  the RGBA compositing onto pad color `(114,114,114)` and the resulting
  `gray_background` exclusion (inherited from `app.py`) never fire when
  invoked through the node. Full parity would require a MASK input
  (deferred).
- **VRAM**: V1.1 occupies ~1 GB VRAM for the process lifetime. There is no
  unload node — relies on ComfyUI's own model offloading or a fresh
  process restart. Deferred until a real workflow reports OOM.
- **Per-tag thresholds**: the model ships `pr_thresholds.json` with
  per-tag P=R points, but the reference `app.py` does not load or use it,
  and neither does this node. A global threshold suffices for most flows.

## License & attribution

| Component | License | Commercial |
|---|---|---|
| Model weights ([HF](https://huggingface.co/Grio43/OppaiOracle)) | Apache 2.0 | OK |
| Reference `app.py` (HF Space) | Unspecified (typically permissive on HF Spaces) | Check upstream |
| Upstream [`grio43/OppaiOracle` GitHub repo](https://github.com/grio43/OppaiOracle) | **Educational Use Only** | **NOT OK** |
| This custom node | [MIT](LICENSE) | OK |

This node only uses the model weights (Apache 2.0) and re-implements
`app.py`'s logic; it does **not** vendor any code from the GitHub
`grio43/OppaiOracle` repository.

## Credits & references

- Model: [Grio43/OppaiOracle](https://huggingface.co/Grio43/OppaiOracle)
- Reference implementation:
  [HF Space `app.py`](https://huggingface.co/spaces/Grio43/OppaiOracle/blob/main/app.py)
- Inspired by [pythongosssss/ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger)
- Research notes (Japanese): [`context/OppaiOracle_調査メモ_2026-05.md`](context/OppaiOracle_調査メモ_2026-05.md)

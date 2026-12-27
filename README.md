<p align="center">
  <img src="icon.png" alt="GFlava-Quant logo" width="120">
</p>

<h1 align="center">GFlava-Quant</h1>

<p align="center">
  A small local web UI for quantizing ComfyUI diffusion models with
  <a href="https://github.com/silveroxides/convert_to_quant"><code>convert_to_quant</code></a> (<code>ctq</code>).
</p>

<p align="center">
  <em><a href="README.de.md">Diese Seite auf Deutsch lesen</a></em>
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="Platform: Windows" src="https://img.shields.io/badge/platform-Windows-lightgrey">
  <img alt="Python 3" src="https://img.shields.io/badge/python-3.10%2B-blue">
</p>

---

Quantizing diffusion checkpoints for ComfyUI usually means memorizing a pile
of `ctq` CLI flags, remembering which layers each architecture needs kept in
full precision, and manually patching the `.comfy_quant` metadata afterwards
so the file loads without warnings. GFlava-Quant wraps all of that in a
small local web app: pick a model, let it recognize the architecture, click
quantize, watch the log.

It's a small Flask app with plain HTML, CSS and JavaScript (no build step, no
framework, no Node.js) that runs only on `127.0.0.1` — nothing leaves your
machine.

## Features

- **See the result before you start.** A bit grid next to the model picker
  shows how much smaller the file gets (bf16 vs. the chosen format). Once a
  model is selected, the estimate uses the real tensor sizes from the file
  header. It is an estimate from the bit width: protected layers stay larger,
  so the real file lands slightly above it.
- **One-click recommended settings.** "Use recommended settings" picks INT8
  ConvRot plus the layer protection for the detected architecture.
- **Queue.** Add as many models as you like while one is running. Jobs run one
  after another, a waiting job can be removed again, and the queue lives in the
  server, so a reloaded or closed tab loses nothing.
- **Presets.** Save format, layer protection and advanced values under a name
  (`presets.json`). File paths are deliberately not part of a preset.
- **Command preview.** Shows the exact `ctq` command for your current settings
  (cmd or PowerShell quoting) so you can copy it and run it yourself. It is built
  by the same function as the real run.
- **Automatic model architecture detection.** Selecting a model reads just
  its safetensors header (no tensor data, so it's fast even on huge files)
  and matches the tensor names against known architecture signatures. On a
  confident match, a colored pill shows the detected type and the correct
  layer-exclusion preset is applied automatically. Detects Anima, Flux.1,
  Flux.2, SDXL/Illustrious, Qwen-Image 2.1 (single-stream), MOSS-Image
  (Base and SFT), ctq's older
  Qwen (dual-stream), Z-Image (+ Refiner), Wan, HunyuanVideo, Krea2, Boogu,
  Ideogram4, Radiance, NeRF (large/small), Chroma/distilled (large/small),
  MinimaxH3, LTXv2, Gemma4 and Qwen3-VL. Several signatures are verified
  against real model files, not just documentation. No confident match?
  No pill — you pick manually, same as before.
- **Every layer-exclusion preset ctq knows about**, pulled straight from
  your installed `ctq --help-filters`, plus four community regexes for
  architectures ctq doesn't have a built-in flag for (SDXL/Illustrious,
  Flux.1, Qwen-Image 2.1 single-stream, MOSS-Image). The MOSS-Image regex is
  derived from the published tensor names and not yet tested with real
  weights; its quantized file has to be made from a single `.safetensors`
  (the project's `comfyui/export.py` merges the downloaded shards). Available
  both as quick-select chips and in the dropdown — 42 presets in total with ctq 1.5.0.
- **Nine quantization formats**: INT8 ConvRot, INT8 Tensor-wise, INT8
  Block-wise, FP8, INT6 W6A8, W4A8, NVFP4, MXFP8 and INT4 W4A4, with
  format-specific fields (ConvRot group size, block size) and inline
  documentation sourced from ctq's own `--help` output. INT6 W6A8 and INT4
  are not verified by us in ComfyUI images yet (ComfyUI reads both natively).
  For FP8, INT6, W4A8 and INT4 there is an optional **learned rounding** switch
  (drops ctq's `--simple`: much slower, more accurate at low bit widths).
- **Advanced ctq options**: the data type of the unquantized weights
  (`--output-dtype`, bf16 or fp16) and `--fallback`, which quantizes the
  layers that layer protection would leave in bf16 in a second format
  (for example INT8 inside an INT4 model) instead.
- **Safety nets before a job starts**: an existing output file has to be
  confirmed before ctq overwrites it, a too-small target drive is reported
  from the estimated size, and the System check warns when the optimizer
  package `prodigy-plus-schedule-free` is older than 2.0 (ctq's learned
  rounding — INT8 Block-wise, NVFP4, MXFP8 — crashes with it) and updates it
  on request.
- **Automatic `.comfy_quant` marker fix** after INT8 ConvRot/Tensor-wise
  runs, so the output loads in ComfyUI without the `unet unexpected`
  warning.
- **Smart low-memory mode.** Controls ctq's `--low-memory` flag, which
  governs system RAM usage while loading (verified against ctq's installed
  source, not just its `--help` text) — it has nothing to do with VRAM, ctq
  already streams one tensor at a time onto the GPU regardless. "Automatic"
  only enables it when the input file is larger than 50% of currently
  available RAM (ctq's own recommendation); the measured values and
  decision are logged for every run.
- **Back to bf16.** The "Back to bf16" section turns an INT8 (ConvRot or
  plain INT8) model made by ctq, an INT6 "W6A8" model or a W4A8 model (6-
  or 4-bit packed weights with group scales), into a normal bf16, fp16 or fp32 file again,
  for example to merge it with other models. It runs as a job in the same
  queue (log, progress and cancel work as usual) and uses the same formula
  ComfyUI uses to unpack such files, in fp32 without TF32. On the CPU the
  result is bit-identical to ComfyUI's own; on the graphics card (the default,
  CUDA, with an automatic fallback to the CPU when VRAM is short) about 0.1 %
  of the values differ by one bf16 step because the sums run in a different
  order, with no loss of accuracy. The conversion is mostly limited by disk
  speed anyway. It checks every layer itself (quantizing the
  result again must give exactly the same INT8 values), writes the file under
  a temporary name and never overwrites an existing file. Layers that were not
  quantized are copied byte for byte; the small per-layer attention hints
  (`comfy_attention.config`) that quantized ComfyUI models carry are dropped,
  because they are no weights and would trip up merge tools. The rounding of
  the quantization cannot be undone: about 0.9 % deviation from the original
  weights for INT8, about 2–3 % for INT6, clearly more for W4A8. Other quantization formats (INT4
  W4A4, FP8, NVFP4, MXFP8, block-wise INT8) are refused with a
  clear message for now.
- **Persistent, per-job logs.** Every run's full command and output is
  saved to `logs/` and stays there across server restarts, browsable from
  the UI.
- **Live job window** that opens centered (1000×500, draggable and
  resizable) with status and streaming log; progress bar and elapsed time
  sit in the bottom bar. Minimizes to a small status pill so you can keep
  working. Open the log of any queued or finished job from the queue list.
- **Cancel a running job.** Stops `ctq` together with its Python child
  process (otherwise the GPU would keep working) and removes the incomplete
  output file — but only if that file didn't exist before the job started.
- **Configurable model folders, no hardcoding.** Add or remove scanned
  folders from the Settings dropdown using real native Windows folder/file
  dialogs (not a custom in-app browser) — saved to `config.json`, reloaded
  automatically on the next start. On first launch the list is empty and
  Settings opens with a short hint. Includes real-time search across all
  configured folders.
- **Update check and system check.** Shortly after the page opens,
  GFlava-Quant checks whether a newer release of itself exists on GitHub,
  whether `ctq` is installed and up to date (compares against PyPI), and
  whether the optional
  [ComfyUI-INT8-Fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast)
  custom node is installed and current (compares local vs. remote git
  revision). Available updates show up as a notice above the page and a pill
  in the top bar; ctq and INT8-Fast get one-click install/update buttons, a
  new GFlava-Quant version links to its release page. "Check for updates" in
  Settings checks again at any time. The automatic check can be switched
  off there; its result is reused for an hour so reloading the page doesn't
  query GitHub, PyPI and git every time.
- **Dark/light theme, minimal design mode and German/English UI**, all
  persisted in the browser and switched without a page reload. The minimal
  mode drops every gradient and uses a single accent color. The background is
  static (it is only redrawn on load, theme change and resize), so there is no
  motion to switch off for "reduce motion".
- **Fully local, including fonts.** Space Grotesk, IBM Plex Sans and
  JetBrains Mono are bundled under `fonts/` — the page makes no requests to
  the internet. Only the update check (see above) and the install/update
  buttons go online, from the local server.
- **One-click launcher** (`start_server.bat`): finds `python.exe` and
  `quant_server.py` automatically (or lets you pick them via a native file
  dialog), remembers the choice per machine, and offers to install `flask`
  and `convert_to_quant` if either is missing — with a plain-language
  explanation of what each one is for before it asks.

## Requirements

- Windows, with a Python environment that already runs ComfyUI (this was
  built against a ComfyUI portable / `python_embeded` install, but any
  Python 3.10+ environment works).
- [`convert_to_quant`](https://github.com/silveroxides/convert_to_quant)
  (`ctq`) and [`flask`](https://flask.palletsprojects.com/) — both can be
  installed for you by `start_server.bat`, or manually:

  ```powershell
  python.exe -m pip install flask convert_to_quant
  ```

## Quickstart

1. Copy the whole folder (`quant_server.py`, `restore_bf16.py`, `templates/`,
   `static/`, `fonts/`, `icon.png`, `start_server.bat`) into (or next to) your ComfyUI
   Python environment. Since version 1.3 the app consists of several files:
   `quant_server.py` needs the `templates` and `static` folders next to it.
2. Double-click `start_server.bat`. First run: it locates or asks you to
   pick `python.exe`, checks/installs `flask` and `convert_to_quant`, then
   starts the server and opens your browser at `http://127.0.0.1:8877`.
3. Open the gear icon → Settings and add your model folders (native folder
   picker). That's the whole setup.

Prefer to run it by hand?

```powershell
python.exe quant_server.py
```

**Linux / macOS:** run `./start_server.sh` (it uses `venv/bin/python` next to it, or
`python3`; for your ComfyUI environment use
`GFLAVA_PYTHON=~/ComfyUI/venv/bin/python ./start_server.sh`). It offers to install
`flask` and `convert_to_quant`, then starts the server and opens the browser.

## Usage

1. **Select a model** from the searchable dropdown (populated from your
   configured folders) or type a path manually. If the architecture is
   recognized, a colored pill appears and the right layer-exclusion preset
   is pre-selected. The size estimate next to it updates right away. The list can\n   be sorted by name or by modification date, ascending or descending (the choice\n   is remembered in the browser).
2. **Pick a quantization format.** INT8 ConvRot is the default and the only
   format we've personally verified end-to-end in ComfyUI; the others are
   implemented per ctq's own documentation but not independently verified
   by us — check the result in ComfyUI before relying on it.
   With **ctq 1.5.0** or newer there are also the **W4A8** format (4-bit weights,
   about 30 % of the size, can be turned back to bf16), ctq's **ready-made recipes**
   (`--quant-preset`; only those matching the detected model are offered, the rest
   behind a checkbox with a warning, because ctq does not check the match), new
   layer filters, and for learned FP8/INT8 rounding a switch to continue on the CPU
   when the graphics memory is full. With an older ctq these are hidden.
3. **Check the layer-exclusion preset** — auto-selected if detected,
   otherwise pick from the chips or dropdown. Hover/read the hint text for
   ctq's own description of what each preset keeps at full precision.
4. **(Optional) Advanced**: extra raw ctq arguments, and the low-memory
   mode override (Automatic / Always on / Always off).
5. **Start quantization.** A centered job window shows live status and log
   output until the job finishes or errors; it keeps running if you
   minimize it. Start another model while one is running and it joins the
   queue. Use **Cancel** (in the job window, the bottom bar or the queue
   list) to stop a running job or remove a waiting one.
6. **Back to bf16 (optional).** Open the "Back to bf16" section, pick a
   quantized model from the list (or paste its full path), check the output
   name and data type, and start the conversion. bf16 is the default; fp32
   keeps the most precision but doubles the size.

## Configuration

Everything's stored next to `quant_server.py`, created automatically on
first run, and safe to back up or edit by hand:

- `config.json` — model folders, ComfyUI installation path, optional `ctq`
  path override.
- `presets.json` — your saved presets (created when you save the first one).
- `start_server_config.txt` — the `python.exe` / `quant_server.py` paths
  the launcher remembered for this machine. Delete it to re-pick.
- `logs/` — one file per quantization run.

None of these are meant to be shared between machines — each is
regenerated automatically, which is also why they're gitignored here.

## Limitations

- Only one quantization job runs at a time (by design — GPU/RAM
  contention). Further jobs wait in the queue. The queue is kept in memory, so
  restarting the server clears it (finished runs stay in `logs/`).
- Format-level correctness beyond INT8 ConvRot hasn't been independently
  verified against official reference files — always sanity-check output
  in ComfyUI.
- Developed on Windows. Linux and macOS are supported through `start_server.sh`:
  RAM detection uses `psutil` (or `/proc/meminfo` / `vm_stat`), cancelling kills
  the whole process group, `ctq` is also looked up on the `PATH`, and since
  there are no native pickers there, folder and file paths are typed into a prompt
  instead (`~` works). The automated tests in `tests/` run on Windows, Linux
  and macOS via GitHub Actions; the app itself has been used on Windows only, so
  please report problems on the other systems.

## Acknowledgments

GFlava-Quant is a thin UI layer — the real quantization work is done by:

- **[convert_to_quant (ctq)](https://github.com/silveroxides/convert_to_quant)**
  by [silveroxides](https://github.com/silveroxides) — the quantization
  engine this entire tool wraps and calls out to.
- **[ComfyUI-INT8-Fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast)**
  by [BobJohnson24](https://github.com/BobJohnson24) — optional companion
  custom node for fast INT8 inference, integrated into the Settings system
  check.
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** by
  [comfyanonymous](https://github.com/comfyanonymous) — the platform this
  tool produces models for.
- **[Flask](https://flask.palletsprojects.com/)** (Pallets Projects) —
  the local web server.
- **[safetensors](https://github.com/huggingface/safetensors)** (Hugging
  Face) and **[PyTorch](https://pytorch.org/)** — tensor format and
  runtime that `ctq` and the marker-fix step build on.
- **[Space Grotesk](https://github.com/floriankarsten/space-grotesk)**
  (Florian Karsten and The Space Grotesk Project Authors),
  **[IBM Plex Sans](https://github.com/IBM/plex)** (IBM) and
  **[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono)**
  (JetBrains) — the UI typefaces, bundled under the SIL Open Font License
  1.1 (see `fonts/OFL.txt`).

This tool was designed and built collaboratively with
[Claude Code](https://claude.com/claude-code).

## License

MIT — see [LICENSE](LICENSE). This project is not affiliated with
`convert_to_quant`, ComfyUI, or any of the projects it wraps or
integrates with.

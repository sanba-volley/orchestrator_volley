# SanbaVolley Context — Volleyball Action Recognition Pipeline

## Overview

This project analyzes volleyball videos to recognize:

1. **Game state** (no-play / play / service) — using a VideoMAE model
2. **Player actions** (block / defense / serve / set / spike) — using a YOLO model

Both models run in parallel on the same video (BackHome camera angle), orchestrated by a third crate that coordinates execution and produces unified output.

## Repository structure

```
orchestrator_volley/       ← Entry point, orchestrator
volley_core/               ← Shared foundations (data structs, DAG executor, video handler)
touch_classifier/          ← YOLO action recognition (3-thread pipeline)
game_state_classifier/     ← VideoMAE game state classification (3-thread pipeline)
```

### volley_core

Shared types and orchestrator:

- `data.rs` — `BoundingBox`, `FrameDetection`, `Segment`, `Touch`
- `node.rs` — `ClassifierId` enum (`GameState`, `Touch`), `NodeOutput` trait
- `classifier.rs` — `Classifier` (object-safe) + `ClassifierLogic` (user-facing) traits
- `orchestrator.rs` — DAG executor: `validate()` topological sort, `run()` executes in order
- `video.rs` — `VideoView` enum (8 camera angles), `VideoSpec`, `VideoHandler`
- `bag.rs` — `InputBag`: type-erased storage keyed by `ClassifierId`
- `macros.rs` — `register_classifier!` macro

### touch_classifier

YOLO-based action recognition (block / defense / serve / set / spike).

- **Model**: Ultralytics YOLO v8.4.90, exported to ONNX (`batch_action.onnx`), input `[batch, 3, 640, 640]` RGB normalized [0,1]
- **Pipeline**: 3 threads (reader → preprocessor → inference) with batch size 32
- **Output**: `Vec<Touch>` where each touch has type, start/end frame, and per-frame detections (bbox + confidence)
- **Config**: confidence threshold 0.20, NMS threshold 0.45

### game_state_classifier

VideoMAE-based game state classification (no-play / play / service).

- **Model**: VideoMAE, exported to ONNX (`videomae_inline.onnx`), input `[1, 16, 3, 224, 224]`
- **Pipeline**: 3 threads (reader → preprocessor → inference), chunk of 16 frames with stride 2
- **Output**: `Vec<Segment>` with label, start/end frame
- **Config**: NUM_FRAMES=16, STRIDE=2, imagenet normalization

### orchestrator_volley

Entry point that coordinates everything.

- `video_prep.rs` — Creates input folder structure, finds video, generates 224p via ffmpeg if missing
- `output_manager.rs` — Saves JSON results, annotates video with overlays (frame counter, game state label, touch bboxes)
- `main.rs` — Registers both classifiers in the DAG, runs orchestration, saves outputs

## How to run

1. Place a video file in `input/BackHome/640p/` (default name: `10min.mp4`, change in `video_prep.rs`)
2. Run: `cargo run --release`
3. Output goes to `output/<YYYYMMDD>/<HHMMSS>_<video_stem>_*.json` and `_annotated.mp4`

## Analisi della performance GPU (Python)

A fine run vengono generati in `output/<data>/<HHMMSS>_*.csv`:

- `*_perf_gpu.csv` — serie temporale dell'utilizzo GPU: `t_ms, section, gpu_util_pct, gpu_mem_mib`
- `*_perf_samples.csv` — campioni completi (RAM del processo, RAM di sistema, GPU, temp, potenza)
- `*_perf_sections.csv` — riepilogo per sezione (durata, RAM min/avg/max, GPU util, VRAM)
- `*_results.csv` — conteggi finali (segmenti gamestate e fonte dei play, tocchi e fonte)

Per plottare l'utilizzo GPU nel tempo:

1. Requisiti: `py -m pip install pandas matplotlib`
2. Plot del CSV più recente in `output/` (salva `gpu_util.png` e apre la finestra):

   ```
   py plot_gpu.py
   ```

3. Plot di un file specifico:

   ```
   py plot_gpu.py output/20260825/172733_perf_gpu.csv
   ```

4. Solo salvataggio del PNG, senza aprire la finestra:

   ```
   py plot_gpu.py --no-show
   ```

Il grafico colora lo sfondo per sezione (Classificatore GameState / Touch / Annotazione) e a fine esecuzione stampa un riepilogo per sezione (media/max utilizzazione GPU e numero di campioni). In cima al file `plot_gpu.py` ci sono le opzioni `SHOW_PLAY_NO_PLAY` (striscia play/no-play) e `FPS` (frame al secondo dei video).


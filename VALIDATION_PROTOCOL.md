# Validation Protocol

## Research questions

- **RQ1**: Does the system achieve acceptable game state classification (Segment F1 ≥ 0.85)?
- **RQ2**: Does the system achieve acceptable touch action recognition (per-class F1 ≥ 0.50)?
- **RQ3**: Does multi-view fusion improve recognition over a single camera angle?

## Dataset

- **Single video** from Sanbapolis gymnasium, BackHome camera angle
- **Duration**: 10 minutes (stratified into 5 segments of ~2 min each: min 0–2, 5–7, 10–12, 15–17, 18–20)
- **Resolution**: native (scaled to 640×640 for YOLO, 224×224 for VideoMAE)
- **FPS**: native (variable, stored in metadata)

## Ground truth annotation

### Game state (GT-GS)

Annotate per video segment: for each timestamp range, assign one of:
- `no-play` — rally not started, dead ball
- `play` — rally in progress
- `service` — serving phase (toss + hit)

**Tool**: any video annotation tool (ELAN, CVAT, or manual frame-by-frame).

**Format**:
```
Segment { label, start_frame, end_frame }
```

### Touch actions (GT-TA)

Annotate each observable player action with:
- `touch_type`: block / defense / serve / set / spike
- `touch_start`: first frame where action is visible
- `touch_end`: last frame where action is visible
- `frame`: not required (use start/end interval)

**No bbox annotation required** — interval + label is sufficient.

**Expected count**: ~150–300 events in 10 minutes.

## Metrics

### Game state (RQ1)

| Metric | Definition |
|--------|-----------|
| Frame Accuracy | `correct_frames / total_frames` |
| Segment F1 | F1 score computed on segment-level overlap (IoU ≥ 0.5 threshold) |
| Confusion Matrix | 3×3 (no-play / play / service) |
| Transition latency | Frames between GT change and predicted change |

### Touch actions (RQ2)

| Metric | Definition |
|--------|-----------|
| Per-class Precision | `TP / (TP + FP)` |
| Per-class Recall | `TP / (TP + FN)` |
| Per-class F1-score | Harmonic mean of P and R |
| Macro F1 | Unweighted mean of per-class F1 |
| Weighted F1 | Mean weighted by class frequency |
| Confusion Matrix | 5×5 (block / defense / serve / set / spike) |
| Temporal IoU | Overlap / union of GT and predicted intervals (≥0.5 threshold) |

### Multi-view (RQ3)

| Metric | Definition |
|--------|-----------|
| Per-view F1 | Same metrics computed separately for BackHome and BackAway |
| Fusion F1 | Majority voting or score averaging across views |
| Delta table | Per-class F1 improvement: fusion minus best single view |

## Acceptance criteria (pre-registered)

- Game state: Segment F1 ≥ **0.85**
- Touch actions: Macro F1 ≥ **0.50** (each class ≥ 0.30)
- Multi-view: improvement on at least 2 of 5 action classes

## Validation levels

| Level | Scope | Effort |
|-------|-------|--------|
| **Level 0** — Sanity check | Run on 5 min, inspect annotated video visually | 1 day |
| **Level 1** — Game state | Annotate 10 min, compute Segment F1, confusion matrix | 2–3 days |
| **Level 2** — Touch actions | Annotate 10–15 min, compute P/R/F1 per class, tIoU | 1 week |
| **Level 3** — Multi-view | Repeat on second camera angle, implement fusion | 2–3 days |
| **Level 4** — Case studies | 4–5 screenshots where multi-view corrects single-view errors | 1 day |

## Anti-cherry-pick measures

1. **Pre-registration**: this document is written and committed before any pipeline execution for evaluation
2. **Blind annotation**: ground truth is annotated without looking at pipeline output
3. **Stratified sampling**: 5 segments of 2 min each, not a single contiguous block
4. **Full reporting**: all classes reported (no averaging that hides per-class failures)
5. **Confidence intervals**: reported for all main metrics (95% CI via bootstrap)
6. **Baseline comparison**: majority-class classifier baseline for game state, random baseline for touch

## Output files

All results saved in `output/<YYYYMMDD>/`. Expected files:

- `gamestate.json` — raw predictions
- `touch.json` — raw predictions
- `annotated.mp4` — video with overlays (frame counter, game state, touch bboxes)
- `l0_sanity_check.mp4` — Level 0 visual inspection video
- `validation_report.md` — final report with tables and analysis

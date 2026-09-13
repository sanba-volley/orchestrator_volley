use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use opencv::{
    core::Scalar,
    imgproc,
    prelude::*,
    videoio::{VideoCapture, VideoWriter, CAP_ANY, CAP_PROP_FPS, CAP_PROP_FRAME_COUNT,
              CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH},
};
use volley_core::{Segment, Touch};

/// Write a JSON Value to file.
pub fn save_json(out_dir: &str, filename: &str, content: &serde_json::Value) -> Result<()> {
    let path = format!("{}/{}", out_dir, filename);
    let json = serde_json::to_string_pretty(content)?;
    fs::write(&path, json)?;
    log::info!("Saved {}", path);
    Ok(())
}

/// Annotate a 640p video with per-view overlays.
/// Vengono mostrati lo stato di gioco e il touch di ogni vista (A=away, B=home);
/// le bounding box sono disegnate solo per la vista B (home, quella annotata).
pub fn annotate_video(
    video_path: &Path,
    out_path: &str,
    home_touches: Option<&[Touch]>,
    away_touches: Option<&[Touch]>,
    home_segments: Option<&[Segment]>,
    away_segments: Option<&[Segment]>,
) -> Result<()> {
    log::info!("Starting video annotation...");
    let t_start = Instant::now();

    let mut cap = VideoCapture::from_file(
        video_path.to_str().context("invalid video path")?,
        CAP_ANY,
    )?;
    if !cap.is_opened()? {
        anyhow::bail!("Cannot open video: {:?}", video_path);
    }

    let fps = cap.get(CAP_PROP_FPS)?;
    let w = cap.get(CAP_PROP_FRAME_WIDTH)? as i32;
    let h = cap.get(CAP_PROP_FRAME_HEIGHT)? as i32;
    let total = cap.get(CAP_PROP_FRAME_COUNT)? as usize;

    // Lookup per-frame dello stato di gioco di ogni vista.
    let gamestate_home_per_frame: Option<Vec<String>> =
        home_segments.map(|segs| label_lookup(segs, total));
    let gamestate_away_per_frame: Option<Vec<String>> =
        away_segments.map(|segs| label_lookup(segs, total));

    let fourcc = VideoWriter::fourcc('m', 'p', '4', 'v')?;
    let mut writer = VideoWriter::new(out_path, fourcc, fps, opencv::core::Size::new(w, h), true)?;
    if !writer.is_opened()? {
        anyhow::bail!("Cannot create output video writer at {}", out_path);
    }

    log::info!("Annotating {} frames ({}x{} @ {:.1} FPS)...", total, w, h, fps);

    let scale_x = w as f32 / 640.0;
    let scale_y = h as f32 / 640.0;

    for frame_idx in 0..total {
        let mut frame = Mat::default();
        if !cap.read(&mut frame)? || frame.empty() {
            log::warn!("Unexpected end of video at frame {}", frame_idx);
            break;
        }

        // Frame counter (top-left, always visible)
        imgproc::put_text(
            &mut frame,
            &format!("Frame: {}", frame_idx),
            opencv::core::Point::new(10, 30),
            imgproc::FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(255.0, 255.0, 255.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;

        // Stato di gioco per vista (A=away, B=home)
        let g_a = gamestate_away_per_frame
            .as_ref()
            .map(|l| l[frame_idx].as_str())
            .unwrap_or("unknown");
        let g_b = gamestate_home_per_frame
            .as_ref()
            .map(|l| l[frame_idx].as_str())
            .unwrap_or("unknown");
        imgproc::put_text(
            &mut frame,
            &format!("GameA: {} GameB: {}", g_a, g_b),
            opencv::core::Point::new(10, 60),
            imgproc::FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(0.0, 255.0, 0.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;

        // Touch per vista (A=away, B=home)
        let f = frame_idx as u64;
        let t_a = active_touch_type(away_touches.unwrap_or(&[]), f).unwrap_or("-");
        let t_b = active_touch_type(home_touches.unwrap_or(&[]), f).unwrap_or("-");
        imgproc::put_text(
            &mut frame,
            &format!("TouchA: {} TouchB: {}", t_a, t_b),
            opencv::core::Point::new(10, 90),
            imgproc::FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(255.0, 255.0, 255.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;

        // Bounding box: solo vista B (home), la vista annotata.
        if let Some(touches) = home_touches {
            for touch in touches {
                if f < touch.touch_start {
                    continue;
                }
                if let Some(end) = touch.touch_end {
                    if f > end {
                        continue;
                    }
                }
                for det in &touch.detections {
                    if det.frame != f {
                        continue;
                    }
                    let x1 = (det.bbox.x1 * scale_x) as i32;
                    let y1 = (det.bbox.y1 * scale_y) as i32;
                    let x2 = (det.bbox.x2 * scale_x) as i32;
                    let y2 = (det.bbox.y2 * scale_y) as i32;
                    let rect = opencv::core::Rect::new(x1, y1, x2 - x1, y2 - y1);
                    imgproc::rectangle(
                        &mut frame,
                        rect,
                        Scalar::new(0.0, 0.0, 255.0, 0.0),
                        2,
                        imgproc::LINE_AA,
                        0,
                    )?;
                }
            }
        }

        writer.write(&mut frame)?;

        if frame_idx % 1000 == 0 {
            log::info!("Annotation progress: {}/{} frames", frame_idx, total);
        }
    }

    log::info!("Annotation done — {:?} total", t_start.elapsed());
    log::info!("Output: {}", out_path);

    Ok(())
}

fn label_lookup(segs: &[Segment], total: usize) -> Vec<String> {
    let mut lookup = vec!["unknown".to_string(); total];
    for seg in segs {
        let end = seg.end_frame.min(total - 1);
        for f in seg.start_frame..=end {
            lookup[f] = seg.label.clone();
        }
    }
    lookup
}

/// Tipo del touch attivo al frame (se presente), altrimenti None.
fn active_touch_type<'a>(touches: &'a [Touch], frame: u64) -> Option<&'a str> {
    touches
        .iter()
        .find(|t| {
            frame >= t.touch_start
                && t.touch_end.map_or(true, |end| frame <= end)
        })
        .map(|t| t.touch_type.as_str())
}

fn touch_counts_by_source(touches: &[Touch]) -> Vec<(String, usize)> {
    let mut m = BTreeMap::new();
    for t in touches {
        let src = t.source.clone().unwrap_or_else(|| "none".to_string());
        *m.entry(src).or_insert(0usize) += 1;
    }
    m.into_iter().collect()
}

fn seg_frame_counts(segments: &[Segment], label: &str) -> usize {
    segments
        .iter()
        .filter(|s| s.label == label)
        .map(|s| s.end_frame.saturating_sub(s.start_frame) + 1)
        .sum()
}

/// Logga a schermo un riepilogo dei risultati finali (stati di gioco e touch).
pub fn log_results_summary(touch_results: Option<&[Touch]>, segments: Option<&[Segment]>) {
    log::info!("==== Risultati finali ====");

    match segments {
        Some(segs) => {
            let total = segs.len();
            let play = segs.iter().filter(|s| s.label == "play").count();
            let noplay = total - play;
            log::info!(
                "  Segmenti gamestate: {} totali (play {}, no-play {}) | frame play {}, no-play {}",
                total,
                play,
                noplay,
                seg_frame_counts(segs, "play"),
                seg_frame_counts(segs, "no-play"),
            );
            let play_src = |src: &str| {
                segs.iter()
                    .filter(|s| s.label == "play" && s.source.as_deref() == Some(src))
                    .count()
            };
            log::info!("    play fonte both:  {}", play_src("both"));
            log::info!("    play fonte viewA: {}", play_src("viewA"));
            log::info!("    play fonte viewB: {}", play_src("viewB"));
        }
        None => log::info!("  Segmenti gamestate: 0"),
    }

    match touch_results {
        Some(touches) => {
            log::info!("  Touch: {} totali", touches.len());
            for (s, c) in touch_counts_by_source(touches) {
                log::info!("    fonte {}: {}", s, c);
            }
        }
        None => log::info!("  Touch: 0"),
    }
    log::info!("============================");
}

/// Salva i conteggi finali (stati di gioco e touch) in un CSV.
pub fn save_results_csv(
    out_dir: &str,
    prefix: &str,
    touch_results: Option<&[Touch]>,
    segments: Option<&[Segment]>,
) -> Result<()> {
    let mut rows = vec!["metric,value".to_string()];

    match segments {
        Some(segs) => {
            rows.push(format!("gamestate_segments_total,{}", segs.len()));
            rows.push(format!(
                "gamestate_segments_play,{}",
                segs.iter().filter(|s| s.label == "play").count()
            ));
            rows.push(format!(
                "gamestate_segments_noplay,{}",
                segs.iter().filter(|s| s.label == "no-play").count()
            ));
            rows.push(format!("gamestate_frames_play,{}", seg_frame_counts(segs, "play")));
            rows.push(format!("gamestate_frames_noplay,{}", seg_frame_counts(segs, "no-play")));
            let play_src = |src: &str| {
                segs.iter()
                    .filter(|s| s.label == "play" && s.source.as_deref() == Some(src))
                    .count()
            };
            rows.push(format!("gamestate_play_source_both,{}", play_src("both")));
            rows.push(format!("gamestate_play_source_viewA,{}", play_src("viewA")));
            rows.push(format!("gamestate_play_source_viewB,{}", play_src("viewB")));
        }
        None => rows.push("gamestate_segments_total,0".to_string()),
    }

    match touch_results {
        Some(touches) => {
            rows.push(format!("touch_total,{}", touches.len()));
            for (s, c) in touch_counts_by_source(touches) {
                rows.push(format!("touch_source_{},{}", s, c));
            }
        }
        None => rows.push("touch_total,0".to_string()),
    }

    let path = format!("{}/{}_results.csv", out_dir, prefix);
    let csv = rows.join("\n") + "\n";
    fs::write(&path, csv)?;
    log::info!("Saved {}", path);
    Ok(())
}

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

/// Annotate a 640p video with optional touch and gamestate overlays.
/// If either input is `None`, that overlay is skipped gracefully.
pub fn annotate_video(
    video_path: &Path,
    out_path: &str,
    touch_results: Option<&[Touch]>,
    segments: Option<&[Segment]>,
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

    // Build per-frame game state lookup if available
    let gamestate_per_frame: Option<Vec<String>> = segments.map(|segs| {
        let mut lookup = vec!["unknown".to_string(); total];
        for seg in segs {
            let end = seg.end_frame.min(total - 1);
            for f in seg.start_frame..=end {
                lookup[f] = seg.label.clone();
            }
        }
        lookup
    });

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

        // Game state overlay (top-left)
        if let Some(ref lookup) = gamestate_per_frame {
            let label = &lookup[frame_idx];
            imgproc::put_text(
                &mut frame,
                &format!("Game: {}", label),
                opencv::core::Point::new(10, 60),
                imgproc::FONT_HERSHEY_SIMPLEX,
                1.0,
                Scalar::new(0.0, 255.0, 0.0, 0.0),
                2,
                imgproc::LINE_AA,
                false,
            )?;
        }

        // Touch bounding boxes + pannello detection (top-right)
        let mut panel_touch: Option<&Touch> = None;
        if let Some(touches) = touch_results {
            for touch in touches {
                let f = frame_idx as u64;
                if f < touch.touch_start {
                    continue;
                }
                if let Some(end) = touch.touch_end {
                    if f > end {
                        continue;
                    }
                }

                if panel_touch.is_none() {
                    panel_touch = Some(touch);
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

        match panel_touch {
            Some(t) => draw_detection_panel(&mut frame, w, &t.source, &t.touch_type)?,
            None => draw_detection_panel(&mut frame, w, &None, "no-action")?,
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

fn source_label(source: &Option<String>) -> &'static str {
    match source.as_deref() {
        Some("both") => "both",
        Some("viewA") => "view A",
        Some("viewB") => "view B",
        _ => "no-detection",
    }
}

fn source_color(source: &Option<String>) -> Scalar {
    match source.as_deref() {
        Some("both") => Scalar::new(0.0, 255.0, 0.0, 0.0),
        Some("viewA") => Scalar::new(0.0, 165.0, 255.0, 0.0),
        Some("viewB") => Scalar::new(255.0, 255.0, 0.0, 0.0),
        _ => Scalar::new(255.0, 255.0, 255.0, 0.0),
    }
}

/// Pannello sempre visibile in alto a destra: fonte della detection e azione.
fn draw_detection_panel(
    frame: &mut Mat,
    frame_w: i32,
    source: &Option<String>,
    action: &str,
) -> Result<()> {
    let font = imgproc::FONT_HERSHEY_SIMPLEX;
    let scale = 0.6;
    let thickness = 1;
    let line1 = format!("detection from: {}", source_label(source));
    let line2 = format!("action: {}", action);

    let margin = 12;
    let line_h = 18;
    let gap = 8;
    let panel_w = 320;
    let panel_x0 = (frame_w - margin - panel_w).max(0);
    let panel_y0 = margin;
    let panel_y1 = margin + line_h + gap + line_h + margin;

    let bg = opencv::core::Rect::new(
        panel_x0,
        panel_y0,
        panel_w,
        (panel_y1 - panel_y0).max(1),
    );
    imgproc::rectangle(frame, bg, Scalar::new(0.0, 0.0, 0.0, 0.0), -1, imgproc::LINE_8, 0)?;

    let y1 = panel_y0 + margin + line_h;
    let y2 = y1 + gap + line_h;
    imgproc::put_text(
        frame,
        &line1,
        opencv::core::Point::new(panel_x0 + margin, y1),
        font,
        scale,
        source_color(source),
        thickness,
        imgproc::LINE_AA,
        false,
    )?;
    imgproc::put_text(
        frame,
        &line2,
        opencv::core::Point::new(panel_x0 + margin, y2),
        font,
        scale,
        Scalar::new(255.0, 255.0, 255.0, 0.0),
        thickness,
        imgproc::LINE_AA,
        false,
    )?;
    Ok(())
}

fn touch_counts_by_type(touches: &[Touch]) -> Vec<(String, usize)> {
    let mut m = BTreeMap::new();
    for t in touches {
        *m.entry(t.touch_type.clone()).or_insert(0usize) += 1;
    }
    m.into_iter().collect()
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
        }
        None => log::info!("  Segmenti gamestate: 0"),
    }

    match touch_results {
        Some(touches) => {
            log::info!("  Touch: {} totali", touches.len());
            for (t, c) in touch_counts_by_type(touches) {
                log::info!("    tipo {}: {}", t, c);
            }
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
        }
        None => rows.push("gamestate_segments_total,0".to_string()),
    }

    match touch_results {
        Some(touches) => {
            rows.push(format!("touch_total,{}", touches.len()));
            for (t, c) in touch_counts_by_type(touches) {
                rows.push(format!("touch_{},{}", t, c));
            }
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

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

        // Touch bounding boxes
        if let Some(touches) = touch_results {
            for touch in touches {
                if (frame_idx as u64) < touch.touch_start {
                    continue;
                }
                if let Some(end) = touch.touch_end {
                    if (frame_idx as u64) > end {
                        continue;
                    }
                }

                for det in &touch.detections {
                    if det.frame != frame_idx as u64 {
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

                    let text = format!("{} {:.2}", touch.touch_type, det.confidence);
                    imgproc::put_text(
                        &mut frame,
                        &text,
                        opencv::core::Point::new(x1, (y1 - 5).max(0)),
                        imgproc::FONT_HERSHEY_SIMPLEX,
                        0.5,
                        Scalar::new(0.0, 0.0, 255.0, 0.0),
                        1,
                        imgproc::LINE_AA,
                        false,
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

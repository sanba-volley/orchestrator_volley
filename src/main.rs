mod video_prep;

use std::fs;
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::Local;
use game_state_classifier::{GameStateNode, VideoMaeClassifier};
use opencv::{
    core::Scalar,
    imgproc,
    prelude::*,
    videoio::{VideoCapture, VideoWriter, CAP_ANY, CAP_PROP_FPS, CAP_PROP_FRAME_COUNT,
              CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH},
};
use touch_classifier::*;
use volley_core::*;

fn main() -> Result<()> {
    env_logger::init();

    let setup = video_prep::video_preparation()?;
    let video_stem = setup.duration_label;
    let now = Local::now();
    let date_folder = now.format("%Y%m%d").to_string();
    let time_prefix = now.format("%H%M%S").to_string();

    let out_dir = format!("output/{}", date_folder);
    fs::create_dir_all(&out_dir)?;

    log::info!("Video: {}", video_stem);

    let video_handler = setup.handler;

    let mut orch = Orchestrator::default();
    orch.register(Box::new(VideoMaeClassifier::new()));
    orch.register(Box::new(TouchClassifier::new()));

    let _order = orch.validate().context("invalid classifier graph")?;

    log::info!("Start inference graph");
    let results = orch.run(&video_handler)?;

    // Save JSON outputs
    if let Some(result_touch) = results.get::<TouchNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "touch": result_touch
        }))?;
        let path = format!("{}/{}_{}_touch.json", out_dir, time_prefix, video_stem);
        fs::write(&path, json_string)?;
        log::info!("Touch results saved to {}", path);
    } else {
        log::warn!("Touch output missing from bag");
    }

    if let Some(result_segments) = results.get::<GameStateNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "segments": result_segments
        }))?;
        let path = format!("{}/{}_{}_gamestate.json", out_dir, time_prefix, video_stem);
        fs::write(&path, json_string)?;
        log::info!("GameState results saved to {}", path);
    } else {
        log::warn!("GameState output missing from bag");
    }

    // --- Video annotation ---
    let touch_results = match results.get::<TouchNode>() {
        Some(t) => t.clone(),
        None => {
            log::warn!("No touch results, skipping annotation");
            return Ok(());
        }
    };
    let segments = match results.get::<GameStateNode>() {
        Some(s) => s.clone(),
        None => {
            log::warn!("No game state results, skipping annotation");
            return Ok(());
        }
    };

    let video_640 = video_handler.get_video_path(VideoSpec {
        name: VideoView::BackHome,
        resolution: (640, 640),
    })?;

    log::info!("Starting video annotation...");
    let t_start = Instant::now();

    let mut cap = VideoCapture::from_file(
        video_640.to_str().context("invalid video path")?,
        CAP_ANY,
    )?;
    if !cap.is_opened()? {
        anyhow::bail!("Cannot open video: {:?}", video_640);
    }

    let fps = cap.get(CAP_PROP_FPS)?;
    let w = cap.get(CAP_PROP_FRAME_WIDTH)? as i32;
    let h = cap.get(CAP_PROP_FRAME_HEIGHT)? as i32;
    let total = cap.get(CAP_PROP_FRAME_COUNT)? as usize;

    // Build per-frame game state lookup
    let mut gamestate_per_frame = vec!["unknown".to_string(); total];
    for seg in &segments {
        let end = seg.end_frame.min(total - 1);
        for f in seg.start_frame..=end {
            gamestate_per_frame[f] = seg.label.clone();
        }
    }

    let fourcc = VideoWriter::fourcc('m', 'p', '4', 'v')?;
    let output_path = format!("{}/{}_{}_annotated.mp4", out_dir, time_prefix, video_stem);
    let mut writer = VideoWriter::new(
        &output_path,
        fourcc,
        fps,
        opencv::core::Size::new(w, h),
        true,
    )?;
    if !writer.is_opened()? {
        anyhow::bail!("Cannot create output video writer");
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

        // Game state overlay (top-left)
        let label = &gamestate_per_frame[frame_idx];
        imgproc::put_text(
            &mut frame,
            &format!("Game: {}", label),
            opencv::core::Point::new(10, 30),
            imgproc::FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar::new(0.0, 255.0, 0.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;

        // Touch bounding boxes
        for touch in &touch_results {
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

        writer.write(&mut frame)?;

        if frame_idx % 1000 == 0 {
            log::info!("Annotation progress: {}/{} frames", frame_idx, total);
        }
    }

    log::info!("Annotation done — {:?} total", t_start.elapsed());
    log::info!("Output: {}", output_path);

    Ok(())
}

mod metrics;
mod output_manager;
mod stopwatch;
mod video_prep;

use std::fs;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Local;
use gamestate_classifier_dual_view::{GameStateNode, VideoMaeClassifier};
// use gamestate_classifier_single_view::*;
use touch_classifier_dual_view::*;
use volley_core::*;

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info"),
    )
    .init();

    let mut monitor = metrics::MetricsMonitor::start(Duration::from_millis(500));

    let setup_sw = stopwatch::start("Preparazione video");
    let setup = video_prep::video_preparation()?;
    setup_sw.stop();
    let video_stem = setup.duration_label;
    let now = Local::now();
    let date_folder = now.format("%Y%m%d").to_string();
    let time_prefix = now.format("%H%M%S").to_string();

    let out_dir = format!("output/{}", date_folder);
    fs::create_dir_all(&out_dir)?;

    log::info!("Video: {}", video_stem);

    let video_handler = setup.handler;

    let mut orch = Orchestrator::default();
    // Gamestate prima di Touch: il touch dual-view dipende dalla maschera gamestate.
    // orch.register(Box::new(stopwatch::TimedClassifier::new(
    //     Box::new(VideoMaeClassifierSingleView::new()),
    //     "GameState classifier",
    // )));
    orch.register(Box::new(stopwatch::TimedClassifier::new(
        Box::new(VideoMaeClassifier::new()),
        "Classificatore GameState",
    )));
    orch.register(Box::new(stopwatch::TimedClassifier::new(
        Box::new(TouchClassifier::new()),
        "Classificatore Touch",
    )));

    orch.validate().context("invalid classifier graph")?;

    log::info!("Start inference graph");
    let results = orch.run(&video_handler)?;

    // Save JSON outputs
    let save_sw = stopwatch::start("Save JSON outputs");
    let touch_result: Option<&TouchResult> = results.get::<TouchNode>();
    let gamestate_result: Option<&GameStateResult> = results.get::<GameStateNode>();

    if let Some(t) = touch_result {
        let f = format!("{}_{}_touch.json", time_prefix, video_stem);
        output_manager::save_json(&out_dir, &f, &serde_json::json!({ "touch": &t.fused }))?;
    } else {
        log::warn!("Touch output missing from bag");
    }

    if let Some(s) = gamestate_result {
        let f = format!("{}_{}_gamestate.json", time_prefix, video_stem);
        output_manager::save_json(&out_dir, &f, &serde_json::json!({ "segments": &s.fused }))?;
    } else {
        log::warn!("GameState output missing from bag");
    }
    save_sw.stop();

    // Video annotation (works even if one result is missing)
    let video_640 = video_handler.get_video_path(VideoSpec {
        name: VideoView::BackHome,
        resolution: (640, 640),
    })?;

    let out_video = format!("{}/{}_{}_annotated.mp4", out_dir, time_prefix, video_stem);
    let annotate_sw = stopwatch::start("Annotazione video");
    output_manager::annotate_video(
        &video_640,
        &out_video,
        touch_result.map(|r| r.home.as_slice()),
        touch_result.map(|r| r.away.as_slice()),
        gamestate_result.map(|r| r.home.as_slice()),
        gamestate_result.map(|r| r.away.as_slice()),
    )?;
    annotate_sw.stop();

    output_manager::log_results_summary(
        touch_result.map(|r| r.fused.as_slice()),
        gamestate_result.map(|r| r.fused.as_slice()),
    );
    output_manager::save_results_csv(
        &out_dir,
        &time_prefix,
        touch_result.map(|r| r.fused.as_slice()),
        gamestate_result.map(|r| r.fused.as_slice()),
    )?;

    monitor.stop();
    stopwatch::report();
    metrics::report(&monitor, &stopwatch::sections());
    metrics::export_csv(&monitor, &stopwatch::sections(), &out_dir, &time_prefix)?;

    Ok(())
}

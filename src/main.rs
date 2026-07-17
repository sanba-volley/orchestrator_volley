mod video_prep;

use anyhow::{Context, Result};
use game_state_classifier::{GameStateNode, VideoMaeClassifier};
use touch_classifier::*;
use volley_core::*;

use std::fs;
use std::path::PathBuf;

pub const OUTPUT_PATH: &str = "output/results.json";

/// Get the path of the video to analyze
pub fn get_input_video_path(id: ClassifierId) -> Result<PathBuf> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let mut input_dir = PathBuf::from(manifest_dir);
    input_dir.push("input");
    input_dir.push(format!("{id:?}"));

    let entries = fs::read_dir(&input_dir)
        .with_context(|| format!("Not able to access video folder: {:?}", input_dir))?;

    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry
            .with_context(|| "Errore durante la lettura di un elemento nella cartella input")?;
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if ["mp4", "avi", "mkv", "mov", "webm"].contains(&ext.to_lowercase().as_str()) {
                    candidates.push(path);
                }
            }
        }
    }

    candidates.sort();
    candidates
        .into_iter()
        .next()
        .map(|p| p.canonicalize().unwrap_or(p))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "La cartella {:?} è vuota o non contiene file video supportati",
                input_dir
            )
        })
}

fn main() -> Result<()> {
    //Init log messages
    env_logger::init();

    // Wiring: record classifier, graph validation, execution
    let mut orch = Orchestrator::default();
    orch.register(Box::new(VideoMaeClassifier::new()));
    // orch.register(Box::new(TouchClassifier::new()));

    let order = orch.validate().context("invalid classifier graph")?;

    // Prepare the videos for the pipeline
    // create the empty directory if they don't exist for each angle of the cameras
    // (currently handle it statically but statically but in the future make it work)
    let mut video_handler = video_prep::video_preparation()?;

    // Start global inference
    log::info!("Start inference graph");
    let results = orch.run(&video_handler)?;

    // Get the result from the Bag and savve it in separate files
    if let Some(result_touch) = results.get::<TouchNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "touch": result_touch
        }))?;
        fs::write("output/touch_segment.json", json_string)?;
        log::info!("Risultati Touch salvati in output/touch_segment.json");
    } else {
        log::warn!("Touch output missing from bag");
    }

    if let Some(result_segments) = results.get::<GameStateNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "segments": result_segments
        }))?;
        fs::write("output/gamestate_segment.json", json_string)?;
        log::info!("Risultati GameState salvati in output/gamestate_segment.json");
    } else {
        log::warn!("GameState output missing from bag");
    }

    /*
    

    // 5. Estrai i risultati dalla 'Bag' e salvali in file separati
    if let Some(result_touch) = results.get::<TouchNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "touch": result_touch
        }))?;
        fs::write("output/touch_segment.json", json_string)?;
        log::info!("Risultati Touch salvati in output/touch_segment.json");
    } else {
        log::warn!("Touch output missing from bag");
    }

    if let Some(result_segments) = results.get::<GameStateNode>() {
        let json_string = serde_json::to_string_pretty(&serde_json::json!({
            "segments": result_segments
        }))?;
        fs::write("output/gamestate_segment.json", json_string)?;
        log::info!("Risultati GameState salvati in output/gamestate_segment.json");
    } else {
        log::warn!("GameState output missing from bag");
    }
    */

    Ok(())
}

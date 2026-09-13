use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use volley_core::{VideoHandler, VideoSpec, VideoView};

// ── Video file per view ─────────────────────────────────────────────
// Change these to switch which video is used for each camera angle.
// Files live in input/<View>/640p/<filename>.
const BACK_HOME: &str = "home_21min.mp4";
const BACK_AWAY: &str = "away_21min.mp4";

pub struct VideoSetup {
    pub handler: VideoHandler,
    pub duration_label: String,
}

fn ensure_folders(base: &Path) -> Result<bool> {
    let mut created = false;
    for view in VideoView::ALL_VARIANTS.iter() {
        let dir_name = format!("{:?}", view);
        for res in ["640p", "224p"] {
            let dir = base.join(&dir_name).join(res);
            if !dir.exists() {
                fs::create_dir_all(&dir)?;
                created = true;
            }
        }
    }
    Ok(created)
}

/// Map a VideoView to its configured filename inside the 640p folder.
fn view_filename(view: VideoView) -> &'static str {
    match view {
        VideoView::BackHome => BACK_HOME,
        VideoView::BackAway => BACK_AWAY,
        _ => panic!("no filename configured for {view:?}"),
    }
}

fn run_ffmpeg(args: &[&str]) -> Result<()> {
    let status = Command::new("ffmpeg")
        .args(args)
        .status()
        .context("ffmpeg not found — is it installed and on PATH?")?;
    if !status.success() {
        bail!("ffmpeg failed with exit code: {:?}", status.code());
    }
    Ok(())
}

/// Trova il video 640p di una view: prima nella sua cartella, poi come
/// fallback nella cartella BackHome (il file away puo' essere co-locato).
fn find_640p(base: &Path, view: VideoView, filename: &str) -> Result<PathBuf> {
    let primary = base.join(format!("{:?}", view)).join("640p").join(filename);
    if primary.exists() {
        return Ok(primary.canonicalize().unwrap_or(primary));
    }
    let fallback = base.join("BackHome").join("640p").join(filename);
    if fallback.exists() {
        log::warn!(
            "{filename} non trovato in input/{:?}/640p, uso quello in input/BackHome/640p",
            view
        );
        return Ok(fallback.canonicalize().unwrap_or(fallback));
    }
    bail!(
        "Missing video: {:?} — place a file named \"{}\" there",
        base.join(format!("{:?}", view)).join("640p"),
        filename
    );
}

/// Prepara il video di una view a 640p e 224p (genera il 224p via ffmpeg se
/// mancante) e lo registra nel VideoHandler.
fn prepare_view(base: &Path, handler: &mut VideoHandler, view: VideoView) -> Result<()> {
    let filename = view_filename(view);

    let video_640p = find_640p(base, view, filename)?;

    let video_224p = base.join(format!("{:?}", view)).join("224p").join(filename);
    if !video_224p.exists() {
        log::info!("Generating 224p video for {:?} via ffmpeg...", view);
        run_ffmpeg(&[
            "-i",
            video_640p.to_str().unwrap(),
            "-vf",
            "scale=224:224:flags=area",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-an",
            video_224p.to_str().unwrap(),
        ])?;
    }

    handler.insert_video_path(
        VideoSpec {
            name: view,
            resolution: (640, 640),
        },
        video_640p,
    )?;
    handler.insert_video_path(
        VideoSpec {
            name: view,
            resolution: (224, 224),
        },
        video_224p,
    )?;
    Ok(())
}

pub fn video_preparation() -> Result<VideoSetup> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("input");

    let fresh = ensure_folders(&base)?;
    if fresh {
        bail!(
            "Video folders created inside input/. \
             Now you can upload your videos to input/<View>/640p/ and restart."
        );
    }

    let mut handler = VideoHandler::new();
    prepare_view(&base, &mut handler, VideoView::BackHome)?;
    prepare_view(&base, &mut handler, VideoView::BackAway)?;

    let duration = BACK_HOME.trim_end_matches(".mp4").to_string();

    Ok(VideoSetup {
        handler,
        duration_label: duration,
    })
}
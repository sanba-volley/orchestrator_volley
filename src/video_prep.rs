use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use volley_core::{VideoHandler, VideoSpec, VideoView};

// ── Video file per view ─────────────────────────────────────────────
// Change these to switch which video is used for each camera angle.
// Files live in input/<View>/640p/<filename>.
const BACK_HOME: &str = "3min_angle.mp4";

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

pub fn video_preparation() -> Result<VideoSetup> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("input");

    let fresh = ensure_folders(&base)?;
    if fresh {
        bail!(
            "Video folders created inside input/. \
             Now you can upload your videos to input/<View>/640p/ and restart."
        );
    }

    let filename = view_filename(VideoView::BackHome);
    let duration = filename
        .trim_end_matches(".mp4")
        .to_string();

    let mut video_640p = base.join("BackHome").join("640p").join(filename);

    if !video_640p.exists() {
        let dir = base.join("BackHome").join("640p");
        bail!(
            "Missing video: {:?} — place a file named \"{}\" there",
            dir,
            filename
        );
    }
    video_640p = video_640p.canonicalize().unwrap_or(video_640p);

    let video_224p = base
        .join("BackHome")
        .join("224p")
        .join(filename);
    if !video_224p.exists() {
        log::info!("Generating 224p video via ffmpeg...");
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

    let mut handler = VideoHandler::new();
    handler.insert_video_path(
        VideoSpec {
            name: VideoView::BackHome,
            resolution: (640, 640),
        },
        video_640p,
    )?;
    handler.insert_video_path(
        VideoSpec {
            name: VideoView::BackHome,
            resolution: (224, 224),
        },
        video_224p,
    )?;

    Ok(VideoSetup {
        handler,
        duration_label: duration,
    })
}


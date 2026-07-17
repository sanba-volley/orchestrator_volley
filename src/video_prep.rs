use super::*;

/// this is a module that is going to be a new library to handle the videos for the actual analisys

pub fn video_preparation() -> Result<VideoHandler> {
    // create the folder were to drop the right video angle
    // for dir in VideoView::iter() {
    //     fs::create_dir_all(format!("input/{:?}", dir))?;
    // }

    //statically populate the video handler
    let mut video_handler = VideoHandler::new();
    let video_640 = VideoSpec {
        name: VideoView::BackHome,
        resolution: (640, 640),
    };
    let video_224 = VideoSpec {
        name: VideoView::BackHome,
        resolution: (224, 224),
    };

    video_handler.insert_video_path(video_640, PathBuf::from("input/30s_640p.mp4"))?;
    video_handler.insert_video_path(video_224, PathBuf::from("input/2min_224p.mp4"))?;

    Ok(video_handler)
}

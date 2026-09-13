# SanbaVolley

SanbaVolley is a prototype for automatic volleyball scouting, built entirely in Rust. It detects game events directly from video footage, removing the need for manual, code based annotation.

The project explores whether combining two synchronized camera views of the same match improves event detection compared to a single view. It focuses on two tasks: recognizing the game state (play versus no play) and detecting player to ball touches. Predictions from both views are combined using decision level fusion strategies, and the results are annotated directly on the match footage.

The system is designed as a modular, plug and play architecture: an orchestrator manages dependencies between classifiers, so new detection modules can be added without modifying existing code. The pipeline runs faster than the duration of the input video, with average GPU utilization above 90 percent during inference.

This work was developed as a bachelor's [thesis](https://drive.google.com/file/d/1BAfT_RBbE8wkZQEiLSmh30ksODw2vfb3/view) in Computer Science at the University of Trento.

## Validation
The validation code, datasets, and detailed results are available [here](https://github.com/sanba-volley/validation-sanbavolley).

## Classifiers

SanbaVolley does not train its own detection models. Instead, it integrates two existing open weight models, already fine tuned on volleyball footage, and wraps them in a Rust based inference and fusion pipeline via ONNX Runtime.

- Game state classifier: uses a VideoMAE model fine tuned for play and no play recognition, taken from the [Volleyball Analytics project](https://github.com/masouduut94/volleyball_analytics).
- Touch classifier: uses a YOLOv8 model fine tuned for player to ball touch detection, taken from the [VolleyVision project](https://github.com/shukkkur/VolleyVision).

Copies of both source projects and their model weights are archived here:
- [Gamestate model](https://drive.google.com/drive/folders/1biK5YvXSAUGfKOt8EsstHdePyWcMMXQa)
- [Action model](https://drive.google.com/drive/folders/16OtSgRsou8GsZ2SkzeCYJhIK1zfl_zdo)

They are stored in a ONNX Runtime format to be compatible for this project.

## Running the Project

The application uses the `env_logger` crate. Control logging verbosity with the `RUST_LOG` environment variable before running `cargo run`.

Upload the video in the input folder in example.
Run the following command with a powershell in the example folder.

**Silent run:**
```powershell
cargo run
```

**Info logs:**
```powershell
$env:RUST_LOG="info"; cargo run
```
```bash
RUST_LOG=info cargo run
```

**Debug logs:**
```powershell
$env:RUST_LOG="debug"; cargo run
```
```bash
RUST_LOG=debug cargo run
```

## Examples
Examples of the runs used in the thesis can be found here:
- [10 minutes video](https://drive.google.com/drive/folders/1A7Vmenj0OJqBnljepEYV-H8QMpnzhD-k), for validation
- [21 minutes video](https://drive.google.com/drive/folders/13MQT_PzZ1nftlcO1XtjCMSexSY0fPwZK), for consistency testing


## Author

Marco Adami, Bachelor's Degree in Computer Science, University of Trento
Supervisor: Marco Patrignani


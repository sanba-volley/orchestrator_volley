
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
# VTool packaging

| Target | Path |
|--------|------|
| Homebrew | `packaging/homebrew/vtool.rb` |
| Scoop (Windows) | `packaging/scoop/vtool.json` |
| Generic Unix | `packaging/install.sh` |
| Raspberry Pi | CI artifact `VTool-rpi-arm64-src.zip` + `docs/RPI_PORTING.md` |
| Windows Setup | Inno `installer/VTool.iss` → `VTool-Setup-6.5.1.0.exe` |
| PyInstaller | `VTool-windows-x64.exe` / `VTool-linux-x64` |
| Rust CLI | `cargo install --path rust/vtool-cli` |

VTool aims to be installable wherever Python 3.11+ (or a release binary) runs.

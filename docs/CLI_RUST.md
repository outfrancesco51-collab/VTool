# VTool CLI — Rust + ratatui

Based on [ratatui](https://ratatui.rs/).

```bash
cd rust/vtool-cli
cargo run -- release   # or: cargo install --path .
vtool-cli --help
vtool-cli doctor
vtool-cli search "Lyon among us" --limit 30 --vl M
vtool-cli catalog
vtool-cli tui          # interactive dashboard + progress gauge
vtool-cli api /api/v3/health
```

Requires local backend: `python -m vtool web`

Env:

- `VTOOL_API` — default `http://127.0.0.1:8765`

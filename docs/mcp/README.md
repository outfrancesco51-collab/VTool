# VTool MCP server

Server Model Context Protocol originale VTool, stdio JSON-RPC 2.0,
zero dipendenze: `python -m vtool.mcp_server` dalla cartella del repo
(o con `PYTHONPATH` puntato lì).

| Client | File | Dove va |
|---|---|---|
| Claude Desktop | `claude-desktop.json` | merge in `claude_desktop_config.json` |
| Claude Code | `claude-code.mcp.json` | `.mcp.json` nella root progetto |
| Codex | `codex-config.toml` | merge in `~/.codex/config.toml` |
| Gemini CLI | `gemini-settings.json` | merge in `~/.gemini/settings.json` |

Tool: `vtool_search_expanded`, `vtool_providers`, `vtool_search_plan`,
`vtool_music_catalog`, `vtool_music_identify`, `vtool_settings_search`,
`vtool_party_create`, `vtool_hardware_profiles`, `vtool_chat_intent`,
`vtool_composite_info`.

Sicurezza: nessun download automatico dai tool MCP, nessuna
identificazione di persone, ricerca solo API pubbliche/extractor
installati. Adatta sempre i percorsi (`C:\VTool`, `/path/to/VTool`).

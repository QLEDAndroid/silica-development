# Silica Creator — Headless CLI & MCP Addon (`silica-cli`)

A standalone companion console binary for automating **Silica Creator** from terminals, scripts, and AI agents (Claude Desktop, Cursor, Windsurf, Gemini CLI) without touching or bloating the main desktop GUI (`silica-creator.exe`).

## Quick CLI Examples

```powershell
# Inspect project structure & warnings
silica-cli inspect "D:\Voicebanks\Otomachi Una" --json

# Check phoneme coverage & missing phonemes
silica-cli coverage "D:\Voicebanks\Otomachi Una"

# Diagnose a single take (loudness, silence padding, labels)
silica-cli sample-info "D:\Voicebanks\Otomachi Una" "C4" "C41_01_sample"

# Build headlessly with SwiftF0 ONNX + .sfpk export
silica-cli build "D:\Voicebanks\Otomachi Una" --out "D:\Out\Otomachi_Una_STD.nofs" --pitch swiftf0 --threads 8

# Inspect a compiled .nofs archive
silica-cli inspect-nofs "D:\Out\Otomachi_Una_STD.nofs" --json

# List & run external addons (VOCALOID / UTAU)
silica-cli addons list
```

## Connect to an AI Agent (MCP)

Add this block to your MCP client config (e.g. Claude Desktop `claude_desktop_config.json`, Cursor `.cursor/mcp.json`, or Gemini CLI `~/.gemini/settings.json`):

```json
{
  "mcpServers": {
    "silica-creator": {
      "command": "C:\\Path\\To\\Silica-CLI-MCP\\silica-cli.exe",
      "args": ["mcp"]
    }
  }
}
```

### Exposed MCP Tools (13)
- `inspect_project`, `list_warnings`, `check_coverage`, `sanitize_preview`
- `inspect_sample`, `edit_sample_labels`, `draft_labels`
- `build_voicebank`, `import_nofs`, `import_s5l`, `inspect_nofs`
- `list_addons`, `run_addon`

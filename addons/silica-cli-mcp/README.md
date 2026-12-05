# Silica Creator — Headless CLI & MCP Addon (`silica-cli`)

Standalone console binary for automating **Silica Creator** from terminals, scripts, and AI agents (Claude Desktop, Cursor, Windsurf, Gemini CLI), plus native **Addons** menu shortcuts inside Silica Creator GUI via `addon.json` v2.

## CLI Examples

```powershell
# Project & label diagnostics
silica-cli inspect "D:\Voicebanks\Otomachi Una" --json
silica-cli warnings "D:\Voicebanks\Otomachi Una" --limit 50
silica-cli coverage "D:\Voicebanks\Otomachi Una"
silica-cli sanitize-preview "D:\Voicebanks\Otomachi Una"
silica-cli sample-info "D:\Voicebanks\Otomachi Una" "C4" "C41_01_sample"

# Build & inspect .nofs (defaults to parabolic YIN `harmonic` for full Python DSP parity; optional `--pitch swiftf0`)
silica-cli build "D:\Voicebanks\Otomachi Una" --out "D:\Out\Otomachi_Una_STD.nofs" --name "Otomachi Una" --vendor "Internet Co." --version "100" --threads 8
silica-cli build "D:\Voicebanks\Yamine_Renri" --out "D:\Out\Yamine_Renri_STD.nofs" --voice-colors "C_D4,W_D4" --no-sfpk
silica-cli inspect-nofs "D:\Out\Otomachi_Una_STD.nofs" --json

# Render & analyze .SVP preview (via addons/silica-preview)
silica-cli preview-svp --svp "D:\Songs\test.svp" --voice "D:\Out\Otomachi_Una_STD.nofs" --out "D:\Out\preview.wav" --bars 1-8 --json
silica-cli analyze-wav "D:\Out\preview.wav" --json
```

## MCP Server (`silica-cli mcp`)

Add to your MCP client config (Claude Desktop, Cursor, or Gemini CLI):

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

### Exposed MCP Tools (15)
- **Project & QA:** `inspect_project`, `list_warnings`, `check_coverage`, `sanitize_preview`, `inspect_sample`
- **Label Editing:** `edit_sample_labels`, `draft_labels`
- **Build & Import:** `build_voicebank`, `import_nofs`, `import_s5l`, `inspect_nofs`
- **External Addons:** `list_addons`, `run_addon`
- **Preview & Render QA:** `render_svp_preview`, `analyze_render`

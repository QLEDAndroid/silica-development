# Silica .SVP Preview & Hybrid Renderer (`addons/silica-preview`)

Lightweight SynthV-style `.svp` piano-roll previewer, hybrid headless renderer, and audio QA analyzer for **Silica Creator** (Addon Platform v2).

## Native Integration
When placed in `addons/silica-preview/` next to `Silica-Creator.exe`, it automatically:
- Adds a blue **Preview .SVP** button to Silica Creator's top toolbar and **Addons** menu (passing the active project and last built `.nofs`).
- Adds **SynthV Midnight** and **Studio Emerald** themes under **Settings → Theme**.
- Connects directly to `silica-cli` (`preview-svp`) and MCP (`render_svp_preview`).

## Hybrid Backend Configuration (`config.json`)
- **Local R2 Engine Mode:** Set `"r2_engine_path"` in `config.json` to your local R2 CLI renderer binary (e.g., `rynthv-synth.exe`) for authentic `.nofs` synthesis.
- **Built-in Fallback Mode:** Leave `"r2_engine_path"` blank to use the zero-dependency lightweight previewer (pitch-shifts real project WAV vowel segments when a project folder is supplied, or renders clean formant-weighted preview audio).

## Direct CLI Usage

```powershell
python addons/silica-preview/silica_preview.py ui --voice "D:\Out\Voice.nofs"
python addons/silica-preview/silica_preview.py render --svp "D:\Songs\test.svp" --voice "D:\Out\Voice.nofs" --out "D:\Out\preview.wav" --bars 1-8
python addons/silica-preview/silica_preview.py analyze --wav "D:\Out\preview.wav"
```

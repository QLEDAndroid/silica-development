# Silica Creator — Addon Platform v2 SDK

Silica Creator discovers addons automatically from `addons/<addon-folder>/addon.json` (next to `Silica-Creator.exe` or in the current working directory). All addons run in **isolated subprocesses**—a failing addon can never crash core Silica Creator.

## Manifest v2 Schema (`addon.json`)

Existing v1 manifests remain 100% compatible; all v2 fields (`ui_buttons`, `themes`, `hooks`) are optional.

```json
{
  "id": "my-addon",
  "name": "My Custom Addon",
  "version": "1.0.0",
  "description": "What this addon does.",
  "runner": "python",
  "entry": "main.py",
  "modes": [],
  "ui_buttons": [
    {
      "id": "my_btn",
      "label": "Run Tool",
      "placement": "toolbar",
      "tooltip": "Hover help text",
      "color_hex": "#3B82F6",
      "args": ["run", "--project", "{project_dir}", "--voice", "{last_nofs}"],
      "detached": true,
      "open_mode_id": ""
    }
  ],
  "themes": [
    {
      "id": "custom-dark",
      "name": "Custom Dark",
      "dark": true,
      "panel_bg": "#181B22",
      "window_bg": "#1F242E",
      "extreme_bg": "#111419",
      "accent": "#3B82F6",
      "text": "#E5E9F0",
      "widget_bg": "#272D3A",
      "widget_hover": "#343C4E",
      "widget_active": "#3B82F6"
    }
  ],
  "hooks": [
    {
      "event": "on_build_complete",
      "args": ["post-build", "--voice", "{last_nofs}"],
      "detached": false
    }
  ]
}
```

## Placement Options (`ui_buttons[].placement`)

| Placement | Where it appears |
|---|---|
| `"toolbar"` | Top editor toolbar (next to **Build Voicebank**) |
| `"menu"` | Top **Addons** dropdown menu |
| `"both"` | Both top toolbar and **Addons** dropdown |
| `"file_import"` | Native **File** menu AND **Startup Wizard** (below `Import .nofs` / `Import .s5l`) |
| `"wizard"` | **Startup Wizard** only |

- Setting `"open_mode_id": "<mode.id>"` opens Silica Creator's native import dialog pre-selected to that exact mode.
- Setting `"detached": true` launches interactive GUI windows (like `silica-preview`) without blocking Silica Creator; `"detached": false` streams `stdout`/`stderr` live into the Build Log.

## Supported Argument Templates (`args`)

- `{project_dir}` — Currently open voicebank project folder
- `{last_nofs}` — Most recently built `.nofs` file path
- `{group}` — Currently selected pitch/voice-color group
- `{sample_wav}` — Currently selected take's `.wav` path
- `{addon_dir}` — Absolute path to the addon's own directory

## Cross-Platform Binary Resolution

For `"runner": "exe"`, omit `.exe` in `"entry"` (e.g., `"entry": "silica-cli"`). Silica Creator automatically checks `<addon_dir>/silica-cli.exe` on Windows and falls back to a sibling binary next to `Silica-Creator.exe`.

## Standard Import Mode Arguments (v1.5.0)
When Silica Creator launches an importer addon (from the **Addons** modal or `silica-cli addons run` / MCP `run_addon`), it passes:
- `--input <path>` (or mode-specific `input_flag` such as `--ddi` / `--bank`)
- `--output <output.nofs>`
- `--name <voice_name>`
- `--version <str>` (default `100`, editable in the Addons modal, CLI, and MCP)
- `--vendor <str>` (default `Silica Creator`)
- `--profile <path/to/profile.png>` (optional)
- `--background <path/to/background.png>` (optional)
- `--language <auto|japanese|english|mandarin|cantonese|spanish|korean>`
- `--export-sfpk` (optional; wraps `.nofs` + `profile.png` + `background.png` + `config.json` with `version` & `vendor`)
- `--store-llsm` (optional High-Detail Mode)
- `--export-project-only` (optional **Create Project**: exports an editable `<VoiceName>.sldb` + `wav/<Pitch>/` project instead of compiling `.nofs`)

## Multi-Bank Vocal Modes (`--vocal-mode`)

Both the **VOCALOID** and **UTAU** modes in `addons/silica-importers/` support repeatable `--vocal-mode "ModeName=Path"` arguments (and the **Vocal Modes (Optional)** list in the Addons GUI modal):

- **VOCALOID**: Pass a base `.ddi`/`.ddb` as `--input` and add one or more `--vocal-mode "Soft=path/to/soft.ddi"` (or bank directory) entries. Each mode's pitch layers are prefixed (`Soft_B3`, `Soft_G4`, ...) and compiled into a single Yamine Renri R2 STD `.nofs`/`.sfpk` or `.sldb` project with `is_vocal_mode: true`.
- **UTAU**: Supports both automatic Henkan-style multi-color subfolder detection inside a single UTAU bank and merging extra standalone UTAU voicebanks via `--vocal-mode "Whisper=path/to/whisper_bank"`.
- **CLI & MCP**: `silica-cli addons run silica-importers vocaloid --input base.ddi --out out.nofs --name "Miku" --vocal-mode "Soft=soft.ddi" --vocal-mode "Dark=dark.ddi"` (or `vocal_modes: ["Soft=soft.ddi"]` in MCP `run_addon`).

## UTAU Voice Color Scanner & `character.txt` Auto-Fill (v1.5.0)

- Selecting an UTAU folder in the Addons modal runs an async `--scan-colors` pass that detects all Voice Colors (handling glued pitch suffixes like `C_A3/CA3`, `W_D4/WD4`, Japanese kanji/kana romanization, and `↑`/`↓` aliases), lets you toggle **Main (Base)** vs **Color** and edit Expression Group aliases, and auto-fills **Voice Name**, **Vendor**, **Profile PNG**, and **Background PNG** from `character.txt` / `character.yaml` (auto-converting `.bmp`/non-PNG icons to `.png`).

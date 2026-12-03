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

When a user runs an addon mode via the **Addons** modal, Silica Creator passes:
- `<subcommand> <input_flag> <input_path> --output <output.nofs>`
- `--name <voice_name>` (when non-empty)
- `--vendor <vendor>` (when non-empty)
- `--profile <path/to/profile.png>` (when selected)
- `--background <path/to/background.png>` (when selected)
- `--language <language>` (when non-empty)
- `--export-sfpk` / `--store-llsm` / `--export-project-only` (when checked)

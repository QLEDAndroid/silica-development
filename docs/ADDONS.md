# Silica Studio Addon SDK & Developer Guide

Silica Studio uses a **strictly decoupled, open-source external addon architecture**. Anyone can build, share, and install custom voicebank importers, preprocessors, or converters in **any language** (Python, Rust, C/C++, Go, C#, etc.) without modifying or recompiling Silica Studio itself.

---

## 1. How Addon Discovery Works
At startup—and whenever a user clicks **Addons -> Reload**—Silica Studio (`src/addons.rs`) scans the `addons/` folder next to `silica-studio.exe` (or the current working directory):

```text
Silica-Studio/
├── silica-studio.exe
└── addons/
    ├── silica-importers/
    │   ├── addon.json
    │   └── silica_exp_importers.py
    └── my-custom-addon/
        ├── addon.json
        └── my_tool.exe          # or my_script.py
```

Every subfolder inside `addons/` that contains a valid `addon.json` is automatically registered in the **External Addons** window (deduplicated by `id`, sorted alphabetically by `name`).

---

## 2. `addon.json` Manifest Schema

Create an `addon.json` file in your addon folder:

```json
{
  "id": "my-custom-importer",
  "name": "My Custom Importer",
  "version": "1.0.0",
  "description": "Imports .myformat voicebanks into SynthV R2 STD (.nofs / .sfpk).",
  "runner": "python",
  "entry": "main.py",
  "modes": [
    {
      "id": "import_file",
      "label": "Import .myformat File",
      "subcommand": "import",
      "input_flag": "--input",
      "input_kind": "file",
      "file_filter_name": "MyFormat Bank (.myformat)",
      "file_filter_exts": ["myformat"],
      "extra_args": []
    },
    {
      "id": "import_folder",
      "label": "Import Folder Project",
      "subcommand": "import-dir",
      "input_flag": "--input-dir",
      "input_kind": "dir",
      "file_filter_name": "",
      "file_filter_exts": [],
      "extra_args": ["--strict"]
    }
  ]
}
```

### Top-Level Fields
| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `id` | `string` | Yes | Unique slug for your addon (e.g., `"my-custom-importer"`). |
| `name` | `string` | Yes | Human-readable display name shown in the Addon dropdown. |
| `version` | `string` | Yes | SemVer string (e.g., `"1.0.0"`). |
| `description` | `string` | Yes | Short summary displayed below the selector. |
| `runner` | `string` | Yes | `"python"` (runs `python <entry>` on Windows / `python3 <entry>` on Linux/macOS) or `"exe"` (executes `<entry>` directly as a native binary). |
| `entry` | `string` | Yes | Path to the entry script or executable, relative to your addon folder. |
| `modes` | `array` | Yes | One or more runnable modes shown in the Mode dropdown. |

### `modes[]` Fields
| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `id` | `string` | Yes | Unique mode identifier within this addon. |
| `label` | `string` | Yes | Label shown in the Mode dropdown. |
| `subcommand` | `string` | Yes | First positional argument passed to your entry script/binary. |
| `input_flag` | `string` | Yes | CLI flag preceding the user's chosen input path (e.g., `"--input"`, `"--ddi"`, `"--input-dir"`). |
| `input_kind` | `string` | Yes | `"file"` (opens a file picker) or `"dir"` (opens a folder picker). |
| `file_filter_name` | `string` | No | Display label for the file picker filter (used when `input_kind` is `"file"`). |
| `file_filter_exts` | `string[]` | No | Allowed extensions without leading dots (e.g., `["ddi"]`, `["zip", "wav"]`). |
| `extra_args` | `string[]` | No | Optional fixed CLI flags always appended for this mode. |

---

## 3. Exact CLI & Environment Contract

When the user clicks **Run Addon**, Silica Studio executes your entry point asynchronously with:
- **Working directory (`cwd`)**: Your addon folder (`addons/<your-addon>/`).
- **Environment variables**:
  - `PYTHONUNBUFFERED=1` (ensures live log streaming for Python addons).
  - `TEMP`, `TMP`, `TMPDIR`: Set to the user's chosen **Temp Dir** if specified in the UI (recommended for staging large WAV/intermediate files on a fast drive).
- **Command-line arguments** (in this exact order):

```text
<runner> <entry> <mode.subcommand> <mode.input_flag> <INPUT_PATH>   --output <OUTPUT_NOFS_PATH>   [--name <VOICE_NAME>]   [--language <auto|japanese|english|mandarin>]   [...mode.extra_args]   [--export-sfpk]   [--store-llsm]
```

> **Tip**: Always accept unknown or optional flags gracefully (e.g., `argparse` with `--name`, `--language`, `--export-sfpk`, `--store-llsm`) so your addon stays forward-compatible as Silica Studio adds new UI toggles.

### Logging & Exit Codes
- **Live Progress**: Everything printed to `stdout` is streamed line-by-line to Silica Studio's console prefixed with `[Addon]`, and `stderr` is streamed with `[Addon:err]`. Flush output (`flush=True` in Python) for real-time progress updates.
- **Success**: Exit with status code `0`. Silica Studio logs `Finished cleanly -> <output_path>`.
- **Failure**: Print a clear error message and exit with any non-zero status code.

---

## 4. Building a Minimal Addon (5-Minute Quickstart)

See the working template in `addons/examples/hello-addon/`:

1. Copy `addons/examples/hello-addon/` to `addons/my-addon/`.
2. Edit `addon.json` with your `id`, `name`, `runner`, `entry`, and `modes`.
3. Implement your CLI handler in `main.py` (or compile a standalone Rust/C++/Go `.exe` and set `"runner": "exe"`).
4. In Silica Studio, open **Addons** in the top toolbar and click **Reload**.

### Calling Silica's Core R2 STD Builder from Python Addons
If your addon converts an external format into clean `.wav` + `.lab` phrases, you can invoke Silica's donor-free R2 STD builder (`silica_r2_builder.py`) to handle DSP analysis, scratch UDE fitting, `.nofs` v10 serialization, and `.sfpk` packaging automatically—so your addon only has to focus on parsing and aligning your source format.

---

## 5. Packaging & Sharing Your Open-Source Addon
To distribute your addon to other Silica Studio users:
1. Package your folder as a `.zip` with the structure `addons/<your-addon-id>/addon.json` at the root of the archive.
2. Users simply extract your `.zip` next to `silica-studio.exe` and click **Addons -> Reload**.
3. For zero-dependency Windows distribution, consider compiling your addon into a single `.exe` (Rust, Go, C++, or PyInstaller) and setting `"runner": "exe"`.

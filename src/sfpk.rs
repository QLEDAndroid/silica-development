use serde_json::json;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::CompressionMethod;

pub fn pack_sfpk(
    nofs_bytes: &[u8],
    out_sfpk_path: &Path,
    voice_name: &str,
    voice_version: &str,
    profile_png: Option<&Path>,
    background_png: Option<&Path>,
) -> Result<usize, String> {
    let profile_bytes = profile_png
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok());
    let bg_bytes = background_png
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok());

    let cfg = json!({
        "name": voice_name,
        "version": voice_version,
        "profile": profile_bytes.is_some(),
        "background": bg_bytes.is_some(),
        "model_types": [],
        "models": [],
        "phonesets": [],
        "translations": ""
    });
    let cfg_bytes = serde_json::to_vec_pretty(&cfg).map_err(|e| e.to_string())?;

    let file = File::create(out_sfpk_path).map_err(|e| format!("Failed to create .sfpk: {e}"))?;
    let mut zw = zip::ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

    zw.start_file("config.json", opts).map_err(|e| e.to_string())?;
    zw.write_all(&cfg_bytes).map_err(|e| e.to_string())?;

    zw.start_file("voice.nofs", opts).map_err(|e| e.to_string())?;
    zw.write_all(nofs_bytes).map_err(|e| e.to_string())?;

    if let Some(pb) = profile_bytes {
        zw.start_file("profile.png", opts).map_err(|e| e.to_string())?;
        zw.write_all(&pb).map_err(|e| e.to_string())?;
    }
    if let Some(bb) = bg_bytes {
        zw.start_file("background.png", opts).map_err(|e| e.to_string())?;
        zw.write_all(&bb).map_err(|e| e.to_string())?;
    }

    zw.finish().map_err(|e| e.to_string())?;
    let sz = std::fs::metadata(out_sfpk_path).map(|m| m.len() as usize).unwrap_or(0);
    Ok(sz)
}

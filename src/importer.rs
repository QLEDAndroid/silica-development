use crate::dsp::{CoderTables, F_NYQ, HOP_SAMPLES, SAMPLE_RATE};
use crate::nofs::{lcg_xor_bytes, NOFS_MAGIC, NOFS_PAGE_SIZE, NOFS_TYPE_PLAINTEXT, NOFS_TYPE_TABLE_HEADER};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::Sender;

pub enum ImportEvent {
    Log(String),
    Progress(f32),
    Finished(Result<PathBuf, String>),
}

struct ParsedNofsEntry {
    entry_type: u16,
    data: Vec<u8>,
    table_item_offsets: Vec<u64>,
}

fn parse_nofs_entries(raw: &[u8]) -> Result<HashMap<Vec<u8>, ParsedNofsEntry>, String> {
    if raw.len() < 16 + NOFS_PAGE_SIZE {
        return Err("File too small to be a valid .nofs archive.".into());
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    if magic != NOFS_MAGIC {
        return Err(format!("Invalid .nofs magic: 0x{magic:08x}"));
    }

    let mut entry_offsets: Vec<u64> = Vec::new();
    let mut hdr_off: u64 = 16;
    let mut guard = 0usize;
    while hdr_off != 0 && (hdr_off as usize) + NOFS_PAGE_SIZE <= raw.len() && guard < 1024 {
        guard += 1;
        let p = hdr_off as usize;
        for j in 0..339 {
            let slot = p + 6 + j * 12;
            let eoff = u64::from_le_bytes(raw[slot + 4..slot + 12].try_into().unwrap());
            if eoff != 0 {
                entry_offsets.push(eoff);
            }
        }
        hdr_off = u64::from_le_bytes(raw[p + 0xFF4..p + 0xFFC].try_into().unwrap());
    }

    let mut map = HashMap::new();
    for eoff in entry_offsets {
        let p = eoff as usize;
        if p + 12 > raw.len() {
            continue;
        }
        let _blk_sz = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
        let etype = u16::from_le_bytes(raw[p + 4..p + 6].try_into().unwrap());
        let nlen = u16::from_le_bytes(raw[p + 6..p + 8].try_into().unwrap()) as usize;
        if p + 8 + nlen + 4 > raw.len() {
            continue;
        }
        let name = raw[p + 8..p + 8 + nlen].to_vec();
        let dsz = u32::from_le_bytes(raw[p + 8 + nlen..p + 12 + nlen].try_into().unwrap()) as usize;
        let dstart = p + 12 + nlen;
        if etype == NOFS_TYPE_PLAINTEXT {
            if dstart + dsz <= raw.len() {
                map.insert(
                    name,
                    ParsedNofsEntry {
                        entry_type: etype,
                        data: raw[dstart..dstart + dsz].to_vec(),
                        table_item_offsets: Vec::new(),
                    },
                );
            }
        } else if etype == NOFS_TYPE_TABLE_HEADER && dstart + 8 <= raw.len() {
            let mut tpage = u64::from_le_bytes(raw[dstart..dstart + 8].try_into().unwrap());
            let mut items = Vec::new();
            let mut tguard = 0usize;
            while tpage != 0 && (tpage as usize) + NOFS_PAGE_SIZE <= raw.len() && tguard < 4096 {
                tguard += 1;
                let tp = tpage as usize;
                for j in 0..509 {
                    let ioff = u64::from_le_bytes(raw[tp + 6 + j * 8..tp + 14 + j * 8].try_into().unwrap());
                    if ioff != 0 {
                        items.push(ioff);
                    }
                }
                tpage = u64::from_le_bytes(raw[tp + 0xFF4..tp + 0xFFC].try_into().unwrap());
            }
            map.insert(
                name,
                ParsedNofsEntry {
                    entry_type: etype,
                    data: Vec::new(),
                    table_item_offsets: items,
                },
            );
        }
    }
    Ok(map)
}

fn decode_feff_strings(blob: &[u8]) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    if blob.len() < 8 {
        return out;
    }
    let magic = u32::from_le_bytes(blob[0..4].try_into().unwrap());
    if magic != 0x0000_FEFF {
        return out;
    }
    let nrows = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let mut off = 8usize;
    for _ in 0..nrows {
        if off + 10 > blob.len() {
            break;
        }
        let tag = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
        let klen = u16::from_le_bytes(blob[off + 8..off + 10].try_into().unwrap()) as usize;
        off += 10;
        if off + klen + 4 > blob.len() {
            break;
        }
        let key = String::from_utf8_lossy(&lcg_xor_bytes(&blob[off..off + klen])).to_string();
        off += klen;
        let vcnt = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if tag == 0 || tag == 3 {
            let mut vals = Vec::with_capacity(vcnt);
            for _ in 0..vcnt {
                if off + 2 > blob.len() {
                    break;
                }
                let slen = u16::from_le_bytes(blob[off..off + 2].try_into().unwrap()) as usize;
                off += 2;
                if off + slen > blob.len() {
                    break;
                }
                vals.push(String::from_utf8_lossy(&blob[off..off + slen]).to_string());
                off += slen;
            }
            out.entry(key).or_insert_with(Vec::new).extend(vals);
        } else if tag == 1 {
            off += vcnt * 8;
        } else if tag == 2 {
            off += vcnt * 4;
        } else {
            break;
        }
    }
    out
}

fn decode_txt_segments(blob: &[u8]) -> Vec<(f64, String)> {
    let mut segs = Vec::new();
    if blob.len() < 8 {
        return segs;
    }
    let cnt = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let mut off = 8usize;
    for _ in 0..cnt {
        if off + 11 > blob.len() {
            break;
        }
        let ep = f64::from_le_bytes(blob[off..off + 8].try_into().unwrap());
        let slen = u16::from_le_bytes(blob[off + 9..off + 11].try_into().unwrap()) as usize;
        off += 11;
        if off + slen > blob.len() {
            break;
        }
        let ph = String::from_utf8_lossy(&blob[off..off + slen]).to_string();
        off += slen;
        segs.push((ep, ph));
    }
    segs
}

fn decode_predictor8_64(row: &[u8], low: f32, high: f32) -> Option<[f32; 64]> {
    // Decodes both compressed variable-width AR(2) predictor8 blocks (official/custom .nofs)
    // and uncompressed width==8 (0x88) blocks!
    if row.len() < 17 {
        return None;
    }
    let mut pos = 15usize;
    let mut codes = [0u16; 64];
    codes[0] = u16::from_le_bytes([row[pos], row[pos + 1]]);
    pos += 2;
    let mut tags = 0u8;
    for group in 0..8usize {
        if group % 2 == 0 {
            if pos >= row.len() {
                return None;
            }
            tags = row[pos];
            pos += 1;
        }
        let width = if group % 2 == 0 { tags >> 4 } else { tags & 0x0F } as usize;
        if width > 8 || pos + width > row.len() {
            return None;
        }
        let packed = &row[pos..pos + width];
        pos += width;
        for lane in 0..8usize {
            let mut code = 0i32;
            for bit in 0..width {
                let bit_idx = lane * width + bit;
                code = (code << 1) | (((packed[bit_idx / 8] >> (7 - (bit_idx % 8))) & 1) as i32);
            }
            let i = group * 8 + lane;
            codes[i] = if width == 8 {
                code as u16
            } else {
                let a = (codes[i.saturating_sub(1)] as f32) * f32::from_bits(0x3FD3_3333);
                let b = (codes[i.saturating_sub(2)] as f32) * f32::from_bits(0x3F26_6666);
                let residual = (code >> 1) ^ -(code & 1);
                ((a - b).round() as i32).wrapping_add(residual) as u16
            };
        }
    }
    let delta = high - low;
    let mut out = [0.0f32; 64];
    for i in 0..64 {
        let v = ((codes[i] as f32) * f32::from_bits(0x3B80_8081)) * delta + low;
        out[i] = if v.is_finite() { v } else { -10.0 };
    }
    Some(out)
}

fn resynthesize_lcod_to_wav(raw: &[u8], item_offsets: &[u64], tables: &CoderTables, out_wav: &Path) -> Result<(), String> {
    let n_frames = item_offsets.len();
    let total_samples = n_frames * HOP_SAMPLES;
    let mut pcm = vec![0.0f32; total_samples];
    let mut phase = [0.0f32; 48];
    let mut rng: u32 = 0x1234_5678;

    for (fi, &ioff) in item_offsets.iter().enumerate() {
        let p = ioff as usize;
        if p + 10 > raw.len() {
            continue;
        }
        let blk = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
        if blk < 30 || p + blk > raw.len() {
            continue;
        }
        let row = &raw[p + 6..p + blk - 4];
        if row.len() < 20 {
            continue;
        }
        let voiced = row[0] > 0;
        let f0 = f32::from_le_bytes(row[1..5].try_into().unwrap()).clamp(60.0, 1400.0);
        let cmin = f32::from_le_bytes(row[7..11].try_into().unwrap());
        let cmax = f32::from_le_bytes(row[11..15].try_into().unwrap());
        let Some(sp64) = decode_predictor8_64(row, cmin, cmax) else {
            continue;
        };
        let s0 = fi * HOP_SAMPLES;
        let s1 = (s0 + HOP_SAMPLES).min(total_samples);
        if voiced {
            let nh = ((6500.0 / f0) as usize).clamp(1, 48);
            let mut h_amps = [0.0f32; 48];
            let scale = (f0 * 4.0 / SAMPLE_RATE as f32).sqrt();
            for h in 0..nh {
                let hz = (h + 1) as f32 * f0;
                let bin = ((hz / F_NYQ) * 1024.0).round().clamp(0.0, 1024.0) as usize;
                let mut lv = 0.0f32;
                for k in 0..64 {
                    let w = tables.recon_spec64[k * 1025 + bin];
                    if w != 0.0 {
                        lv += sp64[k] * w;
                    }
                }
                h_amps[h] = lv.clamp(-14.0, 4.0).exp() * scale;
            }
            for s in s0..s1 {
                let mut v = 0.0f32;
                for h in 0..nh {
                    phase[h] += TAU * ((h + 1) as f32 * f0) / SAMPLE_RATE as f32;
                    if phase[h] > TAU {
                        phase[h] -= TAU;
                    }
                    v += h_amps[h] * phase[h].sin();
                }
                pcm[s] = v;
            }
        } else {
            let mean_np: f32 = sp64.iter().sum::<f32>() / 64.0;
            let amp = (mean_np.clamp(-12.0, -2.0).exp() * 0.25).min(0.25);
            for s in s0..s1 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = ((rng >> 16) as f32 / 32768.0) - 1.0;
                pcm[s] = n * amp;
            }
        }
    }

    // Peak-normalize gently to -3 dB if non-silent
    let peak = pcm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let gain = if peak > 1e-4 { (0.70 / peak).min(4.0) } else { 1.0 };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(out_wav, spec).map_err(|e| format!("WAV write error: {e}"))?;
    for v in pcm {
        let q = (v * gain * 32767.0).clamp(-32767.0, 32767.0) as i16;
        w.write_sample(q).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run_nofs_import_async(nofs_path: PathBuf, out_dir: PathBuf, tx: Sender<ImportEvent>) {
    std::thread::spawn(move || {
        let _ = tx.send(ImportEvent::Log(format!("Reading {} ...", nofs_path.display())));
        let raw = match std::fs::read(&nofs_path) {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(ImportEvent::Finished(Err(format!("Failed to read .nofs: {e}"))));
                return;
            }
        };
        let entries = match parse_nofs_entries(&raw) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(ImportEvent::Finished(Err(e)));
                return;
            }
        };
        let Some(x91) = entries.get(b"\x91".as_slice()) else {
            let _ = tx.send(ImportEvent::Finished(Err("Missing root config in .nofs.".into())));
            return;
        };
        let cfg = decode_feff_strings(&x91.data);
        let lang = cfg.get("language").and_then(|v| v.first()).cloned().unwrap_or_else(|| "japanese".into());
        let phoneset = cfg.get("phoneset").and_then(|v| v.first()).cloned().unwrap_or_else(|| "romaji".into());
        let name = entries
            .get(b".name".as_slice())
            .map(|e| String::from_utf8_lossy(&e.data).to_string())
            .unwrap_or_else(|| {
                nofs_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Imported_Voice".into())
            });
        let groups: Vec<String> = cfg
            .get("pt_group")
            .cloned()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                cfg.get("default_group").cloned().unwrap_or_else(|| vec!["C4".into()])
            });

        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(ImportEvent::Finished(Err(format!("Failed to create output folder: {e}"))));
            return;
        }
        let meta = serde_json::json!({
            "name": name,
            "version": "100",
            "language": lang,
            "phoneset": phoneset,
            "default_group": groups.first().cloned().unwrap_or_else(|| "C4".into()),
        });
        let _ = std::fs::write(
            out_dir.join("project.json"),
            serde_json::to_string_pretty(&meta).unwrap_or_default(),
        );

        let tables = CoderTables::new(F_NYQ as f64);
        let mut total_extracted = 0usize;

        for (gi, grp) in groups.iter().enumerate() {
            let g_dir = out_dir.join(grp);
            let _ = std::fs::create_dir_all(&g_dir);
            let mut cat_k = grp.as_bytes().to_vec();
            cat_k.extend_from_slice(&[0x82, 0x93]);
            let unit_names: Vec<String> = entries
                .get(&cat_k)
                .map(|e| decode_feff_strings(&e.data).remove("entries").unwrap_or_default())
                .unwrap_or_default();
            let _ = tx.send(ImportEvent::Log(format!(
                "Importing group '{grp}' ({} units) ...",
                unit_names.len()
            )));
            for (ui_i, uname) in unit_names.iter().enumerate() {
                let mut k_txt = grp.as_bytes().to_vec();
                k_txt.extend_from_slice(&[0x82, 0xA1, 0x82]);
                k_txt.extend_from_slice(uname.as_bytes());
                k_txt.extend_from_slice(&[0x81, b't', b'x', b't']);

                let mut k_lcod = grp.as_bytes().to_vec();
                k_lcod.extend_from_slice(&[0x82, 0xA3, 0x82]);
                k_lcod.extend_from_slice(uname.as_bytes());
                k_lcod.extend_from_slice(&[0x81, b'l', b'c', b'o', b'd']);

                let (Some(e_txt), Some(e_lcod)) = (entries.get(&k_txt), entries.get(&k_lcod)) else {
                    continue;
                };
                let segs = decode_txt_segments(&e_txt.data);
                if segs.is_empty() {
                    continue;
                }
                let stem = format!("unit_{ui_i:04}");
                let wav_p = g_dir.join(format!("{stem}.wav"));
                let lab_p = g_dir.join(format!("{stem}.lab"));
                if resynthesize_lcod_to_wav(&raw, &e_lcod.table_item_offsets, &tables, &wav_p).is_ok() {
                    let mut lab_lines = Vec::with_capacity(segs.len());
                    let mut t0 = 0.0f64;
                    for (t1, ph) in &segs {
                        let a = (t0 * 10_000_000.0).round() as i64;
                        let b = (*t1 * 10_000_000.0).round() as i64;
                        lab_lines.push(format!("{a} {b} {ph}"));
                        t0 = *t1;
                    }
                    let _ = std::fs::write(&lab_p, lab_lines.join("\n") + "\n");
                    total_extracted += 1;
                }
                if ui_i % 25 == 0 {
                    let frac = (gi as f32 + (ui_i as f32 / unit_names.len().max(1) as f32)) / groups.len().max(1) as f32;
                    let _ = tx.send(ImportEvent::Progress(frac.clamp(0.0, 0.99)));
                }
            }
        }
        let _ = tx.send(ImportEvent::Log(format!(
            "Imported {total_extracted} editable take(s) across {} group(s) -> {}",
            groups.len(),
            out_dir.display()
        )));
        let _ = tx.send(ImportEvent::Progress(1.0));
        let _ = tx.send(ImportEvent::Finished(Ok(out_dir)));
    });
}

pub fn run_s5l_import_async(s5l_path: PathBuf, out_dir: PathBuf, tx: Sender<ImportEvent>) {
    std::thread::spawn(move || {
        let _ = tx.send(ImportEvent::Log(format!("Converting R1 .s5l -> editable project via core converter: {}", s5l_path.display())));
        // Locate python/r1_to_r2_std_converter.py next to exe or CWD
        let mut script: Option<PathBuf> = None;
        for base in [
            std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())),
            std::env::current_dir().ok(),
        ]
        .into_iter()
        .flatten()
        {
            for rel in ["python/r1_to_r2_std_converter.py", "r1_to_r2_std_converter.py"] {
                let cand = base.join(rel);
                if cand.is_file() {
                    script = Some(cand);
                    break;
                }
            }
            if script.is_some() {
                break;
            }
        }
        let Some(script_path) = script else {
            let _ = tx.send(ImportEvent::Finished(Err(
                "Could not find python/r1_to_r2_std_converter.py next to Silica Creator for .s5l decoding.".into(),
            )));
            return;
        };
        let _ = std::fs::create_dir_all(&out_dir);
        let temp_nofs = out_dir.join("_s5l_import_stage.nofs");
        let py_bin = if cfg!(target_os = "windows") { "python" } else { "python3" };
        let status = Command::new(py_bin)
            .arg(&script_path)
            .arg("--input")
            .arg(s5l_path.parent().unwrap_or(&s5l_path))
            .arg("--output")
            .arg(&temp_nofs)
            .status();
        match status {
            Ok(st) if st.success() && temp_nofs.is_file() => {
                // Now unpack the staged .nofs into editable WAV+LAB takes and remove temp .nofs
                let _ = tx.send(ImportEvent::Log("Unpacking converted .s5l into editable WAV + LAB takes...".into()));
                run_nofs_import_async(temp_nofs, out_dir, tx);
            }
            Ok(st) => {
                let _ = tx.send(ImportEvent::Finished(Err(format!(".s5l importer exited with status {st}"))));
            }
            Err(e) => {
                let _ = tx.send(ImportEvent::Finished(Err(format!("Failed to launch .s5l helper: {e}"))));
            }
        }
    });
}

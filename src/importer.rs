use rustfft::{num_complex::Complex, FftPlanner};
use crate::dsp::{CoderTables, HOP_SAMPLES, SAMPLE_RATE};
use crate::nofs::{lcg_xor_bytes, NOFS_MAGIC, NOFS_PAGE_SIZE, NOFS_TYPE_PLAINTEXT, NOFS_TYPE_TABLE_HEADER};
use std::collections::{HashMap, HashSet};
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
    col_desc: Vec<u8>,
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
    let mut seen_hdr_pages: HashSet<u64> = HashSet::new();
    let mut hdr_off: u64 = 16;
    while hdr_off != 0 && seen_hdr_pages.len() < 1024 && seen_hdr_pages.insert(hdr_off) {
        let Ok(p) = usize::try_from(hdr_off) else { break; };
        if p.checked_add(NOFS_PAGE_SIZE).map_or(true, |end| end > raw.len()) {
            break;
        }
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
        let Ok(p) = usize::try_from(eoff) else { continue; };
        if p.saturating_add(12) > raw.len() {
            continue;
        }
        let _blk_sz = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
        let etype = u16::from_le_bytes(raw[p + 4..p + 6].try_into().unwrap());
        let nlen = u16::from_le_bytes(raw[p + 6..p + 8].try_into().unwrap()) as usize;
        if p.saturating_add(12).saturating_add(nlen) > raw.len() {
            continue;
        }
        let name = raw[p + 8..p + 8 + nlen].to_vec();
        let dsz = u32::from_le_bytes(raw[p + 8 + nlen..p + 12 + nlen].try_into().unwrap()) as usize;
        let dstart = p + 12 + nlen;
        if etype == NOFS_TYPE_PLAINTEXT {
            if dstart.checked_add(dsz).map_or(false, |end| end <= raw.len()) {
                map.insert(
                    name,
                    ParsedNofsEntry {
                        entry_type: etype,
                        data: raw[dstart..dstart + dsz].to_vec(),
                        col_desc: Vec::new(),
                        table_item_offsets: Vec::new(),
                    },
                );
            }
        } else if etype == NOFS_TYPE_TABLE_HEADER && dstart.checked_add(8).map_or(false, |end| end <= raw.len()) {
            let mut tpage = u64::from_le_bytes(raw[dstart..dstart + 8].try_into().unwrap());
            let col_desc = if dsz > 8 && dstart.checked_add(dsz).map_or(false, |end| end <= raw.len()) {
                raw[dstart + 8..dstart + dsz].to_vec()
            } else {
                Vec::new()
            };
            let mut items = Vec::new();
            let mut seen_tpages: HashSet<u64> = HashSet::new();
            while tpage != 0 && seen_tpages.len() < 4096 && seen_tpages.insert(tpage) {
                let Ok(tp) = usize::try_from(tpage) else { break; };
                if tp.checked_add(NOFS_PAGE_SIZE).map_or(true, |end| end > raw.len()) {
                    break;
                }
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
                    col_desc,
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
        if off.saturating_add(10) > blob.len() {
            break;
        }
        let tag = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
        let klen = u16::from_le_bytes(blob[off + 8..off + 10].try_into().unwrap()) as usize;
        off += 10;
        if off.saturating_add(klen).saturating_add(4) > blob.len() {
            break;
        }
        let key = String::from_utf8_lossy(&lcg_xor_bytes(&blob[off..off + klen])).to_string();
        off += klen;
        let vcnt = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if tag == 0 || tag == 3 {
            let mut vals = Vec::with_capacity(vcnt.min(1024));
            for _ in 0..vcnt {
                if off.saturating_add(2) > blob.len() {
                    break;
                }
                let slen = u16::from_le_bytes(blob[off..off + 2].try_into().unwrap()) as usize;
                off += 2;
                if off.saturating_add(slen) > blob.len() {
                    break;
                }
                vals.push(String::from_utf8_lossy(&blob[off..off + slen]).to_string());
                off += slen;
            }
            out.entry(key).or_insert_with(Vec::new).extend(vals);
        } else if tag == 1 {
            off = off.saturating_add(vcnt.saturating_mul(8));
        } else if tag == 2 {
            off = off.saturating_add(vcnt.saturating_mul(4));
        } else {
            break;
        }
    }
    out
}

fn decode_feff_f64(blob: &[u8]) -> HashMap<String, Vec<f64>> {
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
        if off.saturating_add(10) > blob.len() {
            break;
        }
        let tag = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap());
        let klen = u16::from_le_bytes(blob[off + 8..off + 10].try_into().unwrap()) as usize;
        off += 10;
        if off.saturating_add(klen).saturating_add(4) > blob.len() {
            break;
        }
        let key = String::from_utf8_lossy(&lcg_xor_bytes(&blob[off..off + klen])).to_string();
        off += klen;
        let vcnt = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if tag == 0 || tag == 3 {
            for _ in 0..vcnt {
                if off.saturating_add(2) > blob.len() {
                    break;
                }
                let slen = u16::from_le_bytes(blob[off..off + 2].try_into().unwrap()) as usize;
                off += 2;
                if off.saturating_add(slen) > blob.len() {
                    break;
                }
                off += slen;
            }
        } else if tag == 1 {
            let mut vals = Vec::with_capacity(vcnt.min(1024));
            for _ in 0..vcnt {
                if off.saturating_add(8) > blob.len() {
                    break;
                }
                vals.push(f64::from_le_bytes(blob[off..off + 8].try_into().unwrap()));
                off += 8;
            }
            out.entry(key).or_insert_with(Vec::new).extend(vals);
        } else if tag == 2 {
            off = off.saturating_add(vcnt.saturating_mul(4));
        } else {
            break;
        }
    }
    out
}

fn extract_nofs_hop_and_sr(x91_data: &[u8]) -> (usize, usize) {
    let f64s = decode_feff_f64(x91_data);
    for key in ["voc_thop", "ac_thop"] {
        if let Some(thop) = f64s.get(key) {
            if thop.len() >= 2 && thop[0].is_finite() && thop[1].is_finite() {
                let hop = (thop[0].round() as usize).clamp(64, 2048);
                let sr = (thop[1].round() as usize).clamp(16000, 96000);
                return (hop, sr);
            }
        }
    }
    (HOP_SAMPLES, SAMPLE_RATE)
}

fn is_pure_pitch_group_name(name: &str) -> bool {
    let b = name.trim().as_bytes();
    if b.len() < 2 || b.len() > 3 {
        return false;
    }
    let note_ok = matches!(b[0], b'A'..=b'G' | b'a'..=b'g');
    if !note_ok {
        return false;
    }
    if b.len() == 2 {
        b[1].is_ascii_digit()
    } else {
        matches!(b[1], b'#' | b's' | b'S' | b'b' | b'B') && b[2].is_ascii_digit()
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn discover_nofs_groups(
    cfg: &HashMap<String, Vec<String>>,
    entries: &HashMap<Vec<u8>, ParsedNofsEntry>,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let push_unique = |out: &mut Vec<String>, g: &str| {
        let t = g.trim();
        if !t.is_empty()
            && t != "singing"
            && !t.starts_with('.')
            && !t.contains('/')
            && !t.contains('\\')
            && !out.iter().any(|x| x == t)
        {
            out.push(t.to_string());
        }
    };

    for key in ["pt_group", "group_priority", "groups", "vc_group", "vocal_modes"] {
        if let Some(vals) = cfg.get(key) {
            for g in vals {
                for part in g.split(',') {
                    push_unique(&mut out, part);
                }
            }
        }
    }
    if let Some(gmap) = cfg.get("group_mapdir") {
        // Official R2 STD group_mapdir rows are 3-tuples [label, dir, source_subdir]
        let stride = if gmap.len() % 3 == 0 { 3 } else { 2 };
        for chunk in gmap.chunks(stride) {
            if chunk.len() >= 2 {
                push_unique(&mut out, &chunk[1]);
            }
        }
    }
    if let Some(dot_groups) = entries.get(b".groups".as_slice()) {
        let txt = String::from_utf8_lossy(&dot_groups.data);
        for part in txt.split(',') {
            push_unique(&mut out, part);
        }
    }

    // Full archive key scan: catch EVERY pitch & voice-color group present in the .nofs
    // regardless of whether it was listed in pt_group / group_priority / group_mapdir!
    let mut archive_groups: Vec<String> = Vec::new();
    for k in entries.keys() {
        let prefix_opt = if k.len() > 2 && (k.ends_with(&[0x82, 0x93]) || k.ends_with(&[b'/', 0x93])) {
            Some(&k[..k.len() - 2])
        } else if let Some(pos) = find_subslice(k, &[0x82, 0xA3, 0x82]) {
            if pos > 0 { Some(&k[..pos]) } else { None }
        } else if let Some(pos) = find_subslice(k, &[b'/', 0xA3, b'/']) {
            if pos > 0 { Some(&k[..pos]) } else { None }
        } else {
            None
        };
        if let Some(pref) = prefix_opt {
            if let Ok(gname) = std::str::from_utf8(pref) {
                let t = gname.trim();
                if !t.is_empty() && !t.starts_with('.') && !archive_groups.iter().any(|x| x == t) {
                    archive_groups.push(t.to_string());
                }
            }
        }
    }
    archive_groups.sort();
    for g in archive_groups {
        push_unique(&mut out, &g);
    }

    if out.is_empty() {
        if let Some(dg) = cfg.get("default_group") {
            for g in dg {
                push_unique(&mut out, g);
            }
        }
    }
    if out.is_empty() {
        out.push("C4".to_string());
    }
    out
}

fn collect_group_unit_names(
    grp: &str,
    entries: &HashMap<Vec<u8>, ParsedNofsEntry>,
) -> Vec<String> {
    // 1. Try official [0x82, 0x93] and Silica [b'/', 0x93] catalog entries
    for sep in [0x82u8, b'/'] {
        let mut cat_k = grp.as_bytes().to_vec();
        cat_k.push(sep);
        cat_k.push(0x93);
        if let Some(e) = entries.get(&cat_k) {
            if let Some(list) = decode_feff_strings(&e.data).remove("entries") {
                let cleaned: Vec<String> = list.into_iter().filter(|s| !s.trim().is_empty()).collect();
                if !cleaned.is_empty() {
                    return cleaned;
                }
            }
        }
    }
    // 2. Fallback: scan <grp>/<0xA3>/<unit>.lcod keys directly
    let mut found: Vec<String> = Vec::new();
    let pref_off: Vec<u8> = [grp.as_bytes(), &[0x82, 0xA3, 0x82]].concat();
    let pref_sil: Vec<u8> = [grp.as_bytes(), &[b'/', 0xA3, b'/']].concat();
    let suf_off: &[u8] = &[0x81, b'l', b'c', b'o', b'd'];
    let suf_sil: &[u8] = b".lcod";
    for k in entries.keys() {
        let rest = if let Some(r) = k.strip_prefix(pref_off.as_slice()) {
            r.strip_suffix(suf_off)
        } else if let Some(r) = k.strip_prefix(pref_sil.as_slice()) {
            r.strip_suffix(suf_sil)
        } else {
            None
        };
        if let Some(ub) = rest {
            if let Ok(u) = std::str::from_utf8(ub) {
                if !u.is_empty() && !found.iter().any(|x| x == u) {
                    found.push(u.to_string());
                }
            }
        }
    }
    found.sort();
    found
}

fn lookup_unit_txt_and_lcod<'a>(
    grp: &str,
    uname: &str,
    entries: &'a HashMap<Vec<u8>, ParsedNofsEntry>,
) -> Option<(&'a ParsedNofsEntry, &'a ParsedNofsEntry)> {
    for (sep, dot) in [(0x82u8, 0x81u8), (b'/', b'.')] {
        let mut k_txt = grp.as_bytes().to_vec();
        k_txt.extend_from_slice(&[sep, 0xA1, sep]);
        k_txt.extend_from_slice(uname.as_bytes());
        k_txt.extend_from_slice(&[dot, b't', b'x', b't']);

        let mut k_lcod = grp.as_bytes().to_vec();
        k_lcod.extend_from_slice(&[sep, 0xA3, sep]);
        k_lcod.extend_from_slice(uname.as_bytes());
        k_lcod.extend_from_slice(&[dot, b'l', b'c', b'o', b'd']);

        if let (Some(e_txt), Some(e_lcod)) = (entries.get(&k_txt), entries.get(&k_lcod)) {
            return Some((e_txt, e_lcod));
        }
    }
    None
}

fn lookup_unit_llsm<'a>(
    grp: &str,
    uname: &str,
    entries: &'a HashMap<Vec<u8>, ParsedNofsEntry>,
) -> Option<&'a ParsedNofsEntry> {
    for (sep, dot) in [(0x82u8, 0x81u8), (b'/', b'.')] {
        let mut k_llsm = grp.as_bytes().to_vec();
        k_llsm.extend_from_slice(&[sep, 0xA2, sep]);
        k_llsm.extend_from_slice(uname.as_bytes());
        k_llsm.extend_from_slice(&[dot, b'l', b'l', b's', b'm']);
        if let Some(e) = entries.get(&k_llsm) {
            if !e.table_item_offsets.is_empty() {
                return Some(e);
            }
        }
    }
    None
}

fn decode_txt_segments(blob: &[u8]) -> Vec<(f64, String)> {
    let mut segs = Vec::new();
    if blob.len() < 8 {
        return segs;
    }
    let cnt = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let mut off = 8usize;
    for _ in 0..cnt {
        if off.saturating_add(11) > blob.len() {
            break;
        }
        let ep = f64::from_le_bytes(blob[off..off + 8].try_into().unwrap());
        let slen = u16::from_le_bytes(blob[off + 9..off + 11].try_into().unwrap()) as usize;
        off += 11;
        if off.saturating_add(slen) > blob.len() {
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
                ((a - b).round() as i32).wrapping_add(residual).clamp(0, 255) as u16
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

fn is_windows_reserved_name(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or(name);
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    )
}

fn sanitize_fs_component(raw: &str, fallback: &str) -> String {
    let mut cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    cleaned = cleaned.trim_matches(|c| c == '.' || c == ' ').to_string();
    if cleaned.is_empty() || cleaned.chars().all(|c| c == '_') {
        return fallback.to_string();
    }
    if is_windows_reserved_name(&cleaned) {
        cleaned.insert(0, '_');
    }
    cleaned
}

fn sanitize_reclist_stem(segs: &[(f64, String)], idx: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (_, ph) in segs {
        let cleaned: String = ph
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !cleaned.is_empty() {
            parts.push(cleaned);
        }
    }
    let joined = parts.join("-");
    let trimmed = if joined.len() > 64 {
        joined[..64].trim_end_matches('-').to_string()
    } else {
        joined
    };
    if trimmed.is_empty() {
        format!("unit_{idx:04}")
    } else {
        format!("{trimmed}_{idx}")
    }
}

fn decode_bap5_tail(row: &[u8]) -> [f32; 5] {
    if row.len() < 13 {
        return [0.05, 0.25, 0.60, 0.85, 0.96];
    }
    let off = row.len() - 13;
    let bmin = f32::from_le_bytes(row[off..off + 4].try_into().unwrap());
    let bmax = f32::from_le_bytes(row[off + 4..off + 8].try_into().unwrap());
    if !bmin.is_finite() || !bmax.is_finite() || bmax < bmin {
        return [0.05, 0.25, 0.60, 0.85, 0.96];
    }
    let is_log_np = bmax <= 0.0 && bmin < -0.5;
    let mut out = [0.0f32; 5];
    for k in 0..5 {
        let u = row[off + 8 + k] as f32 / 255.0;
        let v = bmin + u * (bmax - bmin);
        out[k] = if is_log_np {
            v.clamp(-14.0, 0.0).exp().clamp(0.0, 1.0)
        } else {
            v.clamp(0.0, 1.0)
        };
    }
    out
}

#[inline]
fn interp_bap5(bap5: &[f32; 5], hz: f32) -> f32 {
    // Clean 5-band aperiodicity centers keeping 1-3.5 kHz vowel formants harmonic and clear
    const CENTERS_HZ: [f32; 5] = [1000.0, 4000.0, 8000.0, 12000.0, 18000.0];
    if hz <= CENTERS_HZ[0] {
        return bap5[0].clamp(0.0, 1.0);
    }
    if hz >= CENTERS_HZ[4] {
        return bap5[4].clamp(0.0, 1.0);
    }
    for i in 0..4 {
        if hz <= CENTERS_HZ[i + 1] {
            let t = (hz - CENTERS_HZ[i]) / (CENTERS_HZ[i + 1] - CENTERS_HZ[i]);
            return (bap5[i] + (bap5[i + 1] - bap5[i]) * t).clamp(0.0, 1.0);
        }
    }
    bap5[4].clamp(0.0, 1.0)
}

fn parse_lcod_rd_range(col_desc: &[u8]) -> (f32, f32) {
    if col_desc.len() < 2 {
        return (0.0, 5.0);
    }
    let ncols = u16::from_le_bytes(col_desc[0..2].try_into().unwrap()) as usize;
    let mut off = 2usize;
    for c in 0..ncols.min(8) {
        if off + 2 > col_desc.len() { break; }
        let b0 = col_desc[off];
        let b1 = col_desc[off + 1];
        off += 2;
        if (b0 & 1) != 0 {
            if off + 4 > col_desc.len() { break; }
            off += 4;
        }
        if (b1 & 0x10) != 0 {
            if off + 8 > col_desc.len() { break; }
            let lo = f32::from_le_bytes(col_desc[off..off + 4].try_into().unwrap());
            let hi = f32::from_le_bytes(col_desc[off + 4..off + 8].try_into().unwrap());
            off += 8;
            if c == 2 && lo.is_finite() && hi.is_finite() && hi > lo {
                return (lo, hi);
            }
        }
    }
    (0.0, 5.0)
}

const MAX_RESYNTH_FRAMES: usize = 120_000; // ~10 minutes per take at 5 ms hop

fn resynthesize_lcod_to_wav(raw: &[u8], col_desc: &[u8], item_offsets: &[u64], tables: &CoderTables, hop_samples: usize, sample_rate: usize, out_wav: &Path) -> Result<(), String> {
    let (rd_min, rd_max) = parse_lcod_rd_range(col_desc);
    let n_frames = item_offsets.len().min(MAX_RESYNTH_FRAMES);
    if n_frames == 0 {
        return Err("Empty LCOD table".into());
    }
    let total_samples = n_frames
        .checked_mul(hop_samples)
        .ok_or_else(|| "LCOD frame count overflow".to_string())?;
    let f_nyq = sample_rate as f32 * 0.5;
    let mut pcm = vec![0.0f32; total_samples];

    // High-fidelity libllsm2 minimum-phase cepstral harmonic synthesis (up to 20 kHz / 180 harmonics)
    // + 1024-pt OLA IFFT noise vocoder with smooth f0/phase/bap5 interpolation & voiced/unvoiced crossfade
    const MAX_H: usize = 180;
    const CEP_FFT: usize = 2048;
    const NOISE_FFT: usize = 1024;

    let mut phi0 = 0.0f64;
    let mut prev_f0 = 220.0f32;
    let mut prev_voiced = false;
    let mut prev_nh = 0usize;
    let mut prev_amps = [0.0f32; MAX_H];
    let mut prev_minphase = [0.0f32; MAX_H];
    let mut rng: u32 = 0x1234_5678;

    let mut planner = FftPlanner::<f32>::new();
    let cep_ifft = planner.plan_fft_inverse(CEP_FFT);
    let cep_fft = planner.plan_fft_forward(CEP_FFT);
    let noise_ifft = planner.plan_fft_inverse(NOISE_FFT);

    let mut cep_buf = vec![Complex::new(0.0f32, 0.0f32); CEP_FFT];
    let ola_win: Vec<f32> = (0..NOISE_FFT)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / NOISE_FFT as f32).cos())
        .collect();
    let mut nbuf = vec![Complex::new(0.0f32, 0.0f32); NOISE_FFT];

    // Balanced OLA Hann noise scale: clean crisp consonants without burying voiced vowels in hiss
    let ola_gain = (hop_samples as f32 / (0.375 * NOISE_FFT as f32)).sqrt();
    let voiced_noise_scale = (0.24 / (NOISE_FFT as f32).sqrt()) * ola_gain;
    let unvoiced_noise_scale = (0.58 / (NOISE_FFT as f32).sqrt()) * ola_gain;

    for (fi, &ioff) in item_offsets.iter().take(n_frames).enumerate() {
        let parsed = (|| -> Option<(bool, f32, f32, [f32; 64], [f32; 5])> {
            let p = usize::try_from(ioff).ok()?;
            if p.checked_add(10)? > raw.len() {
                return None;
            }
            let blk = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
            if blk < 30 || p.checked_add(blk)? > raw.len() {
                return None;
            }
            let tail = u32::from_le_bytes(raw[p + blk - 4..p + blk].try_into().unwrap()) as usize;
            let row_end = if tail == blk { p + blk - 4 } else { p + blk };
            let row = &raw[p + 6..row_end];
            if row.len() < 20 {
                return None;
            }
            let voiced = row[0] > 0;
            let f0 = f32::from_le_bytes(row[1..5].try_into().unwrap()).clamp(60.0, 1400.0);
            let rd = (rd_min + (u16::from_le_bytes([row[5], row[6]]) as f32 / 65535.0) * (rd_max - rd_min)).clamp(0.05, 2.95);
            let cmin = f32::from_le_bytes(row[7..11].try_into().unwrap());
            let cmax = f32::from_le_bytes(row[11..15].try_into().unwrap());
            let sp64 = decode_predictor8_64(row, cmin, cmax)?;
            let bap5 = decode_bap5_tail(row);
            Some((voiced, f0, rd, sp64, bap5))
        })();
        let (voiced, f0, rd, sp64, bap5) = parsed.unwrap_or((false, prev_f0, 1.0, [-14.0; 64], [0.99; 5]));

        // Reconstruct 1025-bin log-amplitude spectrum & exact causal minimum-phase vocal tract response
        let mut log_mag1025 = [-14.0f32; 1025];
        let mut mag1025 = [0.0f32; 1025];
        let mut max_mag = 0.0f32;
        for bin in 0..1025 {
            let mut lv = 0.0f32;
            for k in 0..64 {
                let w = tables.recon_spec64[k * 1025 + bin];
                if w != 0.0 {
                    lv += sp64[k] * w;
                }
            }
            let log_v = lv.clamp(-14.0, 4.0);
            log_mag1025[bin] = log_v;
            let m = log_v.exp();
            mag1025[bin] = m;
            if m > max_mag {
                max_mag = m;
            }
            cep_buf[bin] = Complex::new(log_v, 0.0);
            if bin > 0 && bin < 1024 {
                cep_buf[CEP_FFT - bin] = Complex::new(log_v, 0.0);
            }
        }

        let s0 = fi * hop_samples;
        let s1 = (s0 + hop_samples).min(total_samples);
        let hop_len = (s1 - s0).max(1) as f32;

        // Silence gate: keep true sil frames dead-quiet (below -72 dB)
        let is_silent = max_mag < 2.5e-4;
        let cur_voiced = voiced && !is_silent;

        let mut cur_amps = [0.0f32; MAX_H];
        let mut cur_minphase = [0.0f32; MAX_H];
        let nh = if cur_voiced {
            (((f_nyq * 0.92).min(20000.0) / f0) as usize).clamp(1, MAX_H)
        } else {
            0
        };

        if cur_voiced {
            // Causal real cepstrum -> exact Hilbert minimum phase in cep_buf[bin].im
            cep_ifft.process(&mut cep_buf);
            let inv_n = 1.0f32 / CEP_FFT as f32;
            cep_buf[0] = Complex::new(cep_buf[0].re * inv_n, 0.0);
            for q in 1..1024 {
                cep_buf[q] = Complex::new(cep_buf[q].re * (2.0 * inv_n), 0.0);
            }
            cep_buf[1024] = Complex::new(cep_buf[1024].re * inv_n, 0.0);
            for q in 1025..CEP_FFT {
                cep_buf[q] = Complex::new(0.0, 0.0);
            }
            cep_fft.process(&mut cep_buf);

            let scale = (f0 * 4.0 / sample_rate as f32).sqrt();
            for h in 0..nh {
                let k = (h + 1) as f32;
                let hz = k * f0;
                let fbin = ((hz / f_nyq) * 1024.0).clamp(0.0, 1023.999);
                let b0 = fbin as usize;
                let b1 = (b0 + 1).min(1024);
                let frac = fbin - b0 as f32;
                // Sub-bin log-magnitude & minimum-phase linear interpolation (zero zipper noise)
                let lv = log_mag1025[b0] + (log_mag1025[b1] - log_mag1025[b0]) * frac;
                let mp = cep_buf[b0].im + (cep_buf[b1].im - cep_buf[b0].im) * frac;
                let bap_raw = interp_bap5(&bap5, hz);
                // Protect core vowel formants (< 3 kHz) from excessive aperiodicity damping
                let bap_cap = if hz < 2500.0 { 0.35 } else if hz < 4500.0 { 0.65 } else { 0.95 };
                let rd_breath = ((rd - 1.65) * 0.16).clamp(0.0, 0.30) * (hz / 6500.0).clamp(0.0, 1.0);
                let bap = bap_raw.max(rd_breath).clamp(0.0, bap_cap);
                let h_weight = (1.0 - bap * bap).clamp(0.0, 1.0).sqrt();
                // Keep exact minimum-phase + natural glottal phase (-pi/2) across all vowel formants (0..4.5 kHz);
                // apply only very gentle high-band dispersion above 4.5 kHz so low-pitched takes stay clear and focused.
                let u_disp = ((hz - 4500.0) / 4500.0).clamp(0.0, 1.0);
                let w_disp = u_disp * u_disp * (3.0 - 2.0 * u_disp) * 0.35;
                let weyl = (k * k * 0.618_034_f32 + k * 0.381_966_f32).fract();
                let disp_phase = (weyl * 2.0 - 1.0) * std::f32::consts::PI;
                let glottal_phase = -std::f32::consts::FRAC_PI_2;
                cur_amps[h] = lv.exp() * scale * h_weight;
                cur_minphase[h] = mp + glottal_phase + w_disp * disp_phase;
            }
        }

        // Smooth voiced<->unvoiced transitions & linear f0 glide across the 5 ms hop
        let f0_start = if prev_voiced { prev_f0 } else { f0 };
        let f0_end = if cur_voiced { f0 } else { f0_start };
        if !prev_voiced && cur_voiced {
            prev_minphase = cur_minphase;
        } else if cur_voiced && nh > prev_nh {
            // Initialize newly appearing upper harmonics cleanly to avoid 5 ms fade-in phase chirps
            for h in prev_nh..nh {
                prev_minphase[h] = cur_minphase[h];
            }
        }
        let active_nh = nh.max(prev_nh);
        if active_nh > 0 {
            let sr_f64 = sample_rate as f64;
            for (idx, s) in (s0..s1).enumerate() {
                let alpha = idx as f32 / hop_len;
                let f0_t = f0_start + (f0_end - f0_start) * alpha;
                phi0 += std::f64::consts::TAU * (f0_t as f64) / sr_f64;
                if phi0 > std::f64::consts::TAU {
                    phi0 -= std::f64::consts::TAU;
                }
                let p0 = phi0 as f32;
                let mut v = 0.0f32;
                for h in 0..active_nh {
                    let amp = prev_amps[h] + (cur_amps[h] - prev_amps[h]) * alpha;
                    if amp > 1e-7 {
                        let mp = if cur_voiced {
                            prev_minphase[h] + (((cur_minphase[h] - prev_minphase[h] + std::f32::consts::PI).rem_euclid(TAU)) - std::f32::consts::PI) * alpha
                        } else {
                            prev_minphase[h]
                        };
                        let ph = ((h + 1) as f32) * p0 + mp;
                        v += amp * ph.cos();
                    }
                }
                pcm[s] += v;
            }
        }
        prev_amps = cur_amps;
        if cur_voiced {
            prev_minphase = cur_minphase;
            prev_f0 = f0;
        }
        prev_voiced = cur_voiced;
        prev_nh = nh;

        // 2. Spectrally-shaped aperiodic / consonant noise via 1024-pt OLA IFFT (43 Hz resolution)
        if !is_silent {
            let n_half = NOISE_FFT / 2;
            nbuf[0] = Complex::new(0.0, 0.0);
            nbuf[n_half] = Complex::new(0.0, 0.0);
            for b in 1..n_half {
                let norm_f = b as f32 / n_half as f32;
                let fbin = (norm_f * 1024.0).clamp(0.0, 1023.999);
                let b0 = fbin as usize;
                let b1 = (b0 + 1).min(1024);
                let frac = fbin - b0 as f32;
                let m_spec = mag1025[b0] + (mag1025[b1] - mag1025[b0]) * frac;
                let (a_weight, n_sc) = if cur_voiced {
                    let hz = norm_f * f_nyq;
                    let bap_raw = interp_bap5(&bap5, hz);
                    let rd_breath = ((rd - 1.65) * 0.16).clamp(0.0, 0.30) * (hz / 6500.0).clamp(0.0, 1.0);
                    // Attenuate low-frequency voiced noise (< 2 kHz) to keep vowels crisp and clean
                    let hp_fade = ((hz - 600.0) / 1600.0).clamp(0.0, 1.0);
                    (bap_raw.max(rd_breath).clamp(0.0, 1.0) * hp_fade, voiced_noise_scale)
                } else {
                    (1.0, unvoiced_noise_scale)
                };
                let mag = m_spec * a_weight * n_sc;
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let ang = ((rng >> 16) as f32 / 65536.0) * TAU;
                let c = Complex::new(mag * ang.cos(), mag * ang.sin());
                nbuf[b] = c;
                nbuf[NOISE_FFT - b] = c.conj();
            }
            noise_ifft.process(&mut nbuf);
            let center = s0 + hop_samples / 2;
            for i in 0..NOISE_FFT {
                let pos = center as isize + i as isize - n_half as isize;
                if pos >= 0 && (pos as usize) < total_samples {
                    pcm[pos as usize] += nbuf[i].re * ola_win[i];
                }
            }
        }
    }

    let peak = pcm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let gate = peak * 0.02;
    let (mut sq_sum, mut act_cnt) = (0.0f64, 0usize);
    for &v in &pcm {
        if v.abs() > gate {
            sq_sum += (v as f64) * (v as f64);
            act_cnt += 1;
        }
    }
    let act_rms = if act_cnt > 0 { (sq_sum / act_cnt as f64).sqrt() as f32 } else { peak * 0.25 };
    let peak_gain = if peak > 1e-4 { (0.82 / peak).min(4.0) } else { 1.0 };
    let rms_gain = if act_rms > 1e-5 { (0.16 / act_rms).min(4.0) } else { peak_gain };
    let gain = if peak > 1e-4 && peak / act_rms.max(1e-5) > 7.5 {
        rms_gain.min(peak_gain * 2.5)
    } else {
        peak_gain
    };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(out_wav, spec).map_err(|e| format!("WAV write error: {e}"))?;
    for v in pcm {
        let mut s = v * gain;
        if s.abs() > 0.85 {
            s = s.signum() * (0.85 + 0.13 * ((s.abs() - 0.85) / 0.13).tanh());
        }
        let q = (s * 32767.0).clamp(-32767.0, 32767.0) as i16;
        w.write_sample(q).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())?;
    Ok(())
}


struct LlsmColRanges {
    vtl_min: f32,
    vtl_max: f32,
    f0_min: f32,
    f0_max: f32,
    rd_min: f32,
    rd_max: f32,
    ph_min: f32,
    ph_max: f32,
    n_psd: usize,
}

fn parse_llsm_col_ranges(col_desc: &[u8]) -> LlsmColRanges {
    let mut r = LlsmColRanges {
        vtl_min: 0.0,
        vtl_max: 1000.0,
        f0_min: 0.0,
        f0_max: 1200.0,
        rd_min: 0.0,
        rd_max: 5.0,
        ph_min: -std::f32::consts::PI,
        ph_max: std::f32::consts::PI,
        n_psd: 256,
    };
    if col_desc.len() < 2 {
        return r;
    }
    let ncols = u16::from_le_bytes(col_desc[0..2].try_into().unwrap()) as usize;
    let mut off = 2usize;
    for c in 0..ncols.min(16) {
        if off + 2 > col_desc.len() {
            break;
        }
        let b0 = col_desc[off];
        let b1 = col_desc[off + 1];
        off += 2;
        if (b0 & 1) != 0 {
            if off + 4 > col_desc.len() {
                break;
            }
            let dim = u32::from_le_bytes(col_desc[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if c == 6 && (16..=2048).contains(&dim) {
                r.n_psd = dim;
            }
        }
        if (b1 & 0x10) != 0 {
            if off + 8 > col_desc.len() {
                break;
            }
            let lo = f32::from_le_bytes(col_desc[off..off + 4].try_into().unwrap());
            let hi = f32::from_le_bytes(col_desc[off + 4..off + 8].try_into().unwrap());
            off += 8;
            if lo.is_finite() && hi.is_finite() && hi > lo {
                match c {
                    0 => { r.vtl_min = lo; r.vtl_max = hi; }
                    3 => { r.f0_min = lo; r.f0_max = hi; }
                    4 => { r.rd_min = lo; r.rd_max = hi; }
                    5 => { r.ph_min = lo; r.ph_max = hi; }
                    _ => {}
                }
            }
        }
    }
    r
}

fn decode_predictor8_vec(
    buf: &[u8],
    start: usize,
    len: usize,
    low: f32,
    high: f32,
) -> Option<(Vec<f32>, usize)> {
    if len == 0 {
        return Some((Vec::new(), start));
    }
    if len > 4096 || start + 2 > buf.len() {
        return None;
    }
    let mut pos = start;
    let mut codes = vec![0u16; len];
    codes[0] = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
    pos += 2;
    let n_groups = (len + 7) / 8;
    let mut tags = 0u8;
    for group in 0..n_groups {
        if group % 2 == 0 {
            if pos >= buf.len() {
                return None;
            }
            tags = buf[pos];
            pos += 1;
        }
        let width = if group % 2 == 0 { tags >> 4 } else { tags & 0x0F } as usize;
        if width > 8 || pos + width > buf.len() {
            return None;
        }
        let packed = &buf[pos..pos + width];
        pos += width;
        for lane in 0..8usize {
            let i = group * 8 + lane;
            if i >= len {
                break;
            }
            let mut code = 0i32;
            for bit in 0..width {
                let bit_idx = lane * width + bit;
                code = (code << 1) | (((packed[bit_idx / 8] >> (7 - (bit_idx % 8))) & 1) as i32);
            }
            codes[i] = if width == 8 {
                code as u16
            } else {
                let a = (codes[i.saturating_sub(1)] as f32) * f32::from_bits(0x3FD3_3333);
                let b = (codes[i.saturating_sub(2)] as f32) * f32::from_bits(0x3F26_6666);
                let residual = (code >> 1) ^ -(code & 1);
                ((a - b).round() as i32).wrapping_add(residual).clamp(0, 255) as u16
            };
        }
    }
    let delta = high - low;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let v = ((codes[i] as f32) * f32::from_bits(0x3B80_8081)) * delta + low;
        out.push(if v.is_finite() { v } else { low });
    }
    Some((out, pos))
}

/// Direct High-Definition LLSM resynthesizer: decodes full 10-column `.llsm` vocal tract
/// magnitude (`vtMagnitude[3*nhar]`), true harmonic phase (`vsPhase[nhar]`), LF glottal +
/// lip radiation physics, and 256-bin noise PSD directly from `.nofs` archives.
fn resynthesize_llsm_to_wav(
    raw: &[u8],
    col_desc: &[u8],
    item_offsets: &[u64],
    tables: &CoderTables,
    hop_samples: usize,
    sample_rate: usize,
    out_wav: &Path,
) -> Result<(), String> {
    let n_frames = item_offsets.len().min(MAX_RESYNTH_FRAMES);
    if n_frames == 0 {
        return Err("Empty LLSM table".into());
    }
    let ranges = parse_llsm_col_ranges(col_desc);
    let total_samples = n_frames
        .checked_mul(hop_samples)
        .ok_or_else(|| "LLSM frame count overflow".to_string())?;
    let f_nyq = sample_rate as f32 * 0.5;
    let mut pcm = vec![0.0f32; total_samples];

    const MAX_H: usize = 180;
    const CEP_FFT: usize = 2048;
    const NOISE_FFT: usize = 1024;
    const DB_TO_NP: f32 = std::f32::consts::LN_10 / 20.0;

    let mut phi0 = 0.0f64;
    let mut prev_f0 = 220.0f32;
    let mut prev_voiced = false;
    let mut prev_nh = 0usize;
    let mut prev_amps = [0.0f32; MAX_H];
    let mut prev_phase = [0.0f32; MAX_H];
    let mut rng: u32 = 0x1234_5678;
    let mut decoded_frames = 0usize;

    let mut planner = FftPlanner::<f32>::new();
    let cep_ifft = planner.plan_fft_inverse(CEP_FFT);
    let cep_fft = planner.plan_fft_forward(CEP_FFT);
    let noise_ifft = planner.plan_fft_inverse(NOISE_FFT);

    let mut cep_buf = vec![Complex::new(0.0f32, 0.0f32); CEP_FFT];
    let ola_win: Vec<f32> = (0..NOISE_FFT)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / NOISE_FFT as f32).cos())
        .collect();
    let mut nbuf = vec![Complex::new(0.0f32, 0.0f32); NOISE_FFT];

    let ola_gain = (hop_samples as f32 / (0.375 * NOISE_FFT as f32)).sqrt();
    // Hermitian two-sided IFFT (nbuf[b] + nbuf[N-b]) doubles power (+3.01 dB),
    // so divide by sqrt(2) (FRAC_1_SQRT_2) for exact one-sided Parseval energy
    // to prevent harsh sibilants (s/ts/sh/z) from clipping peak normalization.
    let voiced_noise_scale = (0.60 / (NOISE_FFT as f32).sqrt()) * ola_gain;
    let unvoiced_noise_scale = (0.56f32 / (NOISE_FFT as f32).sqrt()) * ola_gain;

    for (fi, &ioff) in item_offsets.iter().take(n_frames).enumerate() {
        let parsed_frame = (|| -> Option<(f32, f32, f32, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32, f32)> {
            let p = usize::try_from(ioff).ok()?;
            if p.checked_add(10)? > raw.len() {
                return None;
            }
            let blk = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
            if blk < 16 || p.checked_add(blk)? > raw.len() {
                return None;
            }
            let tail = u32::from_le_bytes(raw[p + blk - 4..p + blk].try_into().unwrap()) as usize;
            let row_end = if tail == blk { p + blk - 4 } else { p + blk };
            let row = &raw[p + 6..row_end];
            if row.len() < 12 {
                return None;
            }

            let mut pos = 0usize;
            // Col 0: optional vtl_step (u8 present + u16)
            if pos >= row.len() { return None; }
            let has_vtl = row[pos] != 0;
            pos += 1;
            let mut vtl_step = 0.0f32;
            if has_vtl {
                if pos + 2 > row.len() { return None; }
                let u = u16::from_le_bytes([row[pos], row[pos + 1]]) as f32 / 65535.0;
                vtl_step = ranges.vtl_min + u * (ranges.vtl_max - ranges.vtl_min);
                pos += 2;
            }

            // Col 1: optional vtMagnitude[3*nhar] in dB (u8 present + i32 len + f32 vmin + f32 vmax + ar2)
            if pos >= row.len() { return None; }
            let has_vt = row[pos] != 0;
            pos += 1;
            let vt_db: Vec<f32> = if has_vt {
                if pos + 12 > row.len() { return None; }
                let vt_len = i32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
                let vmin = f32::from_le_bytes(row[pos + 4..pos + 8].try_into().unwrap());
                let vmax = f32::from_le_bytes(row[pos + 8..pos + 12].try_into().unwrap());
                pos += 12;
                if vt_len <= 0 || vt_len > 2048 || !vmin.is_finite() || !vmax.is_finite() {
                    return None;
                }
                let (v, np) = decode_predictor8_vec(row, pos, vt_len as usize, vmin, vmax)?;
                pos = np;
                v
            } else {
                Vec::new()
            };

            // Col 2: optional unused scalar (u8 present + u16)
            if pos >= row.len() { return None; }
            let has_c2 = row[pos] != 0;
            pos += 1;
            if has_c2 {
                if pos + 2 > row.len() { return None; }
                pos += 2;
            }

            // Col 3 (f0) & Col 4 (rd)
            if pos + 4 > row.len() { return None; }
            let f0_u = u16::from_le_bytes([row[pos], row[pos + 1]]) as f32 / 65535.0;
            let f0 = ranges.f0_min + f0_u * (ranges.f0_max - ranges.f0_min);
            let rd_u = u16::from_le_bytes([row[pos + 2], row[pos + 3]]) as f32 / 65535.0;
            let rd = (ranges.rd_min + rd_u * (ranges.rd_max - ranges.rd_min)).clamp(0.05, 2.95);
            pos += 4;

            // Col 5: optional vsPhase[nhar] (u8 present + i32 len + u8[nhar])
            if pos >= row.len() { return None; }
            let has_ph = row[pos] != 0;
            pos += 1;
            let mut vs_phase: Vec<f32> = Vec::new();
            if has_ph {
                if pos + 4 > row.len() { return None; }
                let ph_len = i32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
                pos += 4;
                if ph_len < 0 || ph_len > 1024 || pos + (ph_len as usize) > row.len() {
                    return None;
                }
                let ph_n = ph_len as usize;
                vs_phase.reserve(ph_n);
                let span = ranges.ph_max - ranges.ph_min;
                for i in 0..ph_n {
                    vs_phase.push(ranges.ph_min + (row[pos + i] as f32 / 255.0) * span);
                }
                pos += ph_n;
            }

            // Col 6: always-present noise_psd[n_psd] in dB (f32 pmin + f32 pmax + ar2)
            let mut noise_psd_db: Vec<f32> = Vec::new();
            let mut trs_pcm: Vec<f32> = Vec::new();
            let mut trs_sr: f32 = 48000.0;
            let mut trs_toff: f32 = f32::NAN;
            if pos + 8 <= row.len() {
                let pmin = f32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
                let pmax = f32::from_le_bytes(row[pos + 4..pos + 8].try_into().unwrap());
                pos += 8;
                if pmin.is_finite() && pmax.is_finite() {
                    if let Some((v, np)) = decode_predictor8_vec(row, pos, ranges.n_psd, pmin, pmax) {
                        noise_psd_db = v;
                        pos = np;
                        // Col 7: always-present noiseDc[4] (f32 dc_min + f32 dc_max + u8[4] = 12 bytes)
                        if pos + 12 <= row.len() {
                            pos += 12;
                            // Col 8: optional 4-band modulated noise blob (u8 present + i32 len + bytes)
                            if pos < row.len() {
                                let has_c8 = row[pos] != 0;
                                pos += 1;
                                let mut c8_ok = true;
                                if has_c8 {
                                    if pos + 4 <= row.len() {
                                        let len8 = i32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
                                        pos += 4;
                                        if len8 >= 0 && pos.checked_add(len8 as usize).map_or(false, |end| end <= row.len()) {
                                            pos += len8 as usize;
                                        } else {
                                            c8_ok = false;
                                        }
                                    } else {
                                        c8_ok = false;
                                    }
                                }
                                // Col 9: optional transition (`trs`) recorded studio plosive waveform
                                if c8_ok && pos < row.len() {
                                    let has_c9 = row[pos] != 0;
                                    pos += 1;
                                    if has_c9 && pos + 4 <= row.len() {
                                        let len9 = i32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
                                        pos += 4;
                                        if len9 >= 16 && pos.checked_add(len9 as usize).map_or(false, |end| end <= row.len()) {
                                            let b9 = &row[pos..pos + (len9 as usize)];
                                            let t_cnt = i32::from_le_bytes(b9[0..4].try_into().unwrap());
                                            let sr_t = f32::from_le_bytes(b9[4..8].try_into().unwrap());
                                            let toff_t = f32::from_le_bytes(b9[8..12].try_into().unwrap());
                                            let t_scale = f32::from_le_bytes(b9[12..16].try_into().unwrap());
                                            if t_cnt > 0
                                                && t_cnt <= 8192
                                                && sr_t.is_finite()
                                                && (16000.0..=96000.0).contains(&sr_t)
                                                && t_scale.is_finite()
                                                && t_scale > 0.0
                                                && t_scale < 10.0
                                                && 16 + (t_cnt as usize) * 2 <= b9.len()
                                            {
                                                trs_sr = sr_t;
                                                trs_toff = toff_t;
                                                let tc = t_cnt as usize;
                                                trs_pcm.reserve(tc);
                                                let sc = t_scale / 32768.0;
                                                for k in 0..tc {
                                                    let s16 = i16::from_le_bytes([b9[16 + k * 2], b9[17 + k * 2]]);
                                                    trs_pcm.push(s16 as f32 * sc);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Some((vtl_step, f0, rd, vt_db, vs_phase, noise_psd_db, trs_pcm, trs_sr, trs_toff))
        })();

        let (vtl_step, f0, rd, vt_db, vs_phase, noise_psd_db, trs_pcm, trs_sr, trs_toff) = match parsed_frame {
            Some(vals) => {
                decoded_frames += 1;
                vals
            }
            None => (0.0, 0.0, 1.0, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 48000.0, f32::NAN),
        };
        let s0 = fi * hop_samples;
        let s1 = (s0 + hop_samples).min(total_samples);
        let hop_len = (s1 - s0).max(1) as f32;

        let cur_voiced = f0 > 45.0 && f0 < 1500.0 && !vt_db.is_empty();
        let mut cur_amps = [0.0f32; MAX_H];
        let mut cur_phase = [0.0f32; MAX_H];
        let mut nh = 0usize;

        if cur_voiced {
            let step = if vtl_step > 5.0 && vtl_step < 1000.0 {
                vtl_step
            } else {
                f0 / 3.0
            };
            let max_vt_hz = (vt_db.len() as f32) * step;
            nh = (((f_nyq * 0.96).min(max_vt_hz + step * 0.5) / f0).floor() as usize).clamp(1, MAX_H);

            // Compute exact causal minimum phase of the high-definition vocal tract magnitude
            let vt_last = (vt_db.len() - 1) as f32;
            for bin in 0..1025 {
                let hz = (bin as f32 / 1024.0) * f_nyq;
                let fidx = ((hz / step) - 1.0).clamp(0.0, vt_last);
                let i0 = fidx as usize;
                let i1 = (i0 + 1).min(vt_db.len() - 1);
                let frac = fidx - i0 as f32;
                let db = vt_db[i0] + (vt_db[i1] - vt_db[i0]) * frac;
                let log_np = (db * DB_TO_NP).clamp(-14.0, 5.0);
                cep_buf[bin] = Complex::new(log_np, 0.0);
                if bin > 0 && bin < 1024 {
                    cep_buf[CEP_FFT - bin] = Complex::new(log_np, 0.0);
                }
            }
            cep_ifft.process(&mut cep_buf);
            let inv_n = 1.0f32 / CEP_FFT as f32;
            cep_buf[0] = Complex::new(cep_buf[0].re * inv_n, 0.0);
            for q in 1..1024 {
                cep_buf[q] = Complex::new(cep_buf[q].re * (2.0 * inv_n), 0.0);
            }
            cep_buf[1024] = Complex::new(cep_buf[1024].re * inv_n, 0.0);
            for q in 1025..CEP_FFT {
                cep_buf[q] = Complex::new(0.0, 0.0);
            }
            cep_fft.process(&mut cep_buf);

            for h in 0..nh {
                let k = (h + 1) as f32;
                let hz = k * f0;
                let fidx = ((hz / step) - 1.0).clamp(0.0, vt_last);
                let i0 = fidx as usize;
                let i1 = (i0 + 1).min(vt_db.len() - 1);
                let frac = fidx - i0 as f32;
                let db = vt_db[i0] + (vt_db[i1] - vt_db[i0]) * frac;
                let vt_lin = 10.0f32.powf((db.clamp(-96.0, 36.0)) * 0.05);
                let g_lf_deriv = tables.eval_lf_deriv_mag(rd, k);
                let h_scale = 0.398_942_28_f32 * (4.0 * f0 / sample_rate as f32).sqrt();
                cur_amps[h] = vt_lin * g_lf_deriv * h_scale;

                let fbin = ((hz / f_nyq) * 1024.0).clamp(0.0, 1023.999);
                let b0 = fbin as usize;
                let b1 = (b0 + 1).min(1024);
                let bfrac = fbin - b0 as f32;
                let vt_mp = cep_buf[b0].im + (cep_buf[b1].im - cep_buf[b0].im) * bfrac;
                let src_ph = if h < vs_phase.len() {
                    vs_phase[h]
                } else {
                    tables.eval_lf_phase(rd, k)
                };
                cur_phase[h] = vt_mp + src_ph;
            }
        }

        let f0_start = if prev_voiced { prev_f0 } else { f0 };
        let f0_end = if cur_voiced { f0 } else { f0_start };
        if !prev_voiced && cur_voiced {
            prev_phase = cur_phase;
        } else if cur_voiced && nh > prev_nh {
            for h in prev_nh..nh {
                prev_phase[h] = cur_phase[h];
            }
        }
        let active_nh = nh.max(prev_nh);
        if active_nh > 0 {
            let sr_f64 = sample_rate as f64;
            for (idx, s) in (s0..s1).enumerate() {
                let alpha = idx as f32 / hop_len;
                let f0_t = f0_start + (f0_end - f0_start) * alpha;
                phi0 += std::f64::consts::TAU * (f0_t as f64) / sr_f64;
                if phi0 > std::f64::consts::TAU {
                    phi0 -= std::f64::consts::TAU;
                }
                let p0 = phi0 as f32;
                let mut v = 0.0f32;
                for h in 0..active_nh {
                    let amp = prev_amps[h] + (cur_amps[h] - prev_amps[h]) * alpha;
                    if amp > 1e-7 {
                        let ph_h = if cur_voiced {
                            let dp = ((cur_phase[h] - prev_phase[h] + std::f32::consts::PI).rem_euclid(TAU)) - std::f32::consts::PI;
                            prev_phase[h] + dp * alpha
                        } else {
                            prev_phase[h]
                        };
                        v += amp * (((h + 1) as f32) * p0 + ph_h).cos();
                    }
                }
                pcm[s] += v;
            }
        }
        prev_amps = cur_amps;
        if cur_voiced {
            prev_phase = cur_phase;
            prev_f0 = f0;
        }
        prev_voiced = cur_voiced;
        prev_nh = nh;

        // Aperiodic / noise component directly from 256-bin noise_psd_db
        if !noise_psd_db.is_empty() {
            let max_ndb = noise_psd_db.iter().copied().fold(-120.0f32, f32::max);
            if cur_voiced || max_ndb > -86.0 {
                let n_half = NOISE_FFT / 2;
                let psd_last = (noise_psd_db.len() - 1) as f32;
                let n_sc = if cur_voiced { voiced_noise_scale } else { unvoiced_noise_scale };
                nbuf[0] = Complex::new(0.0, 0.0);
                nbuf[n_half] = Complex::new(0.0, 0.0);
                for b in 1..n_half {
                    let norm_f = b as f32 / n_half as f32;
                    let fidx = (norm_f * psd_last).clamp(0.0, psd_last);
                    let i0 = fidx as usize;
                    let i1 = (i0 + 1).min(noise_psd_db.len() - 1);
                    let frac = fidx - i0 as f32;
                    let ndb = (noise_psd_db[i0] + (noise_psd_db[i1] - noise_psd_db[i0]) * frac).clamp(-120.0, 24.0);
                    let mut m_noise = 10.0f32.powf(ndb * 0.05);
                    if cur_voiced {
                        let hz = norm_f * f_nyq;
                        let hp = ((hz - 300.0) / 700.0).clamp(0.0, 1.0);
                        m_noise *= hp;
                    } else {
                        // Gentle >7.5 kHz HF de-hiss shelf to tame sibilant spikes without dulling 2-7 kHz clarity
                        let hz = norm_f * f_nyq;
                        if hz > 7500.0 {
                            let w = ((hz - 7500.0) / (f_nyq - 7500.0).max(1.0)).clamp(0.0, 1.0);
                            m_noise *= 1.0 - 0.28 * w;
                        }
                        m_noise = m_noise.min(1.45);
                    }
                    let mag = m_noise * n_sc;
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let ang = ((rng >> 16) as f32 / 65536.0) * TAU;
                    let c = Complex::new(mag * ang.cos(), mag * ang.sin());
                    nbuf[b] = c;
                    nbuf[NOISE_FFT - b] = c.conj();
                }
                noise_ifft.process(&mut nbuf);
                let center = s0 + hop_samples / 2;
                for i in 0..NOISE_FFT {
                    let pos_i = center as isize + i as isize - n_half as isize;
                    if pos_i >= 0 && (pos_i as usize) < total_samples {
                        pcm[pos_i as usize] += nbuf[i].re * ola_win[i];
                    }
                }
            }
        }

        // Col 9 (`trs`): overlap-add recorded studio plosive/transient waveform at exact `toff_sec`
        if trs_pcm.len() >= 4 {
            let ratio = trs_sr / sample_rate as f32;
            let out_len = ((trs_pcm.len() as f32) / ratio).round().clamp(4.0, 8192.0) as usize;
            let start_pos = if trs_toff.is_finite() && (-0.5..=0.5).contains(&trs_toff) {
                s0 as isize + (trs_toff * sample_rate as f32).round() as isize
            } else {
                (s0 + hop_samples / 2) as isize - (out_len / 2) as isize
            };
            let fade = (out_len / 8).clamp(4, 24);
            let last_src = (trs_pcm.len() - 1) as f32;
            for i in 0..out_len {
                let dst = start_pos + i as isize;
                if dst < 0 || (dst as usize) >= total_samples {
                    continue;
                }
                let src_f = (i as f32 * ratio).clamp(0.0, last_src);
                let i0 = src_f as usize;
                let i1 = (i0 + 1).min(trs_pcm.len() - 1);
                let frac = src_f - i0 as f32;
                let mut v = trs_pcm[i0] + (trs_pcm[i1] - trs_pcm[i0]) * frac;
                if i < fade {
                    let w = 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / fade as f32).cos();
                    v *= w;
                } else if i + fade >= out_len {
                    let rem = (out_len - 1 - i) as f32;
                    let w = 0.5 - 0.5 * (std::f32::consts::PI * rem / fade as f32).cos();
                    v *= w;
                }
                pcm[dst as usize] += v;
            }
        }
    }

    if decoded_frames == 0 {
        return Err("No decodable LLSM frames".into());
    }
    let peak = pcm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak < 1e-6 {
        return Err("Silent LLSM output".into());
    }
    let gate = peak * 0.02;
    let (mut sq_sum, mut act_cnt) = (0.0f64, 0usize);
    for &v in &pcm {
        if v.abs() > gate {
            sq_sum += (v as f64) * (v as f64);
            act_cnt += 1;
        }
    }
    let act_rms = if act_cnt > 0 { (sq_sum / act_cnt as f64).sqrt() as f32 } else { peak * 0.25 };
    let peak_gain = (0.82 / peak).min(4.0);
    let rms_gain = (0.16 / act_rms.max(1e-5)).min(4.0);
    let gain = if peak / act_rms.max(1e-5) > 7.5 {
        rms_gain.min(peak_gain * 2.5)
    } else {
        peak_gain
    };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(out_wav, spec).map_err(|e| format!("WAV write error: {e}"))?;
    for v in pcm {
        let mut s = v * gain;
        if s.abs() > 0.78 {
            s = s.signum() * (0.78 + 0.14 * ((s.abs() - 0.78) / 0.14).tanh());
        }
        let q = (s * 32767.0).clamp(-32767.0, 32767.0) as i16;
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
        let (hop_samples, sample_rate) = extract_nofs_hop_and_sr(&x91.data);
        let raw_groups: Vec<String> = discover_nofs_groups(&cfg, &entries);
        let non_empty_groups: Vec<String> = raw_groups
            .iter()
            .filter(|g| !collect_group_unit_names(g, &entries).is_empty())
            .cloned()
            .collect();
        let groups: Vec<String> = if non_empty_groups.is_empty() { raw_groups } else { non_empty_groups };

        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(ImportEvent::Finished(Err(format!("Failed to create output folder: {e}"))));
            return;
        }
        // Build alias map from group_mapdir [label, dir, source_subdir] so voice color labels are preserved
        let mut dir_to_label: HashMap<String, String> = HashMap::new();
        if let Some(gmap) = cfg.get("group_mapdir") {
            let stride = if gmap.len() % 3 == 0 { 3 } else { 2 };
            for chunk in gmap.chunks(stride) {
                if chunk.len() >= 2 {
                    let lbl = chunk[0].trim();
                    let dir = chunk[1].trim();
                    if !lbl.is_empty() && !dir.is_empty() && lbl != "singing" {
                        dir_to_label.entry(dir.to_string()).or_insert_with(|| lbl.to_string());
                    }
                }
            }
        }
        let mut used_dir_names: HashSet<String> = HashSet::new();
        let group_dir_pairs: Vec<(String, String)> = groups
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                let base = sanitize_fs_component(g, &format!("group_{idx}"));
                let mut safe = base.clone();
                let mut suffix = 2usize;
                while !used_dir_names.insert(safe.to_ascii_lowercase()) {
                    safe = format!("{base}_{suffix}");
                    suffix += 1;
                }
                (g.clone(), safe)
            })
            .collect();

        let sub_libs: Vec<serde_json::Value> = group_dir_pairs
            .iter()
            .map(|(g, safe_g)| {
                let lbl = dir_to_label.get(g).cloned();
                let is_vc = !is_pure_pitch_group_name(g)
                    || lbl.as_deref().map(|l| !is_pure_pitch_group_name(l)).unwrap_or(false);
                let mut obj = serde_json::json!({
                    "name": safe_g,
                    "is_vocal_mode": is_vc,
                });
                if let Some(al) = lbl {
                    if al != *safe_g {
                        obj["alias"] = serde_json::Value::String(al);
                    }
                }
                obj
            })
            .collect();

        let meta = serde_json::json!({
            "name": name,
            "version": "100",
            "language": lang,
            "phoneset": phoneset,
            "default_group": group_dir_pairs.first().map(|(_, s)| s.clone()).unwrap_or_else(|| "C4".into()),
            "sub_libraries": sub_libs,
        });
        let _ = std::fs::write(
            out_dir.join("project.json"),
            serde_json::to_string_pretty(&meta).unwrap_or_default(),
        );
        let safe_sldb: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let sldb_name = sanitize_fs_component(
            if safe_sldb.trim_matches('_').is_empty() { "Imported_Voice" } else { &safe_sldb },
            "Imported_Voice",
        );
        let _ = std::fs::write(
            out_dir.join(format!("{sldb_name}.sldb")),
            serde_json::to_string_pretty(&meta).unwrap_or_default(),
        );

        let tables = CoderTables::new(sample_rate as f64 * 0.5);
        let mut total_extracted = 0usize;
        let mut llsm_extracted = 0usize;

        for (gi, (grp, safe_grp)) in group_dir_pairs.iter().enumerate() {
            let g_dir = out_dir.join(safe_grp);
            let _ = std::fs::create_dir_all(&g_dir);
            let unit_names: Vec<String> = collect_group_unit_names(grp, &entries);
            let _ = tx.send(ImportEvent::Log(format!(
                "Importing group '{grp}' ({} units) ...",
                unit_names.len()
            )));
            for (ui_i, uname) in unit_names.iter().enumerate() {
                let Some((e_txt, e_lcod)) = lookup_unit_txt_and_lcod(grp, uname, &entries) else {
                    continue;
                };
                let segs = decode_txt_segments(&e_txt.data);
                if segs.is_empty() {
                    continue;
                }
                let stem = sanitize_reclist_stem(&segs, ui_i);
                let wav_p = g_dir.join(format!("{stem}.wav"));
                let lab_p = g_dir.join(format!("{stem}.lab"));
                let used_llsm = lookup_unit_llsm(grp, uname, &entries).map_or(false, |e_llsm| {
                    resynthesize_llsm_to_wav(&raw, &e_llsm.col_desc, &e_llsm.table_item_offsets, &tables, hop_samples, sample_rate, &wav_p).is_ok()
                });
                let ok_wav = used_llsm
                    || resynthesize_lcod_to_wav(&raw, &e_lcod.col_desc, &e_lcod.table_item_offsets, &tables, hop_samples, sample_rate, &wav_p).is_ok();
                if ok_wav {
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
                    if used_llsm {
                        llsm_extracted += 1;
                    }
                }
                if ui_i % 25 == 0 {
                    let frac = (gi as f32 + (ui_i as f32 / unit_names.len().max(1) as f32)) / groups.len().max(1) as f32;
                    let _ = tx.send(ImportEvent::Progress(frac.clamp(0.0, 0.99)));
                }
            }
        }
        let _ = tx.send(ImportEvent::Log(format!(
            "Imported {total_extracted} editable take(s) ({llsm_extracted} High-Definition LLSM) across {} group(s) -> {}",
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
            for rel in [
                "addons/silica-importers/r1_to_r2_std_converter.py",
                "python/r1_to_r2_std_converter.py",
                "r1_to_r2_std_converter.py",
            ] {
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
        let mut cmd = Command::new(py_bin);
        cmd.arg(&script_path)
            .arg("convert")
            .arg("--input-dir")
            .arg(s5l_path.parent().unwrap_or(&s5l_path))
            .arg("--output")
            .arg(&temp_nofs)
            .arg("--store-llsm");
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let status = cmd.status();
        match status {
            Ok(st) if st.success() && temp_nofs.is_file() => {
                // Now unpack the staged High-Definition LLSM .nofs into editable WAV+LAB takes and remove temp .nofs
                let _ = tx.send(ImportEvent::Log("Unpacking converted .s5l/.s5d (Full LLSM) into editable WAV + LAB takes...".into()));
                let (inner_tx, inner_rx) = std::sync::mpsc::channel();
                run_nofs_import_async(temp_nofs.clone(), out_dir, inner_tx);
                while let Ok(ev) = inner_rx.recv() {
                    let is_done = matches!(ev, ImportEvent::Finished(_));
                    let _ = tx.send(ev);
                    if is_done {
                        break;
                    }
                }
                let _ = std::fs::remove_file(&temp_nofs);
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


// ============================================================================
// Native Studio Voicebank Loader (Real Diphone Transitions + Steady-State Cores)
// ============================================================================

#[derive(Clone, Debug)]
pub struct StudioNofsFrame {
    pub voiced: bool,
    pub spec64: [f32; 64],
    pub bap5: [f32; 5],
}

#[derive(Clone, Debug)]
pub struct StudioNofsGroup {
    pub name: String,
    pub median_midi: f32,
    pub phones: HashMap<String, Vec<StudioNofsFrame>>,
    /// Real recorded diphone boundaries: (prev_ph, cur_ph) -> (tail_of_prev, head_of_cur)
    pub diphones: HashMap<(String, String), (Vec<StudioNofsFrame>, Vec<StudioNofsFrame>)>,
}

#[derive(Clone, Debug)]
pub struct StudioNofsVoice {
    pub path: PathBuf,
    pub name: String,
    pub language: String,
    pub groups: Vec<StudioNofsGroup>,
}

fn pitch_label_to_midi(label: &str) -> f32 {
    let s = label.rsplit('_').next().unwrap_or(label).trim();
    if s.len() < 2 {
        return 60.0;
    }
    let bytes = s.as_bytes();
    let base = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return 60.0,
    };
    let mut idx = 1usize;
    let mut semi = base;
    if idx < bytes.len() {
        match bytes[idx] {
            b'#' | b's' | b'S' => {
                semi += 1;
                idx += 1;
            }
            b'b' => {
                semi -= 1;
                idx += 1;
            }
            _ => {}
        }
    }
    let oct: i32 = s[idx..].parse().unwrap_or(4);
    ((oct + 1) * 12 + semi) as f32
}

fn decode_single_lcod_frame(raw: &[u8], ioff: u64) -> Option<(StudioNofsFrame, f32)> {
    let p = usize::try_from(ioff).ok()?;
    if p.checked_add(10)? > raw.len() {
        return None;
    }
    let blk = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
    if blk < 30 || p.checked_add(blk)? > raw.len() {
        return None;
    }
    let tail = u32::from_le_bytes(raw[p + blk - 4..p + blk].try_into().unwrap()) as usize;
    let row_end = if tail == blk { p + blk - 4 } else { p + blk };
    let row = &raw[p + 6..row_end];
    if row.len() < 20 {
        return None;
    }
    let voiced = row[0] > 0;
    let f0 = f32::from_le_bytes(row[1..5].try_into().unwrap());
    let cmin = f32::from_le_bytes(row[7..11].try_into().unwrap());
    let cmax = f32::from_le_bytes(row[11..15].try_into().unwrap());
    let sp64 = decode_predictor8_64(row, cmin, cmax)?;
    let bap5 = decode_bap5_tail(row);
    Some((
        StudioNofsFrame {
            voiced,
            spec64: sp64,
            bap5,
        },
        f0,
    ))
}

pub fn load_nofs_studio_voice(nofs_path: &Path) -> Result<StudioNofsVoice, String> {
    let raw = std::fs::read(nofs_path).map_err(|e| format!("Failed to read .nofs: {e}"))?;
    let entries = parse_nofs_entries(&raw)?;

    let cfg = entries
        .get(&vec![0x91u8])
        .map(|e| decode_feff_strings(&e.data))
        .unwrap_or_default();

    let voice_name = entries
        .get(b".name".as_slice())
        .map(|e| String::from_utf8_lossy(&e.data).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            nofs_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "Voicebank".into())
        });
    let language = cfg
        .get("language")
        .and_then(|v| v.first())
        .cloned()
        .unwrap_or_else(|| "japanese".into());

    let (hop_samples, sample_rate) = entries
        .get(&vec![0x91u8])
        .map(|e| extract_nofs_hop_and_sr(&e.data))
        .unwrap_or((HOP_SAMPLES, SAMPLE_RATE));
    let group_names: Vec<String> = discover_nofs_groups(&cfg, &entries);

    if group_names.is_empty() {
        return Err("No voice groups found in .nofs archive.".into());
    }

    let mut groups_out = Vec::new();
    let hop_sec = hop_samples as f64 / sample_rate as f64;

    for gname in group_names {
        let mut phones: HashMap<String, Vec<StudioNofsFrame>> = HashMap::new();
        let mut diphones: HashMap<(String, String), (Vec<StudioNofsFrame>, Vec<StudioNofsFrame>)> =
            HashMap::new();
        let mut f0_sum = 0.0_f64;
        let mut f0_cnt = 0usize;

        let unit_names: Vec<String> = collect_group_unit_names(&gname, &entries);

        for uname in &unit_names {
            let Some((e_txt, e_lcod)) = lookup_unit_txt_and_lcod(&gname, uname, &entries) else {
                continue;
            };
            let segs = decode_txt_segments(&e_txt.data);
            if segs.is_empty() {
                continue;
            }
            let offsets = &e_lcod.table_item_offsets;
            if offsets.is_empty() {
                continue;
            }

            // Build (f0_idx, f1_idx, ph) spans for this unit
            let mut spans: Vec<(usize, usize, String)> = Vec::with_capacity(segs.len());
            let mut t_start = 0.0_f64;
            for (t_end, ph_raw) in &segs {
                let fa = ((t_start / hop_sec).round() as usize).min(offsets.len());
                let fb = ((*t_end / hop_sec).round() as usize).min(offsets.len());
                t_start = *t_end;
                spans.push((fa, fb, ph_raw.trim().to_string()));
            }

            for si in 0..spans.len() {
                let (fa0, fa1, ref ph_a) = spans[si];
                if ph_a.is_empty() || fa1 <= fa0 {
                    continue;
                }

                // 1) Keep ONE clean steady-state segment per single phoneme
                if ph_a != "sil" && ph_a != "pau" {
                    let seg_len = fa1 - fa0;
                    let existing_len = phones.get(ph_a).map(|v| v.len()).unwrap_or(0);
                    let target_len = seg_len.min(36);
                    if existing_len < 22 && target_len > existing_len {
                        let (ta, tb) = if seg_len > 36 {
                            let mid = (fa0 + fa1) / 2;
                            (mid.saturating_sub(18), (mid + 18).min(fa1))
                        } else {
                            (fa0, fa1)
                        };
                        let mut frs = Vec::with_capacity(tb - ta);
                        for fi in ta..tb {
                            if let Some((fr, f0)) = decode_single_lcod_frame(&raw, offsets[fi]) {
                                if fr.voiced && (65.0..1200.0).contains(&f0) {
                                    f0_sum += f0 as f64;
                                    f0_cnt += 1;
                                }
                                frs.push(fr);
                            }
                        }
                        if !frs.is_empty() {
                            phones.insert(ph_a.clone(), frs);
                        }
                    }
                }

                // 2) Index REAL recorded diphone transitions (ph_a -> ph_b) for genuine coarticulation!
                if si + 1 < spans.len() {
                    let (fb0, fb1, ref ph_b) = spans[si + 1];
                    if ph_b.is_empty() || fb1 <= fb0 || (ph_a == "sil" && ph_b == "sil") {
                        continue;
                    }
                    let key = (ph_a.clone(), ph_b.clone());
                    if !diphones.contains_key(&key) {
                        // Last 10 frames (~50ms) of ph_a + first 14 frames (~70ms) of ph_b
                        let la = fa1.saturating_sub(10).max(fa0);
                        let rb = (fb0 + 14).min(fb1);
                        let mut l_frs = Vec::with_capacity(fa1 - la);
                        let mut r_frs = Vec::with_capacity(rb - fb0);
                        for fi in la..fa1 {
                            if let Some((fr, f0)) = decode_single_lcod_frame(&raw, offsets[fi]) {
                                if fr.voiced && (65.0..1200.0).contains(&f0) {
                                    f0_sum += f0 as f64;
                                    f0_cnt += 1;
                                }
                                l_frs.push(fr);
                            }
                        }
                        for fi in fb0..rb {
                            if let Some((fr, f0)) = decode_single_lcod_frame(&raw, offsets[fi]) {
                                if fr.voiced && (65.0..1200.0).contains(&f0) {
                                    f0_sum += f0 as f64;
                                    f0_cnt += 1;
                                }
                                r_frs.push(fr);
                            }
                        }
                        if !l_frs.is_empty() && !r_frs.is_empty() {
                            diphones.insert(key, (l_frs, r_frs));
                        }
                    }
                }
            }
        }

        let median_midi = if f0_cnt > 20 {
            let avg_hz = (f0_sum / f0_cnt as f64).max(65.0);
            (69.0 + 12.0 * (avg_hz / 440.0).log2()) as f32
        } else {
            pitch_label_to_midi(&gname)
        };

        if !phones.is_empty() {
            groups_out.push(StudioNofsGroup {
                name: gname,
                median_midi,
                phones,
                diphones,
            });
        }
    }

    if groups_out.is_empty() {
        return Err("Decoded 0 phoneme frames from .nofs archive.".into());
    }

    Ok(StudioNofsVoice {
        path: nofs_path.to_path_buf(),
        name: voice_name,
        language,
        groups: groups_out,
    })
}

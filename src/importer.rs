use rustfft::{num_complex::Complex, FftPlanner};
use crate::dsp::{CoderTables, HOP_SAMPLES, SAMPLE_RATE};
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
    if let Some(thop) = f64s.get("ac_thop") {
        if thop.len() >= 2 && thop[0].is_finite() && thop[1].is_finite() {
            let hop = (thop[0].round() as usize).clamp(64, 2048);
            let sr = (thop[1].round() as usize).clamp(16000, 96000);
            return (hop, sr);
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
        // group_mapdir rows are flattened [label, dir, label, dir, ...]
        for chunk in gmap.chunks(2) {
            if chunk.len() == 2 {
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
                if !list.is_empty() {
                    return list;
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

fn resynthesize_lcod_to_wav(raw: &[u8], item_offsets: &[u64], tables: &CoderTables, hop_samples: usize, sample_rate: usize, out_wav: &Path) -> Result<(), String> {
    let n_frames = item_offsets.len();
    let total_samples = n_frames * hop_samples;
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
        let rd = u16::from_le_bytes([row[5], row[6]]) as f32 * (5.0 / 65535.0);
        let cmin = f32::from_le_bytes(row[7..11].try_into().unwrap());
        let cmax = f32::from_le_bytes(row[11..15].try_into().unwrap());
        let Some(sp64) = decode_predictor8_64(row, cmin, cmax) else {
            continue;
        };
        let bap5 = decode_bap5_tail(row);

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
                            prev_minphase[h] + (cur_minphase[h] - prev_minphase[h]) * alpha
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
    let gain = if peak > 1e-4 { (0.82 / peak).min(4.0) } else { 1.0 };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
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
        let (hop_samples, sample_rate) = extract_nofs_hop_and_sr(&x91.data);
        let groups: Vec<String> = discover_nofs_groups(&cfg, &entries);

        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(ImportEvent::Finished(Err(format!("Failed to create output folder: {e}"))));
            return;
        }
        // Build alias map from group_mapdir [label, dir, ...] so voice color labels are preserved
        let mut dir_to_label: HashMap<String, String> = HashMap::new();
        if let Some(gmap) = cfg.get("group_mapdir") {
            for chunk in gmap.chunks(2) {
                if chunk.len() == 2 {
                    let lbl = chunk[0].trim();
                    let dir = chunk[1].trim();
                    if !lbl.is_empty() && !dir.is_empty() {
                        dir_to_label.entry(dir.to_string()).or_insert_with(|| lbl.to_string());
                    }
                }
            }
        }
        let sub_libs: Vec<serde_json::Value> = groups
            .iter()
            .map(|g| {
                let lbl = dir_to_label.get(g).cloned();
                let is_vc = !is_pure_pitch_group_name(g)
                    || lbl.as_deref().map(|l| !is_pure_pitch_group_name(l)).unwrap_or(false);
                let mut obj = serde_json::json!({
                    "name": g,
                    "is_vocal_mode": is_vc,
                });
                if let Some(al) = lbl {
                    if al != *g {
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
            "default_group": groups.first().cloned().unwrap_or_else(|| "C4".into()),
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
        let sldb_name = if safe_sldb.trim_matches('_').is_empty() {
            "Imported_Voice".to_string()
        } else {
            safe_sldb
        };
        let _ = std::fs::write(
            out_dir.join(format!("{sldb_name}.sldb")),
            serde_json::to_string_pretty(&meta).unwrap_or_default(),
        );

        let tables = CoderTables::new(sample_rate as f64 * 0.5);
        let mut total_extracted = 0usize;

        for (gi, grp) in groups.iter().enumerate() {
            let g_dir = out_dir.join(grp);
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
                if resynthesize_lcod_to_wav(&raw, &e_lcod.table_item_offsets, &tables, hop_samples, sample_rate, &wav_p).is_ok() {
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
            .arg("--input")
            .arg(s5l_path.parent().unwrap_or(&s5l_path))
            .arg("--output")
            .arg(&temp_nofs);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let status = cmd.status();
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
    let p = ioff as usize;
    if p + 10 > raw.len() {
        return None;
    }
    let blk = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
    if blk < 30 || p + blk > raw.len() {
        return None;
    }
    let row = &raw[p + 6..p + blk - 4];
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

        let mut cat_k = gname.as_bytes().to_vec();
        cat_k.extend_from_slice(&[0x82, 0x93]);
        let unit_names: Vec<String> = entries
            .get(&cat_k)
            .map(|e| decode_feff_strings(&e.data).remove("entries").unwrap_or_default())
            .unwrap_or_default();

        for uname in &unit_names {
            let mut k_txt = gname.as_bytes().to_vec();
            k_txt.extend_from_slice(&[0x82, 0xA1, 0x82]);
            k_txt.extend_from_slice(uname.as_bytes());
            k_txt.extend_from_slice(&[0x81, b't', b'x', b't']);

            let mut k_lcod = gname.as_bytes().to_vec();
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

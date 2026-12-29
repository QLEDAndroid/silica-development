use std::collections::HashMap;
use std::f64::consts::PI;

pub const NOFS_MAGIC: u32 = 0x0000_F580;
pub const NOFS_VERSION: u32 = 10;
pub const NOFS_PAGE_SIZE: usize = 4096;
pub const NOFS_HEADER_MAX_ENTRIES: usize = 339;
pub const NOFS_TABLE_MAX_ITEMS: usize = 509;

pub const NOFS_TYPE_PLAINTEXT: u16 = 0x0001;
pub const NOFS_TYPE_TABLE_ITEM: u16 = 0x0010;
pub const NOFS_TYPE_TABLE_HEADER: u16 = 0x0100;
pub const NOFS_TYPE_TABLE_PAGE: u16 = 0x0200;
pub const NOFS_TYPE_FILE_HEADER_HEAD: u16 = 0x1000;
pub const NOFS_TYPE_FILE_HEADER_NODE: u16 = 0x2000;

pub fn nofs_encode_path_bytes(raw: &[u8]) -> Vec<u8> {
    raw.iter()
        .map(|&b| match b {
            b'/' => 0x82,
            b'.' => 0x81,
            other => other,
        })
        .collect()
}

pub fn nofs_hash_name(name_bytes: &[u8]) -> u32 {
    if name_bytes.is_empty() {
        return 0x811C_9DC5;
    }
    let run_fnv = |seed: u32| -> (u32, u32, u32) {
        let mut h = seed;
        let mut prev_h = h;
        let mut last_sx = 0u32;
        for &b in name_bytes {
            prev_h = h;
            last_sx = (b as i8 as i32) as u32;
            h = (h ^ last_sx).wrapping_mul(0x0100_0193);
        }
        (h, prev_h, last_sx)
    };
    let (h, prev_h, last_sx) = run_fnv(0x811C_9DC5);
    if prev_h == last_sx {
        run_fnv(0x250C_8F7F).0
    } else {
        h
    }
}

pub fn lcg_xor_bytes(data: &[u8]) -> Vec<u8> {
    let mut state: u8 = 0xE0;
    let mut out = Vec::with_capacity(data.len());
    for &b in data {
        out.push(b ^ state);
        state = state.wrapping_mul(109).wrapping_add(57);
    }
    out
}

enum NofsPayload {
    PlainText(Vec<u8>),
    Table {
        col_desc: Vec<u8>,
        items: Vec<Vec<u8>>,
    },
}

struct NofsEntry {
    raw_name: Vec<u8>,
    token: u32,
    payload: NofsPayload,
}

pub struct NofsWriter {
    entries: Vec<NofsEntry>,
}

impl NofsWriter {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn add_plaintext(&mut self, name: &[u8], data: Vec<u8>, encode_sep: bool) {
        let raw_name = if encode_sep {
            nofs_encode_path_bytes(name)
        } else {
            name.to_vec()
        };
        let token = nofs_hash_name(&raw_name);
        self.entries.push(NofsEntry {
            raw_name,
            token,
            payload: NofsPayload::PlainText(data),
        });
    }

    pub fn add_table(&mut self, name: &[u8], col_desc: Vec<u8>, items: Vec<Vec<u8>>, encode_sep: bool) {
        let raw_name = if encode_sep {
            nofs_encode_path_bytes(name)
        } else {
            name.to_vec()
        };
        let token = nofs_hash_name(&raw_name);
        self.entries.push(NofsEntry {
            raw_name,
            token,
            payload: NofsPayload::Table { col_desc, items },
        });
    }

    pub fn serialize(&self) -> Vec<u8> {
        let num_entries = self.entries.len();
        let num_header_pages = ((num_entries + NOFS_HEADER_MAX_ENTRIES - 1) / NOFS_HEADER_MAX_ENTRIES).max(1);
        let body_start: u64 = 16 + (NOFS_PAGE_SIZE * num_header_pages) as u64;

        let mut body = Vec::<u8>::new();
        let mut entry_offsets = Vec::<u64>::with_capacity(num_entries);

        for ent in &self.entries {
            let cur_abs = body_start + body.len() as u64;
            entry_offsets.push(cur_abs);
            let name_len = ent.raw_name.len() as u16;

            match &ent.payload {
                NofsPayload::PlainText(data) => {
                    let data_len = data.len() as u32;
                    let entry_size = (16 + ent.raw_name.len() + data.len()) as u32;
                    body.extend_from_slice(&entry_size.to_le_bytes());
                    body.extend_from_slice(&NOFS_TYPE_PLAINTEXT.to_le_bytes());
                    body.extend_from_slice(&name_len.to_le_bytes());
                    body.extend_from_slice(&ent.raw_name);
                    body.extend_from_slice(&data_len.to_le_bytes());
                    body.extend_from_slice(data);
                    body.extend_from_slice(&entry_size.to_le_bytes());
                }
                NofsPayload::Table { col_desc, items } => {
                    let data_size_field = (8 + col_desc.len()) as u32;
                    let inner_len = 2 + ent.raw_name.len() + 4 + data_size_field as usize;
                    let th_block_size = (10 + inner_len) as u32;
                    let table_first_page_off = cur_abs + th_block_size as u64;

                    body.extend_from_slice(&th_block_size.to_le_bytes());
                    body.extend_from_slice(&NOFS_TYPE_TABLE_HEADER.to_le_bytes());
                    body.extend_from_slice(&name_len.to_le_bytes());
                    body.extend_from_slice(&ent.raw_name);
                    body.extend_from_slice(&data_size_field.to_le_bytes());
                    body.extend_from_slice(&table_first_page_off.to_le_bytes());
                    body.extend_from_slice(col_desc);
                    body.extend_from_slice(&th_block_size.to_le_bytes());

                    let num_items = items.len();
                    let num_table_pages = ((num_items + NOFS_TABLE_MAX_ITEMS - 1) / NOFS_TABLE_MAX_ITEMS).max(1);
                    let items_start_off = table_first_page_off + (NOFS_PAGE_SIZE * num_table_pages) as u64;

                    let mut item_offsets = Vec::<u64>::with_capacity(num_items);
                    let mut items_blob = Vec::<u8>::new();
                    for item in items {
                        item_offsets.push(items_start_off + items_blob.len() as u64);
                        let item_blk = (10 + item.len()) as u32;
                        items_blob.extend_from_slice(&item_blk.to_le_bytes());
                        items_blob.extend_from_slice(&NOFS_TYPE_TABLE_ITEM.to_le_bytes());
                        items_blob.extend_from_slice(item);
                        items_blob.extend_from_slice(&item_blk.to_le_bytes());
                    }

                    for p_idx in 0..num_table_pages {
                        let mut page = vec![0u8; NOFS_PAGE_SIZE];
                        page[0..4].copy_from_slice(&(NOFS_PAGE_SIZE as u32).to_le_bytes());
                        page[4..6].copy_from_slice(&NOFS_TYPE_TABLE_PAGE.to_le_bytes());
                        let s0 = p_idx * NOFS_TABLE_MAX_ITEMS;
                        let s1 = ((p_idx + 1) * NOFS_TABLE_MAX_ITEMS).min(num_items);
                        for (j, &ioff) in item_offsets[s0..s1].iter().enumerate() {
                            let off = 6 + j * 8;
                            page[off..off + 8].copy_from_slice(&ioff.to_le_bytes());
                        }
                        let next_off: u64 = if p_idx + 1 < num_table_pages {
                            table_first_page_off + ((p_idx + 1) * NOFS_PAGE_SIZE) as u64
                        } else {
                            0
                        };
                        page[0xFF4..0xFFC].copy_from_slice(&next_off.to_le_bytes());
                        page[0xFFC..0x1000].copy_from_slice(&(NOFS_PAGE_SIZE as u32).to_le_bytes());
                        body.extend_from_slice(&page);
                    }
                    body.extend_from_slice(&items_blob);
                }
            }
        }

        let mut header_pages = Vec::<u8>::with_capacity(num_header_pages * NOFS_PAGE_SIZE);
        for p_idx in 0..num_header_pages {
            let mut page = vec![0u8; NOFS_PAGE_SIZE];
            let p_type = if p_idx == 0 {
                NOFS_TYPE_FILE_HEADER_HEAD
            } else {
                NOFS_TYPE_FILE_HEADER_NODE
            };
            page[0..4].copy_from_slice(&(NOFS_PAGE_SIZE as u32).to_le_bytes());
            page[4..6].copy_from_slice(&p_type.to_le_bytes());
            let s0 = p_idx * NOFS_HEADER_MAX_ENTRIES;
            let s1 = ((p_idx + 1) * NOFS_HEADER_MAX_ENTRIES).min(num_entries);
            for (j, e_i) in (s0..s1).enumerate() {
                let off = 6 + j * 12;
                page[off..off + 4].copy_from_slice(&self.entries[e_i].token.to_le_bytes());
                page[off + 4..off + 12].copy_from_slice(&entry_offsets[e_i].to_le_bytes());
            }
            let next_hdr: u64 = if p_idx + 1 < num_header_pages {
                16 + ((p_idx + 1) * NOFS_PAGE_SIZE) as u64
            } else {
                0
            };
            page[0xFF4..0xFFC].copy_from_slice(&next_hdr.to_le_bytes());
            page[0xFFC..0x1000].copy_from_slice(&(NOFS_PAGE_SIZE as u32).to_le_bytes());
            header_pages.extend_from_slice(&page);
        }

        let total_size = (16 + header_pages.len() + body.len()) as u64;
        let mut out = Vec::with_capacity(total_size as usize);
        out.extend_from_slice(&NOFS_MAGIC.to_le_bytes());
        out.extend_from_slice(&NOFS_VERSION.to_le_bytes());
        out.extend_from_slice(&total_size.to_le_bytes());
        out.extend_from_slice(&header_pages);
        out.extend_from_slice(&body);
        out
    }
}

pub enum FeffRow {
    Str(String, Vec<String>),
    F64(String, Vec<f64>),
    I32(String, Vec<i32>),
    StrEntries(String, Vec<String>),
}

pub fn encode_feff_config(rows: &[FeffRow]) -> Vec<u8> {
    let mut out = Vec::<u8>::new();
    out.extend_from_slice(&0x0000_FEFFu32.to_le_bytes());
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for (row_idx, row) in rows.iter().enumerate() {
        let (tag, key) = match row {
            FeffRow::Str(k, _) => (0u32, k.as_str()),
            FeffRow::F64(k, _) => (1u32, k.as_str()),
            FeffRow::I32(k, _) => (2u32, k.as_str()),
            FeffRow::StrEntries(k, _) => (3u32, k.as_str()),
        };
        let k_enc = lcg_xor_bytes(key.as_bytes());
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&(row_idx as u32).to_le_bytes());
        out.extend_from_slice(&(k_enc.len() as u16).to_le_bytes());
        out.extend_from_slice(&k_enc);
        match row {
            FeffRow::Str(_, vals) | FeffRow::StrEntries(_, vals) => {
                out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                for s in vals {
                    let sb = s.as_bytes();
                    out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
                    out.extend_from_slice(sb);
                }
            }
            FeffRow::F64(_, vals) => {
                out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            FeffRow::I32(_, vals) => {
                out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                for &v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

pub fn to_canonical_pitch(label: &str) -> String {
    let tail = label.rsplit('_').next().unwrap_or(label).trim();
    let chars: Vec<char> = tail.chars().collect();
    if chars.len() >= 2 && chars[0].is_ascii_alphabetic() {
        let letter = chars[0].to_ascii_uppercase();
        if "ABCDEFG".contains(letter) {
            let rest: String = chars[1..].iter().collect();
            if let Some(oct) = rest.strip_prefix('#').or_else(|| rest.strip_prefix('s')).or_else(|| rest.strip_prefix('S')) {
                if oct.chars().all(|c| c.is_ascii_digit()) && !oct.is_empty() {
                    return format!("{letter}#{oct}");
                }
            } else if let Some(oct) = rest.strip_prefix('b') {
                if oct.chars().all(|c| c.is_ascii_digit()) && !oct.is_empty() {
                    return format!("{letter}b{oct}");
                }
            } else if rest.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty() {
                return format!("{letter}{rest}");
            }
        }
    }
    "C4".to_string()
}

pub fn build_root_config_x91(
    language: &str,
    phoneset: &str,
    group_names: &[String],
    group_labels: &[String],
    pitch_names: &[String],
    voice_color_groups: &[String],
    hop_samples: usize,
    sample_rate: usize,
    use_enc_only: bool,
) -> Vec<u8> {
    let vc_set: std::collections::HashSet<&str> =
        voice_color_groups.iter().map(|s| s.as_str()).collect();
    let mut all_labels: Vec<String> = Vec::with_capacity(group_names.len());
    let mut base_group_labels: Vec<String> = Vec::new();
    let mut group_mapdir_rows = Vec::new();
    let mut pt_model_rows = Vec::new();
    let mut pitch_map_rows = Vec::new();

    for (g_idx, (g_dir, p_str)) in group_names.iter().zip(pitch_names.iter()).enumerate() {
        let g_lbl = group_labels
            .get(g_idx)
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| g_dir.clone());
        all_labels.push(g_lbl.clone());
        let is_base_g = !vc_set.contains(g_lbl.as_str()) && !vc_set.contains(g_dir.as_str());
        // CRITICAL (verified against official multi-pitch R2 STD .nofs specification):
        // Each group_mapdir MUST be a separate 3-element row, and each pt_model MUST be a separate 2-element row!
        group_mapdir_rows.push(FeffRow::Str(
            "group_mapdir".to_string(),
            vec![g_lbl.clone(), g_dir.clone(), String::new()],
        ));

        if is_base_g {
            base_group_labels.push(g_lbl.clone());
            let canon_p = to_canonical_pitch(if p_str.is_empty() { g_dir } else { p_str });
            pitch_map_rows.push(FeffRow::Str("pitch_map".to_string(), vec![g_lbl.clone(), canon_p]));
        }

        pt_model_rows.push(FeffRow::Str(
            "pt_model".to_string(),
            vec![g_lbl.clone(), format!("pt_model_{g_idx}")],
        ));
        if g_dir != &g_lbl {
            pt_model_rows.push(FeffRow::Str(
                "pt_model".to_string(),
                vec![g_dir.clone(), format!("pt_model_{g_idx}")],
            ));
        }
    }

    if base_group_labels.is_empty() {
        base_group_labels = all_labels.clone();
    }
    let default_group = base_group_labels
        .get(base_group_labels.len() / 2)
        .cloned()
        .unwrap_or_else(|| "C4".to_string());

    let group_priority = if all_labels.len() <= 1 {
        Vec::new()
    } else {
        let c_idx = base_group_labels
            .iter()
            .position(|g| g == &default_group)
            .unwrap_or(base_group_labels.len() / 2);
        let mut pri = vec![base_group_labels[c_idx].clone()];
        for step in 1..base_group_labels.len() {
            if c_idx + step < base_group_labels.len() {
                pri.push(base_group_labels[c_idx + step].clone());
            }
            if c_idx >= step {
                pri.push(base_group_labels[c_idx - step].clone());
            }
        }
        for g in &all_labels {
            if !pri.contains(g) {
                pri.push(g.clone());
            }
        }
        pri
    };

    // Exact row ordering & types matching verified R2 STD use_enc_only=1 specification
    let mut rows: Vec<FeffRow> = vec![
        FeffRow::Str("language".into(), vec![language.into()]),
        FeffRow::Str("phoneset".into(), vec![phoneset.into()]),
        FeffRow::I32("use_enc_only".into(), vec![if use_enc_only { 1 } else { 0 }]),
        FeffRow::Str("ac_ext".into(), vec!["lcod".into()]),
        FeffRow::F64("ac_order".into(), vec![72.0]),
        FeffRow::F64("ac_thop".into(), vec![hop_samples as f64, sample_rate as f64]),
        FeffRow::I32("ac_enc".into(), vec![1]),
        FeffRow::I32("ac_thumb".into(), vec![1]),
        FeffRow::Str("ac_dtw_window".into(), vec!["itakura".into()]),
        FeffRow::F64("ac_dtw_radius".into(), vec![0.2]),
        FeffRow::F64("ac_floor".into(), vec![-6.0]),
        FeffRow::Str("voc_ext".into(), vec!["llsm".into()]),
        FeffRow::F64("voc_thop".into(), vec![hop_samples as f64, sample_rate as f64]),
        FeffRow::F64("voc_thop_output".into(), vec![0.005]),
        FeffRow::F64("voc_maxnhar".into(), vec![120.0]),
        FeffRow::F64("voc_maxnhar_e".into(), vec![5.0]),
        FeffRow::F64("voc_npsd".into(), vec![256.0]),
        FeffRow::F64("voc_fnyq".into(), vec![sample_rate as f64 * 0.5]),
        FeffRow::F64("voc_nchannel".into(), vec![4.0]),
        FeffRow::F64("voc_chanfreq".into(), vec![3000.0, 6000.0, 10000.0]),
        FeffRow::F64("voc_nspec".into(), vec![1025.0]),
        FeffRow::F64("voc_lipradius".into(), vec![1.5]),
        FeffRow::F64("voc_order_spec".into(), vec![64.0]),
        FeffRow::F64("voc_order_bap".into(), vec![5.0]),
        FeffRow::F64("voc_adjust_rd_below".into(), vec![0.0]),
        FeffRow::F64("voc_adjust_rd_above".into(), vec![0.0]),
        FeffRow::F64("voc_default_formant_scale".into(), vec![1.0]),
        FeffRow::Str("default_group".into(), vec![default_group]),
        FeffRow::Str("group_priority".into(), group_priority),
    ];
    rows.extend(group_mapdir_rows);

    if !use_enc_only || group_names.len() > 1 {
        rows.extend(pitch_map_rows);
    }

    rows.push(FeffRow::Str("pt_group".into(), base_group_labels));
    rows.extend(pt_model_rows);

    rows.extend(vec![
        FeffRow::F64("dur_offset_svwl".into(), vec![0.25]),
        FeffRow::F64("concat_reg_warp".into(), vec![1.0]),
        FeffRow::F64("concat_reg_fade".into(), vec![0.25]),
        FeffRow::I32("concat_force_ct".into(), vec![0]),
        FeffRow::Str(
            "ude_ensemble".into(),
            vec!["0".into(), "1".into(), "2".into(), "3".into(), "4".into()],
        ),
        FeffRow::Str("ude_arch".into(), vec!["factorized".into()]),
        FeffRow::Str("res_generator".into(), vec!["psdres.weights".into()]),
        FeffRow::F64("res_db_ceil".into(), vec![12.0]),
        FeffRow::F64("res_db_floor".into(), vec![-24.0]),
        FeffRow::Str(
            "unitsynth".into(),
            vec![String::new(), String::new()],
        ),
        FeffRow::F64("pf_eq_voiced".into(), vec![0.0, 0.0, 8000.0, 0.0, 12000.0, -1.5, 24000.0, -1.5]),
        FeffRow::F64("pf_eq_unvoiced".into(), vec![0.0, -3.0, 6000.0, -3.0, 8000.0, 0.0, 24000.0, 0.0]),
    ]);
    // Donor-free builds omit dummy unitsynth_embd rows (pure LLSM concatenation parity).

    encode_feff_config(&rows)
}

pub fn build_group_catalogue(unit_names: &[String]) -> Vec<u8> {
    encode_feff_config(&[FeffRow::StrEntries("entries".into(), unit_names.to_vec())])
}

pub fn build_pt_model0_stream(native_f0_hz: Option<f32>, nyquist_hz: f32) -> Vec<u8> {
    let Some(raw_hz) = native_f0_hz.filter(|&hz| (60.0..=1200.0).contains(&hz)) else {
        // 0-component zero-delta pass-through (1,288 floats) matching Python R2 headroom calibration
        let mut floats: Vec<f32> = Vec::with_capacity(1288);
        floats.extend_from_slice(&[0.0, 1.0, 1025.0, 256.0, 0.0, 0.0, 0.0]);
        floats.resize(floats.len() + 1025 + 256, 0.0);
        let mut bytes = Vec::with_capacity(floats.len() * 4);
        for f in floats {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        return bytes;
    };
    let f0_ref = raw_hz.clamp(60.0, 1200.0);
    let vt_down = vec![4.5f32; 1025];
    let mut vt_up = Vec::with_capacity(1025);
    for i in 0..1025 {
        let hz = (i as f64 / 1024.0) * nyquist_hz as f64;
        let tilt = if hz <= 1200.0 {
            0.0
        } else if hz <= 4000.0 {
            let t = (hz - 1200.0) / 2800.0;
            -2.0 * (0.5 - 0.5 * (PI * t).cos())
        } else {
            -2.0
        };
        vt_up.push((-7.0 + tilt) as f32);
    }
    let nm_zero = vec![0.0f32; 256];

    let mut floats: Vec<f32> = Vec::with_capacity(24000);
    floats.push(2.0);
    floats.push(1.0);
    // Base zero component
    floats.extend_from_slice(&[1025.0, 256.0, 0.0, 0.0, 0.0]);
    floats.resize(floats.len() + 1025 + 256, 0.0);

    let mut push_comp = |lower: f32, upper: f32, rd_delta: f32, vt: &[f32]| {
        floats.extend_from_slice(&[8.0, 64.0]);
        floats.extend(std::iter::repeat(0.125f32).take(8));
        floats.extend(std::iter::repeat(0.0f32).take(512));
        floats.extend(std::iter::repeat(100.0f32).take(512));
        floats.extend_from_slice(&[1025.0, 256.0, lower, upper]);
        floats.extend(std::iter::repeat(rd_delta).take(8));
        for _ in 0..8 {
            floats.extend_from_slice(vt);
        }
        for _ in 0..8 {
            floats.extend_from_slice(&nm_zero);
        }
    };
    push_comp(f0_ref, f0_ref * 0.5, 0.04, &vt_down);
    push_comp(f0_ref, f0_ref * 2.0, 0.16, &vt_up);

    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub fn build_res_generator_stream() -> Vec<u8> {
    // Exact 132,743-float (530,972-byte) zero-residual PsdResidual stream:
    // [256.0] + lower[256](-100.0) + upper[256](-20.0) + offset[256](0.0)
    // + Linear(128, 256) zero weights & bias
    // + Linear(768, 128) zero weights, bias=[0.0]*256 + [-20.0]*512
    let mut floats: Vec<f32> = Vec::with_capacity(132_743);
    floats.push(256.0);
    floats.extend(std::iter::repeat(-100.0f32).take(256));
    floats.extend(std::iter::repeat(-20.0f32).take(256));
    floats.extend(std::iter::repeat(0.0f32).take(256));

    // Linear layer 1: [rows=128, cols=256, rows=128] + w + b
    floats.push(128.0);
    floats.push(256.0);
    floats.push(128.0);
    floats.extend(std::iter::repeat(0.0f32).take(128 * 256 + 128));

    // Linear layer 2: [rows=768, cols=128, rows=768] + w + b
    floats.push(768.0);
    floats.push(128.0);
    floats.push(768.0);
    floats.extend(std::iter::repeat(0.0f32).take(768 * 128));
    floats.extend(std::iter::repeat(0.0f32).take(256));
    floats.extend(std::iter::repeat(-20.0f32).take(512));

    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub fn build_scratch_ude(
    phoneme_inv: &[&str],
    ph_durs: &HashMap<String, Vec<f64>>,
    base_dur: f64,
    member_idx: usize,
) -> Vec<u8> {
    let p_cnt = phoneme_inv.len();
    let mut emb32 = vec![0.0f32; p_cnt * 32];
    let emb16 = vec![0.0f32; p_cnt * 16];
    let mut w2 = vec![0.0f32; 64 * 48];
    let b2 = vec![0.0f32; 64];
    let mut w3 = vec![0.0f32; 32 * 64];
    let b3 = vec![0.0f32; 32];
    let w4 = vec![0.0f32; 64 * 48];
    let b4 = vec![0.0f32; 64];
    let w5 = vec![0.0f32; 32 * 64];
    let b5 = vec![0.0f32; 32];
    let mut w6 = vec![0.0f32; 96];
    let spread = (1.0 + 0.0075 * (member_idx as f64 - 2.0)) as f32;
    let b6 = vec![0.0f32];

    // Encode strictly positive measured durations (>0) into emb32[pi * 32] so fast consonants
    // shorter than base_dur are never zeroed out by ReLU in Lin2/Lin3 (also <0.1% linear in tanh).
    for (pi, &pnm) in phoneme_inv.iter().enumerate() {
        let mut med = base_dur;
        if let Some(ds) = ph_durs.get(pnm) {
            if !ds.is_empty() {
                let mut sorted = ds.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                med = sorted[sorted.len() / 2];
                if pnm == "dx" {
                    med = med.clamp(0.026, 0.044);
                } else if matches!(pnm, "k" | "t" | "p" | "ky" | "ty" | "py" | "kw" | "g" | "d" | "b" | "gy" | "dy" | "by" | "gw" | "ph" | "kh" | "p_t" | "t_t" | "k_t") {
                    med = med.clamp(0.046, 0.068);
                } else if matches!(pnm, "ts" | "ch" | "jh" | "tr" | "dr" | "tsh" | "ts\\" | "ts\\h" | "ts\\_h" | "ts`" | "ts`h" | "dz\\") {
                    med = med.clamp(0.058, 0.084);
                } else if matches!(pnm, "s" | "sh" | "f" | "th" | "z" | "zh" | "v" | "dh" | "C" | "x" | "s\\" | "s`" | "s_t") {
                    med = med.clamp(0.052, 0.090);
                } else if matches!(pnm, "m" | "n" | "my" | "ny" | "J") {
                    med = med.clamp(0.040, 0.058);
                } else if matches!(pnm, "l" | "r" | "w" | "y" | "hh" | "h" | "hy" | "ng" | "4" | "j") {
                    med = med.clamp(0.036, 0.072);
                }
            }
        }
        emb32[pi * 32] = med.clamp(0.024, 0.140) as f32;
    }
    w2[0] = 1.0;
    w3[0] = 1.0;
    w6[0] = spread;

    let mut floats: Vec<f32> = Vec::new();
    floats.push(p_cnt as f32);
    floats.push(32.0);
    floats.extend_from_slice(&emb32);
    floats.push(p_cnt as f32);
    floats.push(16.0);
    floats.extend_from_slice(&emb16);

    let mut push_lin = |out_d: usize, in_d: usize, w: &[f32], b: &[f32]| {
        floats.push(out_d as f32);
        floats.push(in_d as f32);
        floats.push(out_d as f32);
        floats.extend_from_slice(w);
        floats.extend_from_slice(b);
    };
    push_lin(64, 48, &w2, &b2);
    push_lin(32, 64, &w3, &b3);
    push_lin(64, 48, &w4, &b4);
    push_lin(32, 64, &w5, &b5);
    push_lin(1, 96, &w6, &b6);

    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub fn build_unitsynth_encoder_stream(num_phones: usize) -> Vec<u8> {
    // Minimal neutral directional encoder stream for use_enc_only=0 mode
    let mut floats: Vec<f32> = Vec::new();
    let p = num_phones.max(1);
    floats.push(p as f32);
    floats.push(32.0);
    floats.extend(std::iter::repeat(0.0f32).take(p * 32));
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

/// Encode target substitution rules (`\x92` member, `0xFDFD` magic).
/// Matches SynthV R2 STD and Dahlia `records.py:encode_rules`.
pub fn encode_substitution_rules(rules: &[crate::project::SubstitutionRule]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0x0000_FDFDi32.to_le_bytes());
    out.extend_from_slice(&(rules.len() as i32).to_le_bytes());
    for rule in rules {
        out.extend_from_slice(&rule.weight.to_le_bytes());
        out.extend_from_slice(&5i32.to_le_bytes());
        for tok in &rule.target {
            let b = tok.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        for tok in &rule.source {
            let b = tok.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct NofsReport {
    pub name: String,
    pub version: String,
    pub vendor: String,
    pub language: String,
    pub phoneset: String,
    pub variant: String,
    pub sample_rate_hz: f64,
    pub file_size_bytes: usize,
    pub groups: Vec<(String, usize)>,
    pub ude_count: usize,
    pub timbre_count: usize,
    pub has_psdres: bool,
    pub has_unitsynth: bool,
    pub has_rules: bool,
    pub problems: Vec<String>,
}

fn read_u16_le(data: &[u8], pos: &mut usize) -> Result<u16, String> {
    let end = pos.checked_add(2).ok_or_else(|| "Offset overflow reading u16".to_string())?;
    if end > data.len() {
        return Err("Unexpected EOF reading u16".into());
    }
    let v = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
    *pos = end;
    Ok(v)
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let end = pos.checked_add(4).ok_or_else(|| "Offset overflow reading u32".to_string())?;
    if end > data.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos = end;
    Ok(v)
}

fn read_u64_le(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let end = pos.checked_add(8).ok_or_else(|| "Offset overflow reading u64".to_string())?;
    if end > data.len() {
        return Err("Unexpected EOF reading u64".into());
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(u64::from_le_bytes(buf))
}

fn read_f64_le(data: &[u8], pos: &mut usize) -> Result<f64, String> {
    let end = pos.checked_add(8).ok_or_else(|| "Offset overflow reading f64".to_string())?;
    if end > data.len() {
        return Err("Unexpected EOF reading f64".into());
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&data[*pos..end]);
    *pos = end;
    Ok(f64::from_le_bytes(buf))
}

fn read_lp_bytes<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let n = read_u16_le(data, pos)? as usize;
    let end = pos.checked_add(n).ok_or_else(|| "Offset overflow reading length-prefixed bytes".to_string())?;
    if end > data.len() {
        return Err("Unexpected EOF reading length-prefixed bytes".into());
    }
    let out = &data[*pos..end];
    *pos = end;
    Ok(out)
}

#[derive(Debug, Clone)]
enum DecodedVal {
    Strs(Vec<String>),
    F64s(Vec<f64>),
    Flags(Vec<u32>),
}

fn decode_feff_rows(blob: &[u8]) -> Result<Vec<(String, DecodedVal)>, String> {
    let mut pos = 0usize;
    let magic = read_u32_le(blob, &mut pos)?;
    if magic != 0x0000_FEFF {
        return Err(format!("Bad FEFF magic: 0x{magic:08X}"));
    }
    let count = read_u32_le(blob, &mut pos)? as usize;
    let max_possible_rows = (blob.len().saturating_sub(pos)) / 14;
    if count > max_possible_rows {
        return Err(format!("FEFF row count {count} exceeds payload size"));
    }
    let mut rows = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let kind = read_u32_le(blob, &mut pos)?;
        let _idx = read_u32_le(blob, &mut pos)?;
        let enc_key = read_lp_bytes(blob, &mut pos)?;
        let key = String::from_utf8_lossy(&lcg_xor_bytes(enc_key)).to_string();
        let n = read_u32_le(blob, &mut pos)? as usize;
        let rem = blob.len().saturating_sub(pos);
        let val = match kind {
            0 | 3 => {
                if n > rem / 2 {
                    return Err("FEFF string array count exceeds payload size".into());
                }
                let mut vs = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    let b = read_lp_bytes(blob, &mut pos)?;
                    vs.push(String::from_utf8_lossy(b).to_string());
                }
                DecodedVal::Strs(vs)
            }
            1 => {
                if n > rem / 8 {
                    return Err("FEFF f64 array count exceeds payload size".into());
                }
                let mut vs = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    vs.push(read_f64_le(blob, &mut pos)?);
                }
                DecodedVal::F64s(vs)
            }
            _ => {
                if n > rem / 4 {
                    return Err("FEFF flag array count exceeds payload size".into());
                }
                let mut vs = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    vs.push(read_u32_le(blob, &mut pos)?);
                }
                DecodedVal::Flags(vs)
            }
        };
        rows.push((key, val));
    }
    Ok(rows)
}

fn is_valid_note_name(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes.len() > 3 {
        return false;
    }
    if !matches!(bytes[0], b'A'..=b'G') {
        return false;
    }
    if bytes.len() == 2 {
        bytes[1].is_ascii_digit()
    } else {
        matches!(bytes[1], b'#' | b'b') && bytes[2].is_ascii_digit()
    }
}

/// Inspect and validate a compiled R2 STD `.nofs` v10 binary (ported from Dahlia `bankinfo.py`).
pub fn inspect_nofs_bytes(data: &[u8]) -> Result<NofsReport, String> {
    if data.len() < 16 + NOFS_PAGE_SIZE {
        return Err("File too small to be a valid .nofs v10 archive".into());
    }
    let mut pos = 0usize;
    let magic = read_u32_le(data, &mut pos)?;
    let version = read_u32_le(data, &mut pos)?;
    let _file_len = read_u64_le(data, &mut pos)?;
    if magic != NOFS_MAGIC {
        return Err(format!("Invalid NOFS magic: 0x{magic:08X} (expected 0x0000F580)"));
    }
    if version != NOFS_VERSION {
        return Err(format!("Unsupported NOFS version: {version} (expected 10)"));
    }

    // Walk header pages to index all named plaintext members (with cycle detection)
    let mut members: HashMap<Vec<u8>, Vec<u8>> = HashMap::new();
    let mut seen_pages: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut page_off_u64 = 16u64;
    while page_off_u64 != 0 && seen_pages.len() < 1024 && seen_pages.insert(page_off_u64) {
        let Ok(page_off) = usize::try_from(page_off_u64) else { break; };
        if page_off.checked_add(NOFS_PAGE_SIZE).map_or(true, |end| end > data.len()) {
            break;
        }
        let p_type = u16::from_le_bytes([data[page_off + 4], data[page_off + 5]]);
        if p_type != NOFS_TYPE_FILE_HEADER_HEAD && p_type != NOFS_TYPE_FILE_HEADER_NODE {
            break;
        }
        for i in 0..NOFS_HEADER_MAX_ENTRIES {
            let e_off = page_off + 6 + i * 12;
            let _tok = u32::from_le_bytes([
                data[e_off],
                data[e_off + 1],
                data[e_off + 2],
                data[e_off + 3],
            ]);
            let mut off_buf = [0u8; 8];
            off_buf.copy_from_slice(&data[e_off + 4..e_off + 12]);
            let blk_off_u64 = u64::from_le_bytes(off_buf);
            let Ok(blk_off) = usize::try_from(blk_off_u64) else { continue; };
            if blk_off == 0 || blk_off.checked_add(10).map_or(true, |end| end > data.len()) {
                continue;
            }
            let b_type = u16::from_le_bytes([data[blk_off + 4], data[blk_off + 5]]);
            if b_type == NOFS_TYPE_PLAINTEXT {
                let mut bp = blk_off + 6;
                if let Ok(raw_name) = read_lp_bytes(data, &mut bp) {
                    if let Ok(dlen) = read_u32_le(data, &mut bp) {
                        let dlen = dlen as usize;
                        if let Some(end) = bp.checked_add(dlen) {
                            if end <= data.len() {
                                members.insert(raw_name.to_vec(), data[bp..end].to_vec());
                            }
                        }
                    }
                }
            }
        }
        let mut next_buf = [0u8; 8];
        next_buf.copy_from_slice(&data[page_off + 0xFF4..page_off + 0xFFC]);
        page_off_u64 = u64::from_le_bytes(next_buf);
    }

    let cfg_blob = members
        .get(b"\x91".as_slice())
        .ok_or_else(|| "Missing root config member 0x91".to_string())?;
    let rows = decode_feff_rows(cfg_blob)?;

    let mut single_str: HashMap<String, Vec<String>> = HashMap::new();
    let mut single_f64: HashMap<String, Vec<f64>> = HashMap::new();
    let mut single_flg: HashMap<String, Vec<u32>> = HashMap::new();
    let mut multi_str: HashMap<String, Vec<Vec<String>>> = HashMap::new();

    for (k, v) in rows {
        match v {
            DecodedVal::Strs(vs) => {
                multi_str.entry(k.clone()).or_default().push(vs.clone());
                single_str.insert(k, vs);
            }
            DecodedVal::F64s(vs) => {
                single_f64.insert(k, vs);
            }
            DecodedVal::Flags(vs) => {
                single_flg.insert(k, vs);
            }
        }
    }

    let get_meta = |k: &[u8]| -> String {
        members
            .get(k)
            .map(|b| String::from_utf8_lossy(b).to_string())
            .unwrap_or_default()
    };

    let name = get_meta(b".name");
    let version_str = get_meta(b".version");
    let vendor = get_meta(b".vendor");
    let language = single_str
        .get("language")
        .and_then(|v| v.first())
        .cloned()
        .unwrap_or_else(|| get_meta(b".language"));
    let phoneset = single_str
        .get("phoneset")
        .and_then(|v| v.first())
        .cloned()
        .unwrap_or_else(|| get_meta(b".phoneset"));
    let encoder = single_flg
        .get("use_enc_only")
        .and_then(|v| v.first())
        .copied()
        .unwrap_or(1)
        != 0;
    let variant = if encoder { "encoder" } else { "stored" }.to_string();
    let voc_fnyq = single_f64
        .get("voc_fnyq")
        .and_then(|v| v.first())
        .copied()
        .unwrap_or(0.0);

    let mut problems = Vec::new();

    if (language == "japanese" && phoneset != "romaji")
        || (language == "mandarin" && phoneset != "xsampa")
    {
        problems.push(format!(
            "Language/phoneset mismatch: {language}/{phoneset}"
        ));
    }

    let us_net = single_str
        .get("unitsynth")
        .and_then(|v| v.first())
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    if encoder && us_net {
        problems.push(
            "Encoder-only banks must leave unitsynth empty"
                .into(),
        );
    }

    const F0_CONFLICT: [&str; 10] = [
        "f0model", "f0model-g2a", "f0model-g2b", "f0model-g3", "f0model-g4",
        "f0model-g5", "f0model-g5d", "f0model-dds", "f0model-dds2", "f0model-dds3",
    ];
    for fk in F0_CONFLICT {
        if members.contains_key(fk.as_bytes()) {
            problems.push(format!(
                "Bank-owned F0 model '{fk}' conflicts with shared R2 STD F0 model"
            ));
        }
    }

    let expected_sr = single_f64
        .get("ac_thop")
        .and_then(|v| v.get(1))
        .copied()
        .filter(|&sr| sr >= 16000.0 && sr <= 96000.0)
        .unwrap_or(44100.0);
    let expected_geom: [(&str, f64); 9] = [
        ("voc_order_spec", 64.0),
        ("voc_order_bap", 5.0),
        ("voc_nspec", 1025.0),
        ("voc_npsd", 256.0),
        ("voc_nchannel", 4.0),
        ("voc_maxnhar_e", 5.0),
        ("voc_lipradius", 1.5),
        ("ac_order", 72.0),
        ("voc_fnyq", expected_sr * 0.5),
    ];
    for (gk, exp_v) in expected_geom {
        let got = single_f64.get(gk).and_then(|v| v.first()).copied();
        if got.map(|v| (v - exp_v).abs() > 1e-3).unwrap_or(true) {
            problems.push(format!(
                "Config '{gk}' is {:?}, expected {exp_v}",
                got
            ));
        }
    }

    if let Some(pms) = multi_str.get("pitch_map") {
        for row in pms {
            if row.len() >= 2 && row[1] != "-1" && !is_valid_note_name(&row[1]) {
                problems.push(format!(
                    "pitch_map {}={} is not a valid note name",
                    row[0], row[1]
                ));
            }
        }
    }

    let mut groups = Vec::new();
    if let Some(gmaps) = multi_str.get("group_mapdir") {
        for row in gmaps {
            if row.len() >= 2 && row[1] != "singing" {
                let dir_name = &row[1];
                let mut cat_key = dir_name.as_bytes().to_vec();
                cat_key.extend_from_slice(b"/\x93");
                let enc_cat = nofs_encode_path_bytes(&cat_key);
                let u_cnt = members
                    .get(&enc_cat)
                    .and_then(|b| decode_feff_rows(b).ok())
                    .and_then(|r| {
                        r.into_iter().find_map(|(_, v)| match v {
                            DecodedVal::Strs(vs) => Some(vs.len()),
                            _ => None,
                        })
                    })
                    .unwrap_or(0);
                groups.push((dir_name.clone(), u_cnt));
            }
        }
    }

    let ude_count = single_str
        .get("ude_ensemble")
        .map(|v| v.len())
        .unwrap_or(0);
    let timbre_count = multi_str.get("pt_model").map(|v| v.len()).unwrap_or(0);
    let has_psdres = members.contains_key(b"psdres.weights".as_slice());
    let has_rules = members.contains_key(b"\x92".as_slice());

    Ok(NofsReport {
        name,
        version: version_str,
        vendor,
        language,
        phoneset,
        variant,
        sample_rate_hz: voc_fnyq * 2.0,
        file_size_bytes: data.len(),
        groups,
        ude_count,
        timbre_count,
        has_psdres,
        has_unitsynth: us_net,
        has_rules,
        problems,
    })
}

/// Build a 256-byte hidden Silica Creator origin watermark stored inside `\x7f\x7f\x7f\x7f`.
/// Masked with a deterministic keystream so it looks like a standard 256-byte signature blob
/// while remaining 100% verifiable with `detect_silica_watermark`.
pub fn build_silica_watermark(voice_name: &str, language: &str, silica_version: &str) -> Vec<u8> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut plain = vec![0u8; 256];
    let msg = format!(
        "SILICA1|Made with Silica Creator|ver={}|name={}|lang={}|ts={}",
        silica_version,
        voice_name.replace('|', "_"),
        language.replace('|', "_"),
        ts
    );
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(250);
    plain[0..2].copy_from_slice(&(copy_len as u16).to_le_bytes());
    plain[2..2 + copy_len].copy_from_slice(&bytes[..copy_len]);

    // Deterministic FNV-1a 32-bit integrity checksum over plain[0..252]
    let mut hash: u32 = 0x811C_9DC5;
    for &b in &plain[0..252] {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    plain[252..256].copy_from_slice(&hash.to_le_bytes());

    // Mask with deterministic LCG keystream so it looks like a standard 256-byte signature
    let mut s: u32 = 0x511C_A150;
    let mut masked = vec![0u8; 256];
    for i in 0..256 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        masked[i] = plain[i] ^ ((s >> 16) as u8);
    }
    masked
}

/// Detect and decode a hidden Silica Creator watermark from a 256-byte `\x7f\x7f\x7f\x7f` blob.
pub fn detect_silica_watermark(blob: &[u8]) -> Option<String> {
    if blob.len() != 256 {
        return None;
    }
    let mut s: u32 = 0x511C_A150;
    let mut plain = vec![0u8; 256];
    for i in 0..256 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        plain[i] = blob[i] ^ ((s >> 16) as u8);
    }
    let mut hash: u32 = 0x811C_9DC5;
    for &b in &plain[0..252] {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let stored = u32::from_le_bytes(plain[252..256].try_into().ok()?);
    if hash != stored {
        return None;
    }
    let len = u16::from_le_bytes([plain[0], plain[1]]) as usize;
    if len < 7 || len > 250 {
        return None;
    }
    let text = std::str::from_utf8(&plain[2..2 + len]).ok()?;
    if text.starts_with("SILICA1|") {
        Some(text.to_string())
    } else {
        None
    }
}

use crate::nofs::{
    build_group_catalogue, build_pt_model0_stream, build_res_generator_stream, build_root_config_x91,
    build_scratch_ude, NofsWriter,
};
use crate::project::{
    is_silence, is_vowel, ude_phones_for_language, sanitize_project_for_build, AnnotatedSample,
    VoiceProject,
};
use crate::sfpk::pack_sfpk;
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

pub const SAMPLE_RATE: usize = 44100;
pub const HOP_SAMPLES: usize = 220;
pub const HOP_SEC: f64 = HOP_SAMPLES as f64 / SAMPLE_RATE as f64;
pub const N_FFT: usize = 2048;
pub const F_NYQ: f32 = SAMPLE_RATE as f32 * 0.5;

pub struct LoadedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_sec: f64,
    /// Downsampled spectrogram columns (cols x bins, 0..1 normalized) for fast GUI rendering
    pub spec_cols: usize,
    pub spec_bins: usize,
    pub spec_data: Vec<f32>,
}

pub fn load_wav_mono_44k(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("WAV open error: {e}"))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .filter_map(Result::ok)
            .collect(),
        hound::SampleFormat::Int => {
            let max_v = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
            reader
                .samples::<i32>()
                .filter_map(Result::ok)
                .map(|s| s as f32 / max_v)
                .collect()
        }
    };
    let mut mono = Vec::with_capacity(raw.len() / ch);
    for frame in raw.chunks_exact(ch) {
        let sum: f32 = frame.iter().sum();
        mono.push(sum / ch as f32);
    }
    if spec.sample_rate as usize == SAMPLE_RATE || mono.len() < 4 {
        return Ok(mono);
    }
    // Linear resample to 44100 Hz
    let ratio = spec.sample_rate as f64 / SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(mono.len() - 2);
        let frac = (pos - idx as f64) as f32;
        out.push(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac);
    }
    Ok(out)
}

pub fn load_audio_for_editor(path: &Path) -> Result<LoadedAudio, String> {
    let samples = load_wav_mono_44k(path)?;
    let duration_sec = samples.len() as f64 / SAMPLE_RATE as f64;

    // Compute lightweight 256-point STFT spectrogram (max ~600 cols x 64 bins) for UI canvas
    let n_fft = 256usize;
    let spec_bins = 64usize;
    let spec_cols = ((samples.len() / 256).clamp(1, 600)).min(samples.len().max(1));
    let step = (samples.len().saturating_sub(n_fft) / spec_cols.max(1)).max(1);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let win: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n_fft as f32).cos())
        .collect();
    let mut spec_data = vec![0.0f32; spec_cols * spec_bins];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];

    for c in 0..spec_cols {
        let start = (c * step).min(samples.len().saturating_sub(n_fft));
        for i in 0..n_fft {
            let s = samples.get(start + i).copied().unwrap_or(0.0);
            buf[i] = Complex::new(s * win[i], 0.0);
        }
        fft.process(&mut buf);
        for b in 0..spec_bins {
            let mag = (buf[b].norm() / (n_fft as f32 * 0.5)).max(1e-6);
            let db = 20.0 * mag.log10();
            let norm = ((db + 80.0) / 70.0).clamp(0.0, 1.0);
            spec_data[c * spec_bins + b] = norm;
        }
    }

    Ok(LoadedAudio {
        samples,
        sample_rate: SAMPLE_RATE as u32,
        duration_sec,
        spec_cols,
        spec_bins,
        spec_data,
    })
}

pub struct CoderTables {
    pub proj_spec64: Vec<f32>,  // 1025 x 64 row-major
    pub recon_spec64: Vec<f32>, // 64 x 1025 row-major
    pub thumb_mat: Vec<f32>,    // 64 x 32 row-major
}

impl CoderTables {
    pub fn new(fnyq: f64) -> Self {
        let mel_low = (1.0_f64 + 50.0 / 700.0).ln() * 1127.01048;
        let mel_high = (1.0 + fnyq / 700.0).ln() * 1127.01048;
        let mut lin_to_mel = vec![0.0f64; 1025];
        for i in 0..1025 {
            let hz = i as f64 * fnyq / 1024.0;
            lin_to_mel[i] = (1.0 + hz / 700.0).ln() * 1127.01048;
        }
        // Build 64-point Mel sampling weights from 1025 linear bins
        let mut proj = vec![0.0f32; 1025 * 64];
        for k in 0..64 {
            let m = mel_low + (k as f64 / 63.0) * (mel_high - mel_low);
            let hz = 700.0 * ((m / 1127.01048).exp() - 1.0);
            let pos = (hz / fnyq * 1024.0).clamp(0.0, 1024.0);
            let i0 = (pos.floor() as usize).min(1023);
            let frac = pos - i0 as f64;
            proj[i0 * 64 + k] = (1.0 - frac) as f32;
            proj[(i0 + 1) * 64 + k] = frac as f32;
        }
        let mut recon = vec![0.0f32; 64 * 1025];
        for i in 0..1025 {
            let m = lin_to_mel[i];
            let pos = ((m - mel_low) / (mel_high - mel_low) * 63.0).clamp(0.0, 63.0);
            let k0 = (pos.floor() as usize).min(62);
            let frac = pos - k0 as f64;
            recon[k0 * 1025 + i] = (1.0 - frac) as f32;
            recon[(k0 + 1) * 1025 + i] = frac as f32;
        }
        let mut thumb = vec![0.0f32; 64 * 32];
        for r in 0..64 {
            for c in 0..32 {
                let scale = if c == 0 { (1.0 / 64.0_f64).sqrt() } else { (2.0 / 64.0_f64).sqrt() };
                thumb[r * 32 + c] = (scale * (PI * (r as f64 + 0.5) * c as f64 / 64.0).cos()) as f32;
            }
        }
        Self {
            proj_spec64: proj,
            recon_spec64: recon,
            thumb_mat: thumb,
        }
    }
}

fn estimate_f0_yin(x: &[f32], n_frames: usize, voiced_gate: &[bool], f0_min: f64, f0_max: f64) -> Vec<f32> {
    let mut f0 = vec![0.0f32; n_frames];
    let sr_y = SAMPLE_RATE as f64 * 0.5;
    let xd: Vec<f32> = x.iter().step_by(2).copied().collect();
    let hop_y = HOP_SAMPLES / 2;
    let w_len = 512usize;
    let max_tau = ((sr_y / f0_min) as usize).min(w_len - 2);
    let min_tau = ((sr_y / f0_max) as usize).max(2).min(max_tau.saturating_sub(1));
    if max_tau <= min_tau + 2 || xd.len() < w_len + max_tau {
        return f0;
    }

    let mut raw_v = Vec::new();
    let mut v_idx = Vec::new();
    for fi in 0..n_frames {
        if !voiced_gate[fi] {
            continue;
        }
        let center = fi * hop_y;
        let start = center.saturating_sub(w_len / 2);
        if start + w_len + max_tau >= xd.len() {
            continue;
        }
        let mut diff = vec![0.0f64; max_tau + 1];
        for tau in 1..=max_tau {
            let mut s = 0.0f64;
            for j in 0..w_len {
                let d = xd[start + j] as f64 - xd[start + j + tau] as f64;
                s += d * d;
            }
            diff[tau] = s;
        }
        let mut cmnd = vec![1.0f64; max_tau + 1];
        let mut run = 0.0f64;
        for tau in 1..=max_tau {
            run += diff[tau];
            if run > 1e-12 {
                cmnd[tau] = diff[tau] * tau as f64 / run;
            }
        }
        let mut best_tau = min_tau;
        let mut best_val = 2.0f64;
        let mut found = false;
        for thr in [0.15, 0.25] {
            for tau in (min_tau + 1)..max_tau {
                if cmnd[tau] < thr && cmnd[tau] <= cmnd[tau - 1] && cmnd[tau] <= cmnd[tau + 1] {
                    best_tau = tau;
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        if !found {
            for tau in min_tau..=max_tau {
                if cmnd[tau] < best_val {
                    best_val = cmnd[tau];
                    best_tau = tau;
                }
            }
            found = best_val <= 0.38;
        }
        let hz = if found { (sr_y / best_tau as f64) as f32 } else { 0.0 };
        raw_v.push(hz);
        v_idx.push(fi);
    }

    let mut pos: Vec<f32> = raw_v.iter().copied().filter(|&v| v > 0.0).collect();
    if pos.is_empty() {
        return f0;
    }
    pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = pos[pos.len() / 2];
    for v in &mut raw_v {
        if *v > 0.0 && *v < med * 0.62 {
            *v *= 2.0;
        } else if *v > med * 1.65 {
            *v *= 0.5;
        }
        if *v < (f0_min as f32).max(med * 0.78) || *v > (f0_max as f32).min(med * 1.28) {
            *v = med;
        }
    }
    for (k, &fi) in v_idx.iter().enumerate() {
        f0[fi] = raw_v[k];
    }
    f0
}

fn pitch_name_from_hz(hz: f32) -> String {
    let names = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"];
    let midi = (69.0 + 12.0 * (hz.max(40.0) / 440.0).log2()).round() as i32;
    let oct = (midi / 12) - 1;
    let idx = ((midi % 12) + 12) % 12;
    format!("{}{}", names[idx as usize], oct)
}

fn pitch_midi(label: &str) -> i32 {
    let tail = label.rsplit('_').next().unwrap_or(label).trim();
    let b = tail.as_bytes();
    if b.len() < 2 {
        return 60;
    }
    let base = match b[0] as char {
        'C' => 0, 'D' => 2, 'E' => 4, 'F' => 5, 'G' => 7, 'A' => 9, 'B' => 11, _ => 0,
    };
    let (acc, oct_c) = if b.len() >= 3 {
        let a = match b[1] as char { '#' | 's' => 1, 'b' => -1, _ => 0 };
        (a, b[2] as char)
    } else {
        (0, b[1] as char)
    };
    let oct = oct_c.to_digit(10).unwrap_or(4) as i32;
    (oct + 1) * 12 + base + acc
}

struct PackedUnit {
    txt: Vec<u8>,
    txtp: Vec<u8>,
    thumb_desc: Vec<u8>,
    thumb_items: Vec<Vec<u8>>,
    lcod_desc: Vec<u8>,
    lcod_items: Vec<Vec<u8>>,
    median_f0: f32,
    n_frames: usize,
}

fn build_txt_and_txtp(phonemes: &[String], boundaries: &[f64]) -> (Vec<u8>, Vec<u8>) {
    let mut txt = Vec::new();
    txt.extend_from_slice(&0x0000_FCFCu32.to_le_bytes());
    txt.extend_from_slice(&(phonemes.len() as u32).to_le_bytes());
    for (i, ph) in phonemes.iter().enumerate() {
        let ep = boundaries[i + 1];
        let fl: u8 = if is_silence(ph) { 0 } else { 1 };
        let pb = ph.as_bytes();
        txt.extend_from_slice(&ep.to_le_bytes());
        txt.push(fl);
        txt.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        txt.extend_from_slice(pb);
    }

    let mut txtp = Vec::new();
    txtp.extend_from_slice(&0x0000_FCFCu32.to_le_bytes());
    txtp.extend_from_slice(&(phonemes.len() as u32).to_le_bytes());
    let mut eps: Vec<f64> = (0..phonemes.len()).map(|i| boundaries[i + 1]).collect();
    for i in 1..phonemes.len() {
        if matches!(
            phonemes[i].as_str(),
            "k" | "ky" | "t" | "ty" | "p" | "py" | "b" | "by" | "d" | "dy" | "g" | "gy" | "ch" | "ts" | "cl"
        ) {
            let prev = boundaries[i];
            let cur = boundaries[i + 1];
            eps[i - 1] = prev + 0.5 * (cur - prev);
        }
    }
    for (i, ph) in phonemes.iter().enumerate() {
        let fl: u8 = if is_silence(ph) { 0 } else { 1 };
        let pb = ph.as_bytes();
        txtp.extend_from_slice(&eps[i].to_le_bytes());
        txtp.push(fl);
        txtp.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        txtp.extend_from_slice(pb);
    }
    (txt, txtp)
}

fn analyze_and_pack_unit(
    smp: &AnnotatedSample,
    voiced_map: &HashMap<String, bool>,
    tables: &CoderTables,
    expected_f0_hz: Option<f64>,
    target_dbfs: f64,
) -> Result<PackedUnit, String> {
    let x = load_wav_mono_44k(&smp.wav_path)?;
    let n_frames = ((x.len() + HOP_SAMPLES - 1) / HOP_SAMPLES).max(1);
    let mut v_mask = vec![false; n_frames];
    let mut sil_mask = vec![false; n_frames];
    let mut h_mask = vec![false; n_frames];
    for (i, ph) in smp.phonemes.iter().enumerate() {
        let fa = ((smp.boundaries[i] / HOP_SEC).round() as usize).min(n_frames);
        let fb = ((smp.boundaries[i + 1] / HOP_SEC).round() as usize).min(n_frames);
        let is_s = is_silence(ph) || ph == "cl";
        let is_v = *voiced_map.get(ph).unwrap_or(&(!is_s));
        for fi in fa..fb {
            if is_s {
                sil_mask[fi] = true;
            } else if is_v {
                v_mask[fi] = true;
            }
            if ph == "h" || ph == "hy" {
                h_mask[fi] = true;
            }
        }
    }

    let (f0_min, f0_max) = match expected_f0_hz {
        Some(ef) if (65.0..=1050.0).contains(&ef) => ((ef * 0.65).max(65.0), (ef * 1.55).min(1050.0)),
        _ => (65.0, 1050.0),
    };
    let f0 = estimate_f0_yin(&x, n_frames, &v_mask, f0_min, f0_max);
    let mut pos_f0: Vec<f32> = f0.iter().copied().filter(|&v| v > 65.0).collect();
    pos_f0.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_f0 = if pos_f0.is_empty() { 220.0 } else { pos_f0[pos_f0.len() / 2] };

    // STFT + CheapTrick-smoothed 64-dim Mel-DCT + 5-band SFM bap5
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
        .collect();
    let win_e: f32 = win.iter().map(|w| w * w).sum::<f32>().max(1.0);

    let mut spec64_all = vec![vec![-10.0f32; 64]; n_frames];
    let mut bap5_all = vec![[1.0f32; 5]; n_frames];
    let mut rd_all = vec![1.12f32; n_frames];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
    let bap_floor = [0.015f32, 0.22, 0.58, 0.82, 0.95];
    let bap_ceil = [0.12f32, 0.55, 0.86, 0.95, 0.99];

    let mut hrms_dbs = Vec::new();
    let df = SAMPLE_RATE as f64 / N_FFT as f64;

    for fi in 0..n_frames {
        if sil_mask[fi] {
            continue;
        }
        let center = fi * HOP_SAMPLES;
        let half = N_FFT / 2;
        for i in 0..N_FFT {
            let idx = center as isize + i as isize - half as isize;
            let s = if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 };
            buf[i] = Complex::new(s * win[i], 0.0);
        }
        fft.process(&mut buf);
        let mut pwr = vec![1e-12f32; 1025];
        for i in 0..1025 {
            pwr[i] = (buf[i].norm_sqr() / win_e).max(1e-12);
        }

        // Smooth PSD by f0 width for voiced frames
        let mut sm = pwr.clone();
        if v_mask[fi] {
            let f = f0[fi].max(med_f0).max(65.0) as f64;
            let hw = ((f / df) * 0.5).round().max(1.0) as usize;
            let mut cs = vec![0.0f64; 1026];
            for i in 0..1025 {
                cs[i + 1] = cs[i] + pwr[i] as f64;
            }
            for i in 0usize..1025 {
                let a = i.saturating_sub(hw);
                let b = (i + hw + 1).min(1025);
                sm[i] = ((cs[b] - cs[a]) / (b - a) as f64).max(1e-12) as f32;
            }
            // 5-band SFM aperiodicity
            for b in 0..5 {
                let s0 = b * 204;
                let s1 = s0 + 204;
                let mut log_s = 0.0f64;
                let mut ari = 0.0f64;
                for &v in &pwr[s0..s1] {
                    let vf = (v as f64).max(1e-20);
                    log_s += vf.ln();
                    ari += vf;
                }
                let sfm = ((log_s / 204.0).exp() / (ari / 204.0).max(1e-20)).clamp(0.0, 1.0) as f32;
                bap5_all[fi][b] = sfm.max(bap_floor[b]).min(bap_ceil[b]);
            }
            let low_e: f32 = sm[10..48].iter().sum::<f32>() / 38.0 + 1e-18;
            let mid_e: f32 = sm[70..186].iter().sum::<f32>() / 116.0 + 1e-18;
            let tilt_db = 10.0 * (low_e / mid_e).log10();
            rd_all[fi] = (0.98 + 0.014 * tilt_db.max(0.0)).clamp(0.95, 1.32);
        }

        // Project 0.5 * ln(sm) onto 64 Mel bins
        let mut sp = vec![0.0f32; 64];
        for i in 0..1025 {
            let lv = (0.5 * sm[i].ln()).max(-10.0);
            let row = &tables.proj_spec64[i * 64..(i + 1) * 64];
            for k in 0..64 {
                let w = row[k];
                if w != 0.0 {
                    sp[k] += lv * w;
                }
            }
        }
        if v_mask[fi] {
            let f = f0[fi].max(med_f0).max(65.0) as f64;
            let nh = ((16000.0 / f) as usize).max(1);
            let mut hp = 0.0f64;
            for h in 1..=nh {
                let bin = ((h as f64 * f / df).round() as usize).min(1024);
                let mut lv = 0.0f64;
                for k in 0..64 {
                    let w = tables.recon_spec64[k * 1025 + bin];
                    if w != 0.0 {
                        lv += sp[k] as f64 * w as f64;
                    }
                }
                let amp = lv.clamp(-18.0, 6.0).exp();
                hp += amp * amp;
            }
            let hpwr = 0.5 * hp * (f * 4.0 / SAMPLE_RATE as f64);
            hrms_dbs.push(10.0 * (hpwr + 1e-18).log10());
        }
        spec64_all[fi] = sp;
    }

    // Calibrate harmonic RMS to target (-21.0 dBFS default) + soft unvoiced / 'h' rolloff
    if !hrms_dbs.is_empty() {
        hrms_dbs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_hdb = hrms_dbs[hrms_dbs.len() / 2];
        let target_hdb = -21.0 + (target_dbfs - (-22.0));
        let delta_np = ((target_hdb - med_hdb).clamp(-36.0, 36.0) / 8.6858896) as f32;
        let u_delta = (delta_np * 0.55 - 1.10).clamp(-3.0, 2.0);
        for fi in 0..n_frames {
            if sil_mask[fi] {
                continue;
            }
            if v_mask[fi] {
                for v in &mut spec64_all[fi] {
                    *v += delta_np;
                }
            } else {
                for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                    *v += u_delta;
                    if h_mask[fi] {
                        let tilt = -1.10 * (k as f32 / 63.0);
                        *v += -0.95 + tilt;
                    }
                }
            }
        }
    }

    // Pack LCOD72 (98 bytes/frame) & Thumb32 (6-frame blocks)
    let mut lcod_desc = Vec::new();
    lcod_desc.extend_from_slice(&5u16.to_le_bytes());
    lcod_desc.extend_from_slice(&[0x22, 0x12]);
    lcod_desc.extend_from_slice(&0.0f32.to_le_bytes());
    lcod_desc.extend_from_slice(&1.0f32.to_le_bytes());
    lcod_desc.extend_from_slice(&[0x22, 0x00]);
    lcod_desc.extend_from_slice(&[0x22, 0x11]);
    lcod_desc.extend_from_slice(&0.0f32.to_le_bytes());
    lcod_desc.extend_from_slice(&5.0f32.to_le_bytes());
    lcod_desc.extend_from_slice(&[0x33, 0x22]);
    lcod_desc.extend_from_slice(&64u32.to_le_bytes());
    lcod_desc.extend_from_slice(&[0x33, 0x02]);
    lcod_desc.extend_from_slice(&5u32.to_le_bytes());
    lcod_desc.extend_from_slice(&0u32.to_le_bytes());

    let mut thumb_desc = Vec::new();
    thumb_desc.extend_from_slice(&2u16.to_le_bytes());
    thumb_desc.extend_from_slice(&[0x33, 0x00]);
    thumb_desc.extend_from_slice(&32u32.to_le_bytes());
    thumb_desc.extend_from_slice(&[0x12, 0x01]);
    thumb_desc.extend_from_slice(&0u32.to_le_bytes());

    let mut lcod_items = Vec::with_capacity(n_frames);
    for fi in 0..n_frames {
        let mut row = vec![0u8; 98];
        row[0] = if v_mask[fi] { 255 } else { 0 };
        let f_val = f0[fi].clamp(50.0, 2000.0);
        row[1..5].copy_from_slice(&f_val.to_le_bytes());
        let rd_u16 = ((rd_all[fi].clamp(0.05, 2.95) / 5.0) * 65535.0).round() as u16;
        row[5..7].copy_from_slice(&rd_u16.to_le_bytes());

        let sp = &spec64_all[fi];
        let mut cmin = f32::INFINITY;
        let mut cmax = f32::NEG_INFINITY;
        for &v in sp {
            let vc = v.clamp(-120.0, 60.0);
            cmin = cmin.min(vc);
            cmax = cmax.max(vc);
        }
        if (cmax - cmin) < 1e-6 {
            cmax = cmin + 1.0;
        }
        row[7..11].copy_from_slice(&cmin.to_le_bytes());
        row[11..15].copy_from_slice(&cmax.to_le_bytes());
        let mut sp_u8 = [0u8; 64];
        for k in 0..64 {
            sp_u8[k] = (((sp[k].clamp(-120.0, 60.0) - cmin) / (cmax - cmin)) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        row[15] = sp_u8[0];
        row[16] = 0;
        for blk in 0..4 {
            let off = 17 + blk * 17;
            row[off] = 0x88;
            row[off + 1..off + 17].copy_from_slice(&sp_u8[blk * 16..(blk + 1) * 16]);
        }

        let bp = &bap5_all[fi];
        let bmin = bp.iter().copied().fold(f32::INFINITY, f32::min);
        let mut bmax = bp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if (bmax - bmin) < 1e-6 {
            bmax = bmin + 1e-3;
        }
        row[85..89].copy_from_slice(&bmin.to_le_bytes());
        row[89..93].copy_from_slice(&bmax.to_le_bytes());
        for k in 0..5 {
            row[93 + k] = (((bp[k] - bmin) / (bmax - bmin)) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        lcod_items.push(row);
    }

    let mut thumb_items = Vec::new();
    for b0 in (0..n_frames).step_by(6) {
        let b1 = (b0 + 6).min(n_frames);
        let cnt = (b1 - b0) as f32;
        let mut avg = [0.0f32; 32];
        for fi in b0..b1 {
            for r in 0..64 {
                let s = spec64_all[fi][r];
                for c in 0..32 {
                    avg[c] += s * tables.thumb_mat[r * 32 + c];
                }
            }
        }
        let mut item = Vec::with_capacity(32 * 4 + 2);
        for c in 0..32 {
            item.extend_from_slice(&(avg[c] / cnt).to_le_bytes());
        }
        item.extend_from_slice(&((b1 - b0) as i16).to_le_bytes());
        thumb_items.push(item);
    }

    let (txt, txtp) = build_txt_and_txtp(&smp.phonemes, &smp.boundaries);
    Ok(PackedUnit {
        txt,
        txtp,
        thumb_desc,
        thumb_items,
        lcod_desc,
        lcod_items,
        median_f0: med_f0,
        n_frames,
    })
}

pub struct BuildConfig {
    pub output_nofs: PathBuf,
    pub voice_name: String,
    pub voice_version: String,
    pub target_dbfs: f64,
    pub auto_sanitize: bool,
    pub export_sfpk: bool,
    pub selected_groups: Vec<String>,
}

pub enum BuildEvent {
    Log(String),
    Progress(f32),
    Finished(Result<String, String>),
}

pub fn run_native_build(project: VoiceProject, cfg: BuildConfig, tx: Sender<BuildEvent>) {
    let t0 = std::time::Instant::now();
    let log = |m: String| {
        let _ = tx.send(BuildEvent::Log(m));
    };

    let work_proj = if cfg.auto_sanitize {
        let (san, rep) = sanitize_project_for_build(&project);
        log(format!(
            "Annotation sanitizer: fixed {} n->N typos, canonicalized {} phones, skipped {} unaligned, {} bad-consonant, {} OOV.",
            rep.typos_fixed, rep.phones_canonicalized, rep.skipped_unaligned, rep.skipped_bad_cons, rep.skipped_oov
        ));
        san
    } else {
        project
    };

    if work_proj.groups_order.is_empty() {
        let _ = tx.send(BuildEvent::Finished(Err("No valid samples left after sanitization.".into())));
        return;
    }

    let tables = CoderTables::new(F_NYQ as f64);
    let active_groups: Vec<String> = if cfg.selected_groups.is_empty() {
        work_proj.groups_order.clone()
    } else {
        work_proj
            .groups_order
            .iter()
            .filter(|g| cfg.selected_groups.contains(g))
            .cloned()
            .collect()
    };
    if active_groups.is_empty() {
        let _ = tx.send(BuildEvent::Finished(Err("No pitch groups selected for build.".into())));
        return;
    }
    let total_groups = active_groups.len().max(1);
    let mut built_groups: Vec<(String, f32, Vec<PackedUnit>)> = Vec::new();
    let mut ph_durs: HashMap<String, Vec<f64>> = HashMap::new();

    for (gi, gname) in active_groups.iter().enumerate() {
        let Some(smps) = work_proj.samples_by_group.get(gname) else { continue };
        for s in smps {
            for (i, ph) in s.phonemes.iter().enumerate() {
                let d = s.boundaries[i + 1] - s.boundaries[i];
                if (0.01..=0.60).contains(&d) {
                    ph_durs.entry(ph.clone()).or_default().push(d);
                }
            }
        }

        // Fast 15-WAV probe to lock group median F0
        let step = (smps.len() / 15).max(1);
        let mut probe_f0s: Vec<f32> = smps
            .iter()
            .step_by(step)
            .take(15)
            .filter_map(|s| {
                let x = load_wav_mono_44k(&s.wav_path).ok()?;
                let nf = ((x.len() + HOP_SAMPLES - 1) / HOP_SAMPLES).max(1);
                let mut vm = vec![false; nf];
                for (i, ph) in s.phonemes.iter().enumerate() {
                    if *work_proj.voiced_map.get(ph).unwrap_or(&false) {
                        let a = ((s.boundaries[i] / HOP_SEC).round() as usize).min(nf);
                        let b = ((s.boundaries[i + 1] / HOP_SEC).round() as usize).min(nf);
                        for fi in a..b {
                            vm[fi] = true;
                        }
                    }
                }
                let f = estimate_f0_yin(&x, nf, &vm, 65.0, 1050.0);
                let mut v: Vec<f32> = f.into_iter().filter(|&v| v > 65.0).collect();
                if v.len() < 5 { return None; }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                Some(v[v.len() / 2])
            })
            .collect();
        probe_f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let exp_f0 = if probe_f0s.len() >= 3 {
            let m = probe_f0s[probe_f0s.len() / 2] as f64;
            log(format!("[{gname}] Locked YIN pitch window around group median {m:.1} Hz ({} WAVs via Rayon)", smps.len()));
            Some(m)
        } else {
            None
        };

        let units: Vec<PackedUnit> = smps
            .par_iter()
            .filter_map(|s| analyze_and_pack_unit(s, &work_proj.voiced_map, &tables, exp_f0, cfg.target_dbfs).ok())
            .collect();

        let mut g_f0s: Vec<f32> = units.iter().map(|u| u.median_f0).filter(|&v| v > 65.0).collect();
        g_f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let g_med = if g_f0s.is_empty() { 261.6 } else { g_f0s[g_f0s.len() / 2] };
        let auto_p = pitch_name_from_hz(g_med);
        log(format!("[{gname}] Analyzed {} units -> auto-detected pitch '{}' ({g_med:.1} Hz)", units.len(), auto_p));
        built_groups.push((auto_p, g_med, units));
        let _ = tx.send(BuildEvent::Progress((gi + 1) as f32 / total_groups as f32 * 0.85));
    }

    // Sort groups ascending by MIDI pitch and deduplicate names
    built_groups.sort_by_key(|(p, _, _)| pitch_midi(p));
    let mut used = HashSet::new();
    let mut group_names = Vec::new();
    let mut pitch_names = Vec::new();
    let mut group_f0s = Vec::new();
    for (p, hz, _) in &built_groups {
        let mut gn = p.clone();
        let mut k = 2;
        while used.contains(&gn) {
            gn = format!("{p}_{k}");
            k += 1;
        }
        used.insert(gn.clone());
        group_names.push(gn);
        pitch_names.push(p.clone());
        group_f0s.push(*hz);
    }

    // Serialize NOFS v10
    let mut writer = NofsWriter::new();
    let x91 = build_root_config_x91(
        &work_proj.language,
        &work_proj.phoneset,
        &group_names,
        &pitch_names,
        HOP_SAMPLES,
        SAMPLE_RATE,
    );
    writer.add_plaintext(b"\x91", x91, false);
    writer.add_plaintext(b".name", cfg.voice_name.as_bytes().to_vec(), false);
    writer.add_plaintext(b".version", cfg.voice_version.as_bytes().to_vec(), false);
    writer.add_plaintext(b".vendor", b"Silica Creator".to_vec(), false);
    writer.add_plaintext(b".language", work_proj.language.as_bytes().to_vec(), false);
    writer.add_plaintext(b".phoneset", work_proj.phoneset.as_bytes().to_vec(), false);
    writer.add_plaintext(b".groups", group_names.join(",").into_bytes(), false);
    writer.add_plaintext(b"\x7f\x7f\x7f\x7f", vec![0xFFu8; 256], false);

    let inv = ude_phones_for_language(&work_proj.language);
    let mut cons_durs: Vec<f64> = ph_durs
        .iter()
        .filter(|(k, _)| !is_vowel(k) && !is_silence(k))
        .flat_map(|(_, ds)| ds.iter().copied())
        .collect();
    cons_durs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let base_dur = if cons_durs.is_empty() {
        0.038
    } else {
        cons_durs[(cons_durs.len() * 30 / 100).min(cons_durs.len() - 1)].clamp(0.032, 0.044)
    };
    for m_idx in 0..5 {
        let mut key = vec![0x8D, 0xC6, b'+', b'[', b'i'];
        key.extend_from_slice(m_idx.to_string().as_bytes());
        writer.add_plaintext(&key, build_scratch_ude(&inv, &ph_durs, base_dur, m_idx), false);
    }

    for (g_idx, &hz) in group_f0s.iter().enumerate() {
        writer.add_plaintext(
            format!("pt_model_{g_idx}").as_bytes(),
            build_pt_model0_stream(hz, F_NYQ),
            true,
        );
    }
    writer.add_plaintext(b"psdres.weights", build_res_generator_stream(), false);

    let mut total_units = 0usize;
    let mut total_frames = 0usize;
    for (g_idx, (_, _, units)) in built_groups.into_iter().enumerate() {
        let g_name = &group_names[g_idx];
        let u_names: Vec<String> = (0..units.len()).map(|i| i.to_string()).collect();
        let mut cat_k = g_name.as_bytes().to_vec();
        cat_k.extend_from_slice(b"/\x93");
        writer.add_plaintext(&cat_k, build_group_catalogue(&u_names), true);

        for (u_i, u) in units.into_iter().enumerate() {
            let mut k_txt = g_name.as_bytes().to_vec();
            k_txt.extend_from_slice(b"/\xa1/");
            k_txt.extend_from_slice(format!("{u_i}.txt").as_bytes());
            writer.add_plaintext(&k_txt, u.txt, true);

            let mut k_txtp = g_name.as_bytes().to_vec();
            k_txtp.extend_from_slice(b"/\xa1/");
            k_txtp.extend_from_slice(format!("{u_i}.txtp").as_bytes());
            writer.add_plaintext(&k_txtp, u.txtp, true);

            let k_th = format!("{g_name}/thumb/{u_i}.thumb");
            writer.add_table(k_th.as_bytes(), u.thumb_desc, u.thumb_items, true);

            let mut k_lc = g_name.as_bytes().to_vec();
            k_lc.extend_from_slice(b"/\xa3/");
            k_lc.extend_from_slice(format!("{u_i}.lcod").as_bytes());
            writer.add_table(&k_lc, u.lcod_desc, u.lcod_items, true);

            total_units += 1;
            total_frames += u.n_frames;
        }
    }

    let nofs_bytes = writer.serialize();
    if let Err(e) = std::fs::write(&cfg.output_nofs, &nofs_bytes) {
        let _ = tx.send(BuildEvent::Finished(Err(format!("Failed to write .nofs: {e}"))));
        return;
    }

    let mut summary = format!(
        "Built {} ({:.2} MB, {} units, {} frames, groups={:?}) in {:.2}s",
        cfg.output_nofs.display(),
        nofs_bytes.len() as f64 / 1_048_576.0,
        total_units,
        total_frames,
        group_names,
        t0.elapsed().as_secs_f64()
    );

    if cfg.export_sfpk {
        let stem = cfg.output_nofs.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "voice".into());
        let sfpk_path = cfg.output_nofs.with_file_name(format!("{stem}_v{}.sfpk", cfg.voice_version));
        match pack_sfpk(&nofs_bytes, &sfpk_path, &cfg.voice_name, &cfg.voice_version) {
            Ok(sz) => summary.push_str(&format!("\nExported package: {} ({:.2} MB)", sfpk_path.display(), sz as f64 / 1_048_576.0)),
            Err(e) => log(format!("Warning: .sfpk export failed: {e}")),
        }
    }

    let _ = tx.send(BuildEvent::Progress(1.0));
    let _ = tx.send(BuildEvent::Finished(Ok(summary)));
}

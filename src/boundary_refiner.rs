//! Pure-Rust v2 1D-CNN Neural Boundary Refiner (`models/boundary_refiner.bin`).
//!
//! Bit-identical port of `boundary_refiner.py` (val_MAE = 5.02 ms across 11 R2 STD banks),
//! embedded directly into the binary with zero external dependencies beyond `rustfft`.
//! Used in two places:
//!   1. Native Rust voicebank builds (`src/dsp.rs`, toggleable via `BuildConfig.neural_align`).
//!   2. Fused Auto-Draft Boundary Alignment (`src/project.rs`) when loading unlabelled `.wav`
//!      folders or running "Draft Labels from Filenames".

use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;
use std::path::Path;
use std::sync::OnceLock;

const WINDOW_RADIUS: usize = 10;
const WINDOW_LEN: usize = 21;
const NUM_PHONE_CLASSES: usize = 8;
const FRAME_FEAT_DIM: usize = 21;
const IN_CH: usize = FRAME_FEAT_DIM + 2 * NUM_PHONE_CLASSES; // 37
const MAX_SHIFT_FRAMES: f32 = 8.0;

static RAW_WEIGHTS: &[u8] = include_bytes!("../models/boundary_refiner.bin");
static MODEL: OnceLock<Option<RefinerModel>> = OnceLock::new();

struct RefinerModel {
    c1_w: Vec<f32>,    // (48, 37, 5)
    c1_b: Vec<f32>,    // (48,)
    c2_w: Vec<f32>,    // (48, 48, 5)
    c2_b: Vec<f32>,    // (48,)
    c3_w: Vec<f32>,    // (32, 48, 3)
    c3_b: Vec<f32>,    // (32,)
    fc1_w: Vec<f32>,   // (208, 64)
    fc1_b: Vec<f32>,   // (64,)
    fc2_w: Vec<f32>,   // (64, 1)
    fc2_b: f32,
    ch_mean: [f32; FRAME_FEAT_DIM],
    ch_std: [f32; FRAME_FEAT_DIM],
}

fn read_f32_vec(bytes: &[u8], off: &mut usize, count: usize) -> Option<Vec<f32>> {
    let need = count * 4;
    if *off + need > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = *off + i * 4;
        out.push(f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]));
    }
    *off += need;
    Some(out)
}

fn load_model() -> Option<&'static RefinerModel> {
    MODEL
        .get_or_init(|| {
            if RAW_WEIGHTS.len() < 4 || &RAW_WEIGHTS[0..4] != b"SBR2" {
                return None;
            }
            let mut off = 4usize;
            let c1_w = read_f32_vec(RAW_WEIGHTS, &mut off, 48 * 37 * 5)?;
            let c1_b = read_f32_vec(RAW_WEIGHTS, &mut off, 48)?;
            let c2_w = read_f32_vec(RAW_WEIGHTS, &mut off, 48 * 48 * 5)?;
            let c2_b = read_f32_vec(RAW_WEIGHTS, &mut off, 48)?;
            let c3_w = read_f32_vec(RAW_WEIGHTS, &mut off, 32 * 48 * 3)?;
            let c3_b = read_f32_vec(RAW_WEIGHTS, &mut off, 32)?;
            let fc1_w = read_f32_vec(RAW_WEIGHTS, &mut off, 208 * 64)?;
            let fc1_b = read_f32_vec(RAW_WEIGHTS, &mut off, 64)?;
            let fc2_w = read_f32_vec(RAW_WEIGHTS, &mut off, 64)?;
            let fc2_b_v = read_f32_vec(RAW_WEIGHTS, &mut off, 1)?;
            let ch_mean_v = read_f32_vec(RAW_WEIGHTS, &mut off, FRAME_FEAT_DIM)?;
            let ch_std_v = read_f32_vec(RAW_WEIGHTS, &mut off, FRAME_FEAT_DIM)?;
            let mut ch_mean = [0.0f32; FRAME_FEAT_DIM];
            let mut ch_std = [1.0f32; FRAME_FEAT_DIM];
            for i in 0..FRAME_FEAT_DIM {
                ch_mean[i] = ch_mean_v[i];
                ch_std[i] = ch_std_v[i].max(1e-4);
            }
            Some(RefinerModel {
                c1_w,
                c1_b,
                c2_w,
                c2_b,
                c3_w,
                c3_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b: fc2_b_v[0],
                ch_mean,
                ch_std,
            })
        })
        .as_ref()
}

pub fn phone_to_universal_class(ph: &str) -> usize {
    match ph.trim() {
        "" | "sil" | "pau" | "sp" | "br" | "cl" | "Sil" | "R" | "-" => 0,
        "p" | "t" | "k" | "ch" | "ts" | "tr" | "py" | "ty" | "ky" | "kw" | "q"
        | "ph" | "th" | "kh" | "tsh" | "ts\\" | "ts\\h" | "ts`" | "ts`h" => 2,
        "b" | "d" | "g" | "jh" | "dr" | "dx" | "by" | "dy" | "gy" | "gw" | "dz" | "j" => 3,
        "s" | "sh" | "f" | "h" | "hh" | "hy" | "x" | "s\\" | "s`" | "C" => 4,
        "z" | "zh" | "v" | "dh" | "vy" | "z`" | "B" | "D" => 5,
        "m" | "n" | "ng" | "N" | "my" | "ny" | ":n" | "J" => 6,
        "l" | "r" | "rr" | "ll" | "w" | "y" | "ry" | "r\\`" | "I" | "U" => 7,
        _ => 1,
    }
}

fn build_frame_features(
    voiced: &[f32],
    spec64: &[Vec<f32>],
    bap5: &[[f32; 5]],
) -> Vec<[f32; FRAME_FEAT_DIM]> {
    let n = voiced.len().min(spec64.len()).min(bap5.len());
    let mut out = vec![[0.0f32; FRAME_FEAT_DIM]; n];
    for i in 0..n {
        out[i][0] = if voiced[i] > 0.5 { 1.0 } else { 0.0 };
        let sp = &spec64[i];
        let mut sum_all = 0.0f32;
        for m in 0..16 {
            let mut ms = 0.0f32;
            for k in 0..4 {
                let v = sp.get(m * 4 + k).copied().unwrap_or(-10.0);
                ms += v;
                sum_all += v;
            }
            out[i][1 + m] = ms * 0.25;
        }
        let mean_e = sum_all / 64.0;
        out[i][17] = mean_e;
        if i > 0 {
            out[i][18] = mean_e - out[i - 1][17];
            let prev = &spec64[i - 1];
            let mut sq = 0.0f32;
            for k in 0..64 {
                let d = sp.get(k).copied().unwrap_or(-10.0) - prev.get(k).copied().unwrap_or(-10.0);
                sq += d * d;
            }
            out[i][19] = (sq / 64.0 + 1e-8).sqrt();
        }
        let bp = &bap5[i];
        out[i][20] = (bp[0] + bp[1] + bp[2]) / 3.0;
    }
    out
}

fn conv1d_same_relu(
    x: &[f32],
    t_len: usize,
    c_in: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    k_size: usize,
) -> Vec<f32> {
    let pad = k_size / 2;
    let mut out = vec![0.0f32; t_len * c_out];
    for t in 0..t_len {
        for oc in 0..c_out {
            let mut acc = b[oc];
            let w_oc_base = oc * c_in * k_size;
            for k in 0..k_size {
                let ti = t as isize + k as isize - pad as isize;
                if ti >= 0 && (ti as usize) < t_len {
                    let x_base = (ti as usize) * c_in;
                    for ic in 0..c_in {
                        acc += x[x_base + ic] * w[w_oc_base + ic * k_size + k];
                    }
                }
            }
            out[t * c_out + oc] = acc.max(0.0);
        }
    }
    out
}

fn predict_single_shift(
    model: &RefinerModel,
    ff: &[[f32; FRAME_FEAT_DIM]],
    center_idx: usize,
    left_cls: usize,
    right_cls: usize,
) -> f32 {
    let n = ff.len();
    let mut win = [[0.0f32; FRAME_FEAT_DIM]; WINDOW_LEN];
    for wi in 0..WINDOW_LEN {
        let raw_i = center_idx as isize + wi as isize - WINDOW_RADIUS as isize;
        let ci = raw_i.clamp(0, (n.saturating_sub(1)) as isize) as usize;
        win[wi] = ff[ci];
    }
    // Mean-subtract Mel16 (cols 1..17) and mean_e (col 17) across window
    for c in 1..18 {
        let mut s = 0.0f32;
        for wi in 0..WINDOW_LEN {
            s += win[wi][c];
        }
        let mu = s / WINDOW_LEN as f32;
        for wi in 0..WINDOW_LEN {
            win[wi][c] -= mu;
        }
    }
    // Normalize flux (col 19)
    let mut f_sum = 0.0f32;
    for wi in 0..WINDOW_LEN {
        f_sum += win[wi][19];
    }
    let f_mu = f_sum / WINDOW_LEN as f32;
    let mut f_var = 0.0f32;
    for wi in 0..WINDOW_LEN {
        let d = win[wi][19] - f_mu;
        f_var += d * d;
    }
    let f_std = (f_var / WINDOW_LEN as f32).sqrt() + 0.25;
    for wi in 0..WINDOW_LEN {
        win[wi][19] = (win[wi][19] - f_mu) / f_std;
    }

    let mut ph_oh = [0.0f32; 2 * NUM_PHONE_CLASSES];
    ph_oh[left_cls.min(NUM_PHONE_CLASSES - 1)] = 1.0;
    ph_oh[NUM_PHONE_CLASSES + right_cls.min(NUM_PHONE_CLASSES - 1)] = 1.0;

    // Build (21, 37) input tensor normalized by ch_mean / ch_std
    let mut x0 = vec![0.0f32; WINDOW_LEN * IN_CH];
    for wi in 0..WINDOW_LEN {
        let base = wi * IN_CH;
        for c in 0..FRAME_FEAT_DIM {
            x0[base + c] = (win[wi][c] - model.ch_mean[c]) / model.ch_std[c];
        }
        for p in 0..(2 * NUM_PHONE_CLASSES) {
            x0[base + FRAME_FEAT_DIM + p] = ph_oh[p];
        }
    }

    let h1 = conv1d_same_relu(&x0, WINDOW_LEN, IN_CH, &model.c1_w, &model.c1_b, 48, 5);
    let h2 = conv1d_same_relu(&h1, WINDOW_LEN, 48, &model.c2_w, &model.c2_b, 48, 5);
    let h3 = conv1d_same_relu(&h2, WINDOW_LEN, 48, &model.c3_w, &model.c3_b, 32, 3);

    // Pool center 5 frames (8..13) -> 160 + global mean (32) + ph_oh (16) = 208
    let mut feat = [0.0f32; 208];
    let mut pos = 0usize;
    for t in 8..13 {
        for c in 0..32 {
            feat[pos] = h3[t * 32 + c];
            pos += 1;
        }
    }
    for c in 0..32 {
        let mut s = 0.0f32;
        for t in 0..WINDOW_LEN {
            s += h3[t * 32 + c];
        }
        feat[pos] = s / WINDOW_LEN as f32;
        pos += 1;
    }
    for p in 0..16 {
        feat[pos] = ph_oh[p];
        pos += 1;
    }

    // FC1 (208 -> 64) + ReLU -> FC2 (64 -> 1)
    let mut out_val = model.fc2_b;
    for j in 0..64 {
        let mut acc = model.fc1_b[j];
        for i in 0..208 {
            acc += feat[i] * model.fc1_w[i * 64 + j];
        }
        let z = acc.max(0.0);
        out_val += z * model.fc2_w[j];
    }
    out_val.clamp(-MAX_SHIFT_FRAMES, MAX_SHIFT_FRAMES)
}

/// Refines phoneme boundaries in-place using the embedded pure-Rust v2 1D-CNN.
pub fn refine_boundaries_from_features(
    phonemes: &[String],
    boundaries: &[f64],
    voiced: &[f32],
    spec64: &[Vec<f32>],
    bap5: &[[f32; 5]],
    hop_sec: f64,
    max_shift_sec: f64,
    min_seg_sec: f64,
    num_passes: usize,
) -> Vec<f64> {
    let n_ph = phonemes.len();
    if n_ph < 2 || boundaries.len() != n_ph + 1 || voiced.len() < 8 {
        return boundaries.to_vec();
    }
    let Some(model) = load_model() else {
        return boundaries.to_vec();
    };

    let ff = build_frame_features(voiced, spec64, bap5);
    if ff.len() < 8 {
        return boundaries.to_vec();
    }

    let orig = boundaries.to_vec();
    let mut cur = orig.clone();
    let total_dur = *orig.last().unwrap_or(&0.0);
    let passes = num_passes.clamp(1, 3);

    for p_idx in 0..passes {
        let mut next = cur.clone();
        let step_cap = if p_idx == 0 {
            max_shift_sec
        } else {
            (max_shift_sec * 0.5).min(0.015)
        };
        for bi in 1..n_ph {
            let cl = phone_to_universal_class(&phonemes[bi - 1]);
            let cr = phone_to_universal_class(&phonemes[bi]);
            if cl == 0 && cr == 0 {
                continue;
            }
            let c_idx = ((cur[bi] / hop_sec).round() as isize).clamp(0, (ff.len() - 1) as isize) as usize;
            let shift_fr = predict_single_shift(model, &ff, c_idx, cl, cr);
            let dt = (shift_fr as f64 * hop_sec).clamp(-step_cap, step_cap);
            next[bi] = (cur[bi] + dt).clamp(orig[bi] - max_shift_sec, orig[bi] + max_shift_sec);
        }

        for bi in 1..n_ph {
            let lo = next[bi - 1] + min_seg_sec;
            let hi = if bi + 1 == n_ph {
                orig[bi + 1] - min_seg_sec
            } else {
                total_dur - (n_ph - bi) as f64 * min_seg_sec
            };
            if lo < hi {
                next[bi] = next[bi].clamp(lo, hi);
            } else {
                next[bi] = cur[bi];
            }
        }
        let valid = (1..next.len()).all(|k| next[k] > next[k - 1] + 0.002);
        if !valid {
            break;
        }
        cur = next;
    }

    cur
}

/// Fused Auto-Draft + Neural Boundary Refiner for unlabelled `.wav` files:
/// 1. Extracts lightweight 44.1 kHz / 220-hop STFT Mel-64 + voicing + bap5 features directly from `.wav`.
/// 2. Detects actual active speech start/end (trims outer silence accurately instead of blind 10% edges).
/// 3. Places class-weighted initial phoneme boundaries inside active speech.
/// 4. Runs 3-pass coarse-to-fine v2 1D-CNN snapping so boundaries land cleanly on acoustic transitions!
pub fn refine_drafted_wav_boundaries(
    wav_path: &Path,
    phonemes: &[String],
    duration_sec: f64,
) -> Vec<f64> {
    let n = phonemes.len();
    let dur = duration_sec.max(0.20);
    // Fallback heuristic if WAV cannot be read
    let make_fallback = |t_start: f64, t_end: f64| -> Vec<f64> {
        let mut b = Vec::with_capacity(n + 1);
        b.push(0.0);
        if n <= 1 {
            b.push(dur);
            return b;
        }
        let has_lead_sil = phone_to_universal_class(&phonemes[0]) == 0;
        let has_tail_sil = phone_to_universal_class(&phonemes[n - 1]) == 0;
        let i0 = if has_lead_sil { 1 } else { 0 };
        let i1 = if has_tail_sil && n > i0 + 1 { n - 1 } else { n };
        if has_lead_sil {
            b.push(t_start);
        }
        let mut weights: Vec<f64> = Vec::with_capacity(i1.saturating_sub(i0));
        for ph in &phonemes[i0..i1] {
            let cls = phone_to_universal_class(ph);
            let w = match cls {
                1 => 1.0,   // vowel
                0 => 0.35,  // internal sil/cl
                2 | 3 => 0.35, // stops
                _ => 0.50,  // fricatives/nasals/liquids
            };
            weights.push(w);
        }
        let w_sum: f64 = weights.iter().sum::<f64>().max(1e-6);
        let span = (t_end - t_start).max(0.04);
        let mut acc = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            acc += w;
            if k + 1 < weights.len() {
                b.push(t_start + span * (acc / w_sum));
            }
        }
        if has_tail_sil {
            b.push(t_end);
        }
        b.push(dur);
        b
    };

    let Ok(mut x) = crate::dsp::load_wav_mono_44k(wav_path) else {
        let edge = (dur * 0.10).clamp(0.04, 0.18);
        return make_fallback(edge, (dur - edge).max(edge + 0.05));
    };
    // Normalize analysis copy to -6 dBFS peak so Mel-64 matches boundary_refiner.bin's training distribution
    let x_pk = x.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if x_pk > 1e-4 {
        let g = 0.50f32 / x_pk;
        for s in &mut x {
            *s *= g;
        }
    }
    let sr = 44100usize;
    let hop = 220usize;
    let hop_sec = hop as f64 / sr as f64;
    let actual_dur = (x.len() as f64 / sr as f64).max(0.05);
    let n_frames = ((x.len() + hop - 1) / hop).max(8);

    // Fast 2048-pt Hann STFT -> 64 Mel bands + 5-band SFM bap5 + frame RMS/voicing
    let nfft = 2048usize;
    let half = nfft / 2;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(nfft);
    let hann: Vec<f32> = (0..nfft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (nfft - 1) as f32).cos()))
        .collect();
    let w2: f32 = hann.iter().map(|v| v * v).sum::<f32>().max(1e-6);

    // Precompute 64 Mel bin edges across 0..22050 Hz
    let hz_to_mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let mel_to_hz = |m: f32| 700.0 * ((m / 1127.0).exp() - 1.0);
    let m_max = hz_to_mel(22050.0);
    let df = sr as f32 / nfft as f32;
    let mut mel_edges = [0usize; 65];
    for m in 0..=64 {
        let hz = mel_to_hz(m_max * m as f32 / 64.0);
        mel_edges[m] = ((hz / df).round() as usize).min(1024);
    }

    let mut spec64 = vec![vec![-10.0f32; 64]; n_frames];
    let mut bap5 = vec![[1.0f32; 5]; n_frames];
    let mut rms_db = vec![-90.0f32; n_frames];
    let mut voiced = vec![0.0f32; n_frames];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); nfft];

    for fi in 0..n_frames {
        let center = fi * hop;
        let mut e_sq = 0.0f32;
        for i in 0..nfft {
            let si = center as isize + i as isize - half as isize;
            let s = if si >= 0 && (si as usize) < x.len() {
                x[si as usize]
            } else {
                0.0
            };
            let sw = s * hann[i];
            e_sq += sw * sw;
            buf[i] = Complex::new(sw, 0.0);
        }
        rms_db[fi] = 10.0 * (e_sq / w2 + 1e-12).log10();
        fft.process(&mut buf);
        let mut pwr = [0.0f32; 1025];
        for k in 0..1025 {
            pwr[k] = (buf[k].re * buf[k].re + buf[k].im * buf[k].im) / w2;
        }
        // 64 Mel log-amplitude
        for m in 0..64 {
            let a = mel_edges[m];
            let b = mel_edges[m + 1].max(a + 1).min(1025);
            let mut s = 0.0f32;
            for k in a..b {
                s += pwr[k];
            }
            let avg = s / (b - a) as f32;
            spec64[fi][m] = (0.5 * (avg.max(1e-12)).ln()).max(-12.0);
        }
        // 5-band Spectral Flatness
        let mut bp = [1.0f32; 5];
        for band in 0..5 {
            let b0 = band * 204;
            let b1 = b0 + 204;
            let mut lsum = 0.0f32;
            let mut asum = 0.0f32;
            for k in b0..b1 {
                let p = pwr[k].max(1e-20);
                lsum += p.ln();
                asum += p;
            }
            let sfm = ((lsum / 204.0).exp() / (asum / 204.0).max(1e-20)).clamp(0.001, 1.0);
            bp[band] = sfm;
        }
        bap5[fi] = bp;
    }

    // Detect active speech window [t_start, t_end] and voiced frames
    let mut sorted_db = rms_db.clone();
    sorted_db.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let peak_db = sorted_db[(sorted_db.len() * 98 / 100).min(sorted_db.len() - 1)];
    let sil_thr = peak_db - 32.0;
    // Require 3 consecutive active frames (15ms) to reject isolated lip smacks/clicks/mic pops
    let first_act = (0..n_frames.saturating_sub(2))
        .find(|&i| rms_db[i] > sil_thr && rms_db[i + 1] > sil_thr && rms_db[i + 2] > sil_thr)
        .or_else(|| rms_db.iter().position(|&d| d > sil_thr))
        .unwrap_or(0);
    let last_act = (0..n_frames.saturating_sub(2))
        .rev()
        .find(|&i| rms_db[i] > sil_thr && rms_db[i + 1] > sil_thr && rms_db[i + 2] > sil_thr)
        .map(|i| i + 2)
        .or_else(|| rms_db.iter().rposition(|&d| d > sil_thr))
        .unwrap_or(n_frames - 1);
    for fi in 0..n_frames {
        let low_lf = spec64[fi][1..12].iter().sum::<f32>() / 11.0;
        let hi_hf = spec64[fi][36..60].iter().sum::<f32>() / 24.0;
        if rms_db[fi] > sil_thr && bap5[fi][0] < 0.25 && low_lf > hi_hf + 0.3 {
            voiced[fi] = 1.0;
        }
    }

    let t_start = ((first_act as f64 * hop_sec) - 0.015).clamp(0.015, (actual_dur - 0.08).max(0.015));
    let t_end = ((last_act as f64 * hop_sec) + 0.025).clamp(t_start + 0.04, (actual_dur - 0.010).max(t_start + 0.04));

    let init_bnds = make_fallback(t_start, t_end);
    refine_boundaries_from_features(
        phonemes,
        &init_bnds,
        &voiced,
        &spec64,
        &bap5,
        hop_sec,
        0.055,
        0.015,
        3,
    )
}

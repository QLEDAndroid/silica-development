use crate::nofs::{
    build_group_catalogue, build_pt_model0_stream, build_res_generator_stream, build_root_config_x91,
    build_scratch_ude, encode_substitution_rules, NofsWriter,
};
use crate::project::{
    default_rules_for_language, is_phone_voiced, is_silence, is_vowel, sanitize_project_for_build,
    ude_phones_for_language, AnnotatedSample, VoiceProject,
};
use crate::r2_models::{train_and_build_f0model, train_and_build_f0model_g3, train_pitch_transform_models, AutoPitchMode, UnitF0Track, UnitTrainData};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PitchEstimatorMode {
    YinFast,
    HarmonicRefined,
    SwiftF0Onnx,
}


pub struct LoadedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_sec: f64,
    /// Downsampled spectrogram columns (cols x bins, 0..1 normalized) for fast GUI rendering
    pub spec_cols: usize,
    pub spec_bins: usize,
    pub spec_data: Vec<f32>,
    /// Per-column F0 pitch curve in Hz (0.0 = unvoiced) for spectrogram overlay
    pub f0_curve: Vec<f32>,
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
            let shift = (spec.bits_per_sample.saturating_sub(1)).min(62);
            let max_v = ((1i64 << shift) as f32).max(1.0);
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
    // Remove DC offset (matching Python load_wav_mono_44k)
    if !mono.is_empty() {
        let mean: f64 = mono.iter().map(|&s| s as f64).sum::<f64>() / mono.len() as f64;
        let mean_f = mean as f32;
        for s in &mut mono {
            *s -= mean_f;
        }
    }
    if spec.sample_rate as usize == SAMPLE_RATE || mono.len() < 4 {
        return Ok(mono);
    }
    Ok(resample_sinc_aa(&mono, spec.sample_rate, SAMPLE_RATE as u32))
}

/// Anti-aliased Hann-windowed sinc resampler (prevents HF foldover aliasing & droop on 48k->44.1k and 44.1k->16k).
pub fn resample_sinc_aa(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.len() < 4 || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    // Low-pass cutoff <= Nyquist of target rate when downsampling
    let cutoff = if dst_sr < src_sr {
        (dst_sr as f64 / src_sr as f64) * 0.96
    } else {
        0.96
    };
    let half_taps = if dst_sr < src_sr {
        ((12.0 * ratio).ceil() as isize).clamp(12, 48)
    } else {
        12isize
    };
    let half_f = half_taps as f64;
    let n_in = input.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in -half_taps..=half_taps {
            let idx = center + k;
            if idx < 0 || idx >= n_in {
                continue;
            }
            let d = pos - idx as f64;
            if d.abs() >= half_f {
                continue;
            }
            let win = 0.5 * (1.0 + (PI * d / half_f).cos());
            let x = PI * cutoff * d;
            let sinc = if x.abs() < 1e-8 { 1.0 } else { x.sin() / x };
            let w = win * sinc;
            acc += input[idx as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-9 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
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

    // Compute lightweight F0 pitch curve aligned to spec_cols for spectrogram overlay
    let mut f0_curve = vec![0.0f32; spec_cols];
    let tau_min = (SAMPLE_RATE / 900).max(20);
    let tau_max = (SAMPLE_RATE / 75).min(600);
    let win_len = tau_max * 2;
    for c in 0..spec_cols {
        let start = (c * step).min(samples.len().saturating_sub(win_len));
        if start + win_len > samples.len() {
            continue;
        }
        let seg = &samples[start..start + win_len];
        let energy: f32 = seg.iter().map(|s| s * s).sum::<f32>() / win_len as f32;
        if energy < 1.5e-4 {
            continue;
        }
        let mut best_tau = 0usize;
        let mut best_val = 1.0f32;
        let mut running_sum = 0.0f32;
        for tau in 1..=tau_max {
            let mut d = 0.0f32;
            for j in 0..tau_max {
                let diff = seg[j] - seg[j + tau];
                d += diff * diff;
            }
            running_sum += d;
            if tau >= tau_min && running_sum > 1e-9 {
                let cmnd = d * (tau as f32) / running_sum;
                if cmnd < best_val {
                    best_val = cmnd;
                    best_tau = tau;
                }
            }
        }
        if best_tau >= tau_min && best_val < 0.22 {
            f0_curve[c] = SAMPLE_RATE as f32 / best_tau as f32;
        }
    }
    if spec_cols >= 5 {
        let raw_f0 = f0_curve.clone();
        for c in 2..(spec_cols - 2) {
            let mut w: Vec<f32> = raw_f0[c - 2..=c + 2].iter().copied().filter(|&v| v > 65.0).collect();
            if w.len() >= 3 {
                w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                f0_curve[c] = w[w.len() / 2];
            } else {
                f0_curve[c] = 0.0;
            }
        }
    }

    Ok(LoadedAudio {
        samples,
        sample_rate: SAMPLE_RATE as u32,
        duration_sec,
        spec_cols,
        spec_bins,
        spec_data,
        f0_curve,
    })
}

pub struct CoderTables {
    pub proj_spec64: Vec<f32>,    // 1025 x 64 row-major
    pub recon_spec64: Vec<f32>,   // 64 x 1025 row-major
    pub thumb_mat: Vec<f32>,      // 64 x 32 row-major
    pub fnyq: f64,
    pub lip_mag: Vec<f32>,        // 1024 entries for bins 1..1024
    pub lf_table: Vec<f32>,       // 64 x 1024 row-major (rd in [0.05, 2.95], h in [0.02, 250.0])
    pub lf_phase_table: Vec<f32>, // 64 x 1024 row-major
}

const LF_H_GRID_LEN: usize = 1024;

fn ciglet_lfmodel_from_rd(rd: f64) -> (f64, f64, f64, f64, f64) {
    // Exact Fant (1995) Eq. (5)-(7) glottal source parameterization, smoothly clamped
    // to [0.21, 2.7] so high-Rd breathy/nasal frames never hit the rg blowup or te collapse.
    let rd_val = if rd.is_finite() { rd.clamp(0.21, 2.7) } else { 0.8 };
    let ra = (-1.0 + 4.8 * rd_val) / 100.0;
    let rk = (22.4 + 11.8 * rd_val) / 100.0;
    let rg = (rk * (0.5 + 1.2 * rk)) / (0.44 * rd_val - 4.0 * ra * (0.5 + 1.2 * rk));
    ((1.0 / (2.0 * rg)) * (rk + 1.0), 1.0 / (2.0 * rg), ra, 1.0, 1.0)
}

impl CoderTables {
    pub fn new(fnyq: f64) -> Self {
        // Exact libllsm2/coder.c Mel-DCT64 anti-aliased projection (IDCT64 @ C1024 @ W_mel)
        // and exact inverse (W_mel_inv @ I1025_inv @ C64_inv) matching Python _get_llsm_coder_tables!
        const NS: usize = 1025;
        let mel_floor = 1127.01048 * (1.0_f64 + 50.0 / 700.0).ln();
        let mel_ceil = 1127.01048 * (1.0_f64 + fnyq / 700.0).ln();
        let mut melaxis = vec![0.0f64; NS];
        for i in 0..NS {
            let m = mel_floor + (mel_ceil - mel_floor) * (i as f64 / NS as f64);
            melaxis[i] = 700.0 * ((m / 1127.01048).exp() - 1.0);
        }

        // C1024 (64 x 1024) and IDCT64 (64 x 64)
        let mut c1024 = vec![0.0f64; 64 * 1024];
        for k in 0..64 {
            let scale = if k == 0 { 0.5 } else { 1.0 };
            for n in 0..1024 {
                c1024[k * 1024 + n] = scale * (PI * k as f64 * (n as f64 + 0.5) / 1024.0).cos();
            }
        }
        let mut idct64 = vec![0.0f64; 64 * 64];
        for m in 0..64 {
            for k in 0..64 {
                idct64[m * 64 + k] = (PI * k as f64 * (m as f64 + 0.5) / 64.0).cos() * (2.0 / 1024.0);
            }
        }
        // M = IDCT64 @ C1024 (64 x 1024)
        let mut idct_c = vec![0.0f64; 64 * 1024];
        for m in 0..64 {
            for n in 0..1024 {
                let mut acc = 0.0f64;
                for k in 0..64 {
                    acc += idct64[m * 64 + k] * c1024[k * 1024 + n];
                }
                idct_c[m * 1024 + n] = acc;
            }
        }
        // proj_spec64 = (M @ W_mel).T (1025 x 64): sparse accumulation over W_mel's 2 nonzeros per row
        let mut proj_f64 = vec![0.0f64; NS * 64];
        let bin_hz = fnyq / 1024.0;
        for i in 0..1024 {
            let pos = (melaxis[i] / bin_hz).clamp(0.0, 1024.0);
            let idx0 = (pos.floor() as usize).min(1023);
            let frac = pos - idx0 as f64;
            let w0 = 1.0 - frac;
            let w1 = frac;
            for m in 0..64 {
                let v = idct_c[m * 1024 + i];
                proj_f64[idx0 * 64 + m] += v * w0;
                proj_f64[(idx0 + 1) * 64 + m] += v * w1;
            }
        }
        let proj: Vec<f32> = proj_f64.iter().map(|&v| v as f32).collect();

        // Exact inverse: C64_inv (64 x 64) -> I1025_inv (1025 x 64) -> W_mel_inv (1025 x 1025)
        let mut c64_inv = vec![0.0f64; 64 * 64];
        for k in 0..64 {
            let scale = if k == 0 { 0.5 } else { 1.0 };
            for m in 0..64 {
                c64_inv[k * 64 + m] = scale * (PI * k as f64 * (m as f64 + 0.5) / 64.0).cos() * (2.0 / 64.0);
            }
        }
        let mut ic = vec![0.0f64; NS * 64];
        for n in 0..NS {
            let nn = n.min(1023);
            for m in 0..64 {
                let mut acc = 0.0f64;
                for k in 0..64 {
                    let i_nk = (PI * k as f64 * (nn as f64 + 0.5) / 1024.0).cos();
                    acc += i_nk * c64_inv[k * 64 + m];
                }
                ic[n * 64 + m] = acc;
            }
        }
        let mut recon = vec![0.0f32; 64 * NS];
        for j in 0..NS {
            let fv = j as f64 * bin_hz;
            if fv <= melaxis[0] {
                for m in 0..64 {
                    recon[m * NS + j] = ic[m] as f32;
                }
            } else if fv >= melaxis[NS - 1] {
                for m in 0..64 {
                    recon[m * NS + j] = ic[(NS - 1) * 64 + m] as f32;
                }
            } else {
                let mut idx = melaxis.partition_point(|&mv| mv < fv).saturating_sub(1);
                idx = idx.min(NS - 2);
                let fw = (fv - melaxis[idx]) / (melaxis[idx + 1] - melaxis[idx]).max(1e-12);
                for m in 0..64 {
                    let v = (1.0 - fw) * ic[idx * 64 + m] + fw * ic[(idx + 1) * 64 + m];
                    recon[m * NS + j] = v as f32;
                }
            }
        }
        // Exact Python _get_thumb32_dct_mat(): normalized DCT-II k=1..32 (zero-mean, excludes DC c=0) * 0.25
        // Matches SynthV Studio's Viterbi unit-selection & DTW concatenation cost scale 1-to-1!
        let mut thumb = vec![0.0f32; 64 * 32];
        let scale = (2.0 / 64.0_f64).sqrt() * 0.25;
        for r in 0..64 {
            for c in 0..32 {
                let k = (c + 1) as f64;
                thumb[r * 32 + c] = (scale * (PI * k * (r as f64 + 0.5) / 64.0).cos()) as f32;
            }
        }
        let rr = 128.0 / (9.0 * PI * PI);
        let lr = (8.0 * 1.5) / (300.0 * PI * 340.0);
        let mut lip_mag = vec![1.0f32; 1024];
        for j in 1..NS {
            let omega = 2.0 * PI * (j as f64 + 1.0) * (fnyq / NS as f64);
            lip_mag[j - 1] = ((omega * lr * rr) / (rr * rr + (omega * lr) * (omega * lr)).sqrt()) as f32;
        }

        let mut lf_table = vec![0.0f32; 64 * LF_H_GRID_LEN];
        let mut lf_phase_table = vec![0.0f32; 64 * LF_H_GRID_LEN];
        let mut h_grid = vec![0.0f64; LF_H_GRID_LEN];
        for k in 0..LF_H_GRID_LEN {
            h_grid[k] = 0.02 + (250.0 - 0.02) * (k as f64 / (LF_H_GRID_LEN - 1) as f64);
        }
        let eval_lf_c = |w: f64, te: f64, wg: f64, dt: f64, alpha: f64, eps: f64, e0: f64, exp_ate: f64, em_d: f64, ret_scale: f64, sin_wgte: f64, cos_wgte: f64| -> (f64, f64) {
            let (s_te, c_te) = (w * te).sin_cos();
            let tr = alpha * sin_wgte - wg * cos_wgte;
            let ti = -w * sin_wgte;
            let mr = c_te * tr + s_te * ti;
            let mi = c_te * ti - s_te * tr;
            let nr = e0 * (wg + exp_ate * mr);
            let ni = e0 * (exp_ate * mi);
            let dr = alpha * alpha - w * w + wg * wg;
            let di = -2.0 * alpha * w;
            let d2 = (dr * dr + di * di).max(1e-30);
            let p1r = (nr * dr + ni * di) / d2;
            let p1i = (ni * dr - nr * di) / d2;

            let (s_dt, c_dt) = (w * dt).sin_cos();
            let e_nr = 1.0 - em_d * c_dt;
            let e_ni = em_d * s_dt;
            let ed2 = (eps * eps + w * w).max(1e-30);
            let ter = (e_nr * eps + e_ni * w) / ed2;
            let tei = (e_ni * eps - e_nr * w) / ed2;
            let inv_w = 1.0 / w.max(1e-12);
            let tlr = (s_dt * inv_w) * em_d;
            let tli = (-(1.0 - c_dt) * inv_w) * em_d;
            let dr2 = ter - tlr;
            let di2 = tei - tli;
            let p2r = ret_scale * (c_te * dr2 + s_te * di2);
            let p2i = ret_scale * (c_te * di2 - s_te * dr2);
            (p1r + p2r, p1i + p2i)
        };

        for r_i in 0..64 {
            let r_val = 0.05 + (2.95 - 0.05) * (r_i as f64 / 63.0);
            let (te, mtp, ta, tc, ee) = ciglet_lfmodel_from_rd(r_val);
            let wg = PI / mtp;
            let dt = tc - te;
            let mut lo_e = 1e-5 / dt.max(1e-6);
            let mut hi_e = 2.0 / ta.max(1e-6) + 10.0;
            for _ in 0..50 {
                let mid = 0.5 * (lo_e + hi_e);
                if mid * ta - (1.0 - (-((mid * dt).min(700.0))).exp()) < 0.0 {
                    lo_e = mid;
                } else {
                    hi_e = mid;
                }
            }
            let eps = 0.5 * (lo_e + hi_e);
            let em_d = (-((eps * dt).min(700.0))).exp();
            let ret_scale = -ee / (eps * ta).max(1e-12);
            let a_ret = ret_scale * ((1.0 - em_d) / eps.max(1e-12) - dt * em_d);

            let (sin_wgte, cos_wgte) = (wg * te).sin_cos();
            let mut lo_a = -50.0f64;
            let mut hi_a = 50.0f64;
            let ea_lo = (lo_a * te).clamp(-300.0, 300.0).exp();
            let v_lo = (-ee / (ea_lo * sin_wgte)) * (wg + ea_lo * (lo_a * sin_wgte - wg * cos_wgte)) / (lo_a * lo_a + wg * wg) + a_ret;
            for _ in 0..50 {
                let mid = 0.5 * (lo_a + hi_a);
                let ea_m = (mid * te).clamp(-300.0, 300.0).exp();
                let v_m = (-ee / (ea_m * sin_wgte)) * (wg + ea_m * (mid * sin_wgte - wg * cos_wgte)) / (mid * mid + wg * wg) + a_ret;
                if (v_m > 0.0) == (v_lo > 0.0) {
                    lo_a = mid;
                } else {
                    hi_a = mid;
                }
            }
            let alpha = 0.5 * (lo_a + hi_a);
            let exp_ate = (alpha * te).clamp(-300.0, 300.0).exp();
            let e0 = -ee / (sin_wgte * exp_ate);

            let (f0r, f0i) = eval_lf_c(2.0 * PI, te, wg, dt, alpha, eps, e0, exp_ate, em_d, ret_scale, sin_wgte, cos_wgte);
            let mag_f0 = (f0r * f0r + f0i * f0i).sqrt().max(1e-12);
            let row_off = r_i * LF_H_GRID_LEN;
            let mut prev_ang = 0.0f64;
            for k in 0..LF_H_GRID_LEN {
                let h = h_grid[k];
                let (sr, si) = eval_lf_c(2.0 * PI * h, te, wg, dt, alpha, eps, e0, exp_ate, em_d, ret_scale, sin_wgte, cos_wgte);
                let mag = (sr * sr + si * si).sqrt();
                lf_table[row_off + k] = ((mag / mag_f0) / h) as f32;
                let mut ang = si.atan2(sr);
                if k > 0 {
                    while ang - prev_ang > PI { ang -= 2.0 * PI; }
                    while ang - prev_ang < -PI { ang += 2.0 * PI; }
                }
                prev_ang = ang;
                lf_phase_table[row_off + k] = ang as f32;
            }
        }

        Self {
            proj_spec64: proj,
            recon_spec64: recon,
            thumb_mat: thumb,
            fnyq,
            lip_mag,
            lf_table,
            lf_phase_table,
        }
    }

    #[inline]
    pub fn eval_lf_mag(&self, rd: f32, h: f32) -> f32 {
        let r_idx = (((rd.clamp(0.05, 2.95) - 0.05) / (2.95 - 0.05)) * 63.0).round().clamp(0.0, 63.0) as usize;
        let hp = (((h - 0.02) / (250.0 - 0.02)) * (LF_H_GRID_LEN - 1) as f32).clamp(0.0, (LF_H_GRID_LEN - 2) as f32);
        let h0 = hp as usize;
        let hf = hp - h0 as f32;
        let off = r_idx * LF_H_GRID_LEN;
        self.lf_table[off + h0] * (1.0 - hf) + self.lf_table[off + h0 + 1] * hf
    }

    /// Normalized glottal flow-derivative magnitude |G'(2*pi*h)| / |G'(2*pi)| (includes lip radiation d/dt).
    #[inline]
    pub fn eval_lf_deriv_mag(&self, rd: f32, h: f32) -> f32 {
        self.eval_lf_mag(rd, h) * h.max(0.02)
    }

    #[inline]
    pub fn eval_lf_phase(&self, rd: f32, h: f32) -> f32 {
        let r_idx = (((rd.clamp(0.05, 2.95) - 0.05) / (2.95 - 0.05)) * 63.0).round().clamp(0.0, 63.0) as usize;
        let hp = (((h - 0.02) / (250.0 - 0.02)) * (LF_H_GRID_LEN - 1) as f32).clamp(0.0, (LF_H_GRID_LEN - 2) as f32);
        let h0 = hp as usize;
        let hf = hp - h0 as f32;
        let off = r_idx * LF_H_GRID_LEN;
        let raw = self.lf_phase_table[off + h0] * (1.0 - hf) + self.lf_phase_table[off + h0 + 1] * hf;
        let two_pi = std::f32::consts::TAU;
        ((raw + std::f32::consts::PI).rem_euclid(two_pi)) - std::f32::consts::PI
    }

    #[inline]
    pub fn eval_lip_mag(&self, hz: f32) -> f32 {
        let bin = ((hz as f64 / self.fnyq) * 1024.0).clamp(1.0, 1024.0) - 1.0;
        let b0 = (bin as usize).min(1022);
        let bf = (bin - b0 as f64) as f32;
        self.lip_mag[b0] * (1.0 - bf) + self.lip_mag[b0 + 1] * bf
    }
}

fn estimate_f0_yin(x: &[f32], n_frames: usize, voiced_gate: &[bool], f0_min: f64, f0_max: f64) -> Vec<f32> {
    let mut f0 = vec![0.0f32; n_frames];
    let sr_y = SAMPLE_RATE as f64 * 0.5;
    // Zero-phase 3-tap [0.25, 0.50, 0.25] anti-aliasing pre-filter before 2x decimation
    // prevents 11-22 kHz sibilance/harmonics from folding into 0-11 kHz and corrupting YIN CMND.
    let xd_len = (x.len() + 1) / 2;
    let mut xd = Vec::with_capacity(xd_len);
    for i in (0..x.len()).step_by(2) {
        let xm = if i > 0 { x[i - 1] } else { x[i] };
        let xp = if i + 1 < x.len() { x[i + 1] } else { x[i] };
        xd.push(0.25 * xm + 0.50 * x[i] + 0.25 * xp);
    }
    let hop_y = HOP_SAMPLES / 2;
    let w_len = 512usize;
    let max_tau = ((sr_y / f0_min) as usize).min(w_len - 2);
    let min_tau = ((sr_y / f0_max) as usize).max(2).min(max_tau.saturating_sub(1));
    if max_tau <= min_tau + 2 || xd.len() < w_len + max_tau {
        return f0;
    }

    let seg_len = w_len + max_tau + 2;
    let half_s = seg_len / 2;
    let mut x_pad = vec![0.0f32; half_s + xd.len() + half_s + seg_len];
    x_pad[half_s..half_s + xd.len()].copy_from_slice(&xd);

    let mut raw_v = Vec::new();
    let mut v_idx = Vec::new();
    let mut seg = vec![0.0f64; seg_len];
    for fi in 0..n_frames {
        if !voiced_gate[fi] {
            continue;
        }
        let start = fi * hop_y;
        if start + seg_len > x_pad.len() {
            continue;
        }
        let mut mean = 0.0f64;
        for j in 0..seg_len {
            let v = x_pad[start + j] as f64;
            seg[j] = v;
            mean += v;
        }
        mean /= seg_len as f64;
        for j in 0..seg_len {
            seg[j] -= mean;
        }
        let mut diff = vec![0.0f64; max_tau + 1];
        for tau in 1..=max_tau {
            let mut s = 0.0f64;
            for j in 0..w_len {
                let d = seg[j] - seg[j + tau];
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
        let hz = if found {
            let tau_f = if best_tau > 1 && best_tau < max_tau {
                let s0 = cmnd[best_tau - 1];
                let s1 = cmnd[best_tau];
                let s2 = cmnd[best_tau + 1];
                let denom = s0 - 2.0 * s1 + s2;
                let delta = if denom.abs() > 1e-12 {
                    (0.5 * (s0 - s2) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                best_tau as f64 + delta
            } else {
                best_tau as f64
            };
            (sr_y / tau_f) as f32
        } else {
            0.0
        };
        raw_v.push(hz);
        v_idx.push(fi);
    }

    let mut pos: Vec<f32> = raw_v.iter().copied().filter(|&v| v > 0.0).collect();
    if pos.is_empty() {
        return f0;
    }
    pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = pos[pos.len() / 2];
    let lo_ok = (f0_min as f32).max(med * 0.78);
    let hi_ok = (f0_max as f32).min(med * 1.28);
    let mut good_pos: Vec<usize> = Vec::new();
    for (k, v) in raw_v.iter_mut().enumerate() {
        if *v > 0.0 && *v < med * 0.62 {
            *v *= 2.0;
        } else if *v > med * 1.65 {
            *v *= 0.5;
        }
        if *v >= lo_ok && *v <= hi_ok {
            good_pos.push(k);
        }
    }
    if good_pos.is_empty() {
        for v in &mut raw_v {
            *v = med;
        }
    } else {
        for k in 0..raw_v.len() {
            if raw_v[k] < lo_ok || raw_v[k] > hi_ok {
                let p = good_pos.partition_point(|&g| g < k);
                raw_v[k] = if p == 0 {
                    raw_v[good_pos[0]]
                } else if p >= good_pos.len() {
                    raw_v[good_pos[good_pos.len() - 1]]
                } else {
                    let g0 = good_pos[p - 1];
                    let g1 = good_pos[p];
                    let frac = (k - g0) as f32 / (g1 - g0).max(1) as f32;
                    raw_v[g0] * (1.0 - frac) + raw_v[g1] * frac
                };
            }
        }
    }
    if raw_v.len() >= 5 {
        let orig = raw_v.clone();
        for k in 0..raw_v.len() {
            let mut w = [0.0f32; 5];
            for d in 0..5 {
                let j = (k as isize + d as isize - 2).clamp(0, orig.len() as isize - 1) as usize;
                w[d] = orig[j];
            }
            w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            raw_v[k] = w[2];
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

#[derive(Clone)]
struct PhoneClip {
    lcod_rows: Vec<Vec<u8>>,
    spec64: Vec<Vec<f32>>,
}

#[derive(Clone)]
struct PackedUnit {
    txt: Vec<u8>,
    txtp: Vec<u8>,
    thumb_desc: Vec<u8>,
    thumb_items: Vec<Vec<u8>>,
    lcod_desc: Vec<u8>,
    lcod_items: Vec<Vec<u8>>,
    llsm_desc: Vec<u8>,
    llsm_items: Vec<Vec<u8>>,
    median_f0: f32,
    n_frames: usize,
    diphones: Vec<(String, String)>,
    extracted_clips: Vec<(String, PhoneClip)>,
    train_data: Option<UnitTrainData>,
    f0_track: Option<UnitF0Track>,
}

fn encode_ar2_u8_raw(values: &[f32]) -> (f32, f32, Vec<u8>) {
    let dim = values.len();
    if dim == 0 {
        return (0.0, 0.0, Vec::new());
    }
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &x in values {
        let vc = if x.is_finite() { x.clamp(-120.0, 60.0) } else { -120.0 };
        vmin = vmin.min(vc);
        vmax = vmax.max(vc);
    }
    let num_blocks = (dim + 7) >> 3;
    if (vmax - vmin) < 1e-7 {
        let mut out = Vec::with_capacity(2 + (num_blocks + 1) / 2);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.resize(2 + (num_blocks + 1) / 2, 0u8);
        return (vmin, vmin + 1.0, out);
    }
    let inv_span = 255.0f32 / (vmax - vmin);
    let aligned = (num_blocks * 8).max(8);
    let mut q = vec![0u8; aligned];
    for i in 0..dim {
        let vc = if values[i].is_finite() { values[i].clamp(-120.0, 60.0) } else { -120.0 };
        q[i] = ((vc - vmin) * inv_span).round().clamp(0.0, 255.0) as u8;
    }
    if aligned > dim {
        let last = q[dim - 1];
        for i in dim..aligned {
            q[i] = last;
        }
    }
    let mut out = Vec::with_capacity(2 + ((num_blocks + 1) / 2) + aligned);
    out.extend_from_slice(&(q[0] as u16).to_le_bytes());
    let mut blk = 0usize;
    while blk < num_blocks {
        let has_second = blk + 1 < num_blocks;
        let tag = if has_second { 0x88u8 } else { 0x80u8 };
        out.push(tag);
        out.extend_from_slice(&q[blk * 8..(blk + 1) * 8]);
        if has_second {
            out.extend_from_slice(&q[(blk + 1) * 8..(blk + 2) * 8]);
        }
        blk += 2;
    }
    (vmin, vmax, out)
}

fn build_llsm_col_desc(hop_sec: f32) -> Vec<u8> {
    let mut col_desc = Vec::with_capacity(64);
    col_desc.extend_from_slice(&10u16.to_le_bytes());
    col_desc.extend_from_slice(&[0x20, 0x11]);
    col_desc.extend_from_slice(&0.0f32.to_le_bytes());
    col_desc.extend_from_slice(&1000.0f32.to_le_bytes());
    col_desc.extend_from_slice(&[0x30, 0x22]);
    col_desc.extend_from_slice(&[0x20, 0x11]);
    col_desc.extend_from_slice(&(-0.2f32).to_le_bytes());
    col_desc.extend_from_slice(&0.2f32.to_le_bytes());
    col_desc.extend_from_slice(&[0x22, 0x11]);
    col_desc.extend_from_slice(&0.0f32.to_le_bytes());
    col_desc.extend_from_slice(&1200.0f32.to_le_bytes());
    col_desc.extend_from_slice(&[0x22, 0x11]);
    col_desc.extend_from_slice(&0.0f32.to_le_bytes());
    col_desc.extend_from_slice(&5.0f32.to_le_bytes());
    col_desc.extend_from_slice(&[0x30, 0x12]);
    col_desc.extend_from_slice(&(-std::f32::consts::PI).to_le_bytes());
    col_desc.extend_from_slice(&std::f32::consts::PI.to_le_bytes());
    col_desc.extend_from_slice(&[0x33, 0x22]);
    col_desc.extend_from_slice(&256u32.to_le_bytes());
    col_desc.extend_from_slice(&[0x33, 0x02]);
    col_desc.extend_from_slice(&4u32.to_le_bytes());
    col_desc.extend_from_slice(&[0x00, 0x00]);
    col_desc.extend_from_slice(&[0x00, 0x00]);
    col_desc.extend_from_slice(&4u32.to_le_bytes());
    col_desc.extend_from_slice(&hop_sec.to_le_bytes());
    col_desc
}

fn build_llsm_table_from_features(
    voiced: &[bool],
    f0: &[f32],
    rd: &[f32],
    spec64: &[Vec<f32>],
    bap5: &[[f32; 5]],
    spec_psd_1025: Option<&[[f32; 1025]]>,
    trs_blobs: Option<&[Option<Vec<u8>>]>,
    tables: &CoderTables,
    hop_sec: f32,
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let col_desc = build_llsm_col_desc(hop_sec);
    let n_frames = voiced.len();
    let fnyq = tables.fnyq as f32;
    let mut items = Vec::with_capacity(n_frames);
    let mut blob8_empty = Vec::with_capacity(60);
    for _ in 0..4 {
        blob8_empty.push(5u8);
        blob8_empty.extend_from_slice(&0.0f32.to_le_bytes());
        blob8_empty.extend_from_slice(&[0u8; 10]);
    }
    let mut psd_frame = [0.0f32; 1025];
    let mut vt_db_1025 = [0.0f32; 1025];
    let mut noise_db_1025 = [-120.0f32; 1025];
    let mut noise_psd_256 = [-120.0f32; 256];

    for t in 0..n_frames {
        let is_v = voiced[t] && f0[t] > 50.0;
        let f0_t = if is_v { f0[t].clamp(50.0, 1200.0) } else { 0.0 };
        let rd_t = rd[t].clamp(0.05, 2.95);

        if let Some(psds) = spec_psd_1025 {
            for b in 0..1025 {
                psd_frame[b] = psds[t][b].max(1e-12);
            }
        } else {
            for b in 0..1025 {
                let mut lv = 0.0f32;
                for k in 0..64 {
                    let w = tables.recon_spec64[k * 1025 + b];
                    if w != 0.0 {
                        lv += spec64[t][k] * w;
                    }
                }
                psd_frame[b] = (2.0 * lv.clamp(-15.0, 6.0)).exp().max(1e-12);
            }
        }
        for b in 0..1025 {
            let hz = fnyq * (b as f32 / 1024.0);
            if hz > fnyq - 1500.0 {
                let w = ((fnyq - hz) / 1500.0).clamp(0.0, 1.0);
                psd_frame[b] = (psd_frame[b] * w * w).max(1e-10);
            }
        }

        let mut item = Vec::with_capacity(512);
        let mut max_noise_db = -120.0f32;

        if is_v {
            let nhar = (((fnyq - 50.0) / f0_t).floor() as usize).clamp(3, 120);
            let vtl_step = (f0_t / 3.0).clamp(0.01, 1000.0);
            let u16_c0 = ((vtl_step / 1000.0) * 65535.0).round().clamp(1.0, 65535.0) as u16;
            item.push(1u8);
            item.extend_from_slice(&u16_c0.to_le_bytes());

            let bp = &bap5[t];
            let bap_pad = [
                0.0f32,
                bp[0].clamp(0.001, 0.995),
                bp[1].clamp(0.001, 0.995),
                bp[2].clamp(0.001, 0.995),
                bp[3].clamp(0.001, 0.995),
                bp[4].clamp(0.001, 0.995),
            ];
            for b in 0..1025 {
                let hz = fnyq * (b as f32 / 1024.0);
                let ap_pos = (hz / fnyq * 5.0).clamp(0.0, 4.9999);
                let ai = ap_pos as usize;
                let af = ap_pos - ai as f32;
                let mut ap = bap_pad[ai] * (1.0 - af) + bap_pad[ai + 1] * af;
                if hz < 500.0 {
                    ap = 1e-3;
                } else if hz < 2000.0 {
                    let rw = (hz - 500.0) / 1500.0;
                    ap = 1e-3 + (ap - 1e-3) * rw;
                }
                ap = ap.clamp(1e-3, 0.995);
                let s_noise = psd_frame[b] * ap;
                let s_harm = psd_frame[b] * (1.0 - ap);
                let ndb = (10.0 * s_noise.max(1e-12).log10()).clamp(-120.0, 20.0);
                noise_db_1025[b] = ndb;
                if ndb > max_noise_db { max_noise_db = ndb; }
                if b >= 1 {
                    let h_val = hz / f0_t;
                    let g_lf_deriv = tables.eval_lf_deriv_mag(rd_t, h_val).max(2.5e-4);
                    let vt_lin = 0.77 * (s_harm.max(1e-30) * std::f32::consts::TAU).sqrt() / g_lf_deriv;
                    vt_db_1025[b] = (20.0 * vt_lin.max(1e-12).log10()).clamp(-90.0, 32.0);
                }
            }
            vt_db_1025[0] = vt_db_1025[1];

            let vt_len = 3 * nhar;
            let mut vt_mag = Vec::with_capacity(vt_len);
            for m in 1..=vt_len {
                let hz = (m as f32) * (f0_t / 3.0);
                let fb = (hz / fnyq * 1024.0).clamp(0.0, 1023.999);
                let b0 = fb as usize;
                let bf = fb - b0 as f32;
                vt_mag.push(vt_db_1025[b0] * (1.0 - bf) + vt_db_1025[b0 + 1] * bf);
            }
            let (vmin, vmax, vt_comp) = encode_ar2_u8_raw(&vt_mag);
            item.push(1u8);
            item.extend_from_slice(&(vt_len as i32).to_le_bytes());
            item.extend_from_slice(&vmin.to_le_bytes());
            item.extend_from_slice(&vmax.to_le_bytes());
            item.extend_from_slice(&vt_comp);

            item.push(0u8);
            let u16_f0 = ((f0_t / 1200.0) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            item.extend_from_slice(&u16_f0.to_le_bytes());
            let u16_rd = ((rd_t / 5.0) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            item.extend_from_slice(&u16_rd.to_le_bytes());

            item.push(1u8);
            item.extend_from_slice(&(nhar as i32).to_le_bytes());
            let inv_2pi_255 = 255.0 / std::f32::consts::TAU;
            for h in 1..=nhar {
                let p = tables.eval_lf_phase(rd_t, h as f32);
                let pu8 = ((p + std::f32::consts::PI) * inv_2pi_255).round().clamp(0.0, 255.0) as u8;
                item.push(pu8);
            }
        } else {
            for b in 0..1025 {
                let ndb = (10.0 * psd_frame[b].max(1e-12).log10()).clamp(-120.0, 20.0);
                noise_db_1025[b] = ndb;
                if ndb > max_noise_db { max_noise_db = ndb; }
            }
            item.push(0u8);
            item.push(0u8);
            item.push(0u8);
            item.extend_from_slice(&0u16.to_le_bytes());
            let u16_rd = ((rd_t / 5.0) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            item.extend_from_slice(&u16_rd.to_le_bytes());
            item.push(0u8);
        }

        for k in 0..256 {
            let pos = (k as f32 / 255.0) * 1024.0;
            let b0 = (pos as usize).min(1023);
            let bf = pos - b0 as f32;
            noise_psd_256[k] = noise_db_1025[b0] * (1.0 - bf) + noise_db_1025[b0 + 1] * bf;
        }
        let (pmin, pmax, psd_comp) = encode_ar2_u8_raw(&noise_psd_256);
        item.extend_from_slice(&pmin.to_le_bytes());
        item.extend_from_slice(&pmax.to_le_bytes());
        item.extend_from_slice(&psd_comp);

        let is_sil = !is_v && max_noise_db < -92.0;
        let mut dc4 = [0.0f32; 4];
        if !is_sil {
            for k in 0..256 {
                let hz = fnyq * (k as f32 / 255.0);
                let p_lin = 10.0f32.powf(noise_psd_256[k] * 0.1);
                let ch = if hz < 3000.0 { 0 } else if hz < 6000.0 { 1 } else if hz < 10000.0 { 2 } else { 3 };
                dc4[ch] += p_lin;
            }
            for ch in 0..4 {
                dc4[ch] = (dc4[ch] / 256.0).clamp(0.0, 0.05);
            }
        }
        let dc_min = dc4.iter().copied().fold(f32::INFINITY, f32::min);
        let mut dc_max = dc4.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if dc_max - dc_min < 1e-6 {
            dc_max = dc_min + 1.0;
        }
        item.extend_from_slice(&dc_min.to_le_bytes());
        item.extend_from_slice(&dc_max.to_le_bytes());
        for ch in 0..4 {
            let u = (((dc4[ch] - dc_min) / (dc_max - dc_min)) * 255.0).round().clamp(0.0, 255.0) as u8;
            item.push(u);
        }

        item.push(1u8);
        item.extend_from_slice(&(blob8_empty.len() as i32).to_le_bytes());
        item.extend_from_slice(&blob8_empty);
        if let Some(Some(tblob)) = trs_blobs.and_then(|tb| tb.get(t)) {
            item.push(1u8);
            item.extend_from_slice(&(tblob.len() as i32).to_le_bytes());
            item.extend_from_slice(tblob);
        } else {
            item.push(0u8);
        }

        items.push(item);
    }
    (col_desc, items)
}

fn build_llsm_table_from_lcod(lcod_items: &[Vec<u8>], tables: &CoderTables, hop_sec: f32) -> (Vec<u8>, Vec<Vec<u8>>) {
    let n = lcod_items.len();
    let mut voiced = Vec::with_capacity(n);
    let mut f0 = Vec::with_capacity(n);
    let mut rd = Vec::with_capacity(n);
    let mut spec64 = Vec::with_capacity(n);
    let mut bap5 = Vec::with_capacity(n);
    for row in lcod_items {
        if row.len() < 98 {
            voiced.push(false);
            f0.push(0.0);
            rd.push(1.0);
            spec64.push(vec![-12.0; 64]);
            bap5.push([0.99; 5]);
            continue;
        }
        voiced.push(row[0] > 0);
        f0.push(f32::from_le_bytes(row[1..5].try_into().unwrap()));
        rd.push(u16::from_le_bytes([row[5], row[6]]) as f32 * (5.0 / 65535.0));
        let cmin = f32::from_le_bytes(row[7..11].try_into().unwrap());
        let cmax = f32::from_le_bytes(row[11..15].try_into().unwrap());
        let mut sp = vec![0.0f32; 64];
        for blk in 0..4 {
            let off = 17 + blk * 17 + 1;
            for j in 0..16 {
                sp[blk * 16 + j] = cmin + (row[off + j] as f32 / 255.0) * (cmax - cmin);
            }
        }
        spec64.push(sp);
        let bmin = f32::from_le_bytes(row[85..89].try_into().unwrap());
        let bmax = f32::from_le_bytes(row[89..93].try_into().unwrap());
        let mut bp = [0.0f32; 5];
        for k in 0..5 {
            bp[k] = (bmin + (row[93 + k] as f32 / 255.0) * (bmax - bmin)).clamp(0.0, 1.0);
        }
        bap5.push(bp);
    }
    build_llsm_table_from_features(&voiced, &f0, &rd, &spec64, &bap5, None, None, tables, hop_sec)
}

fn make_synthetic_cl_br_unit(
    phonemes: &[String],
    boundaries: &[f64],
    tables: &CoderTables,
    group_f0_hz: f32,
    is_breath: bool,
) -> PackedUnit {
    let dur = *boundaries.last().unwrap_or(&0.30);
    let n_frames = ((dur / HOP_SEC).round() as usize).max(6);
    let f_val = group_f0_hz.clamp(80.0, 1200.0);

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

    // Natural tilted -94..-115 dB silence floor (matching Python _make_silent_chunk) or soft pink breath
    let floor_64: Vec<f32> = (0..64).map(|k| -10.8 - 2.4 * (k as f32 / 63.0)).collect();
    let mut spec64_all = vec![floor_64.clone(); n_frames];
    if is_breath {
        let mid_t0 = boundaries.get(1).copied().unwrap_or(0.05);
        let mid_t1 = boundaries.get(2).copied().unwrap_or(dur - 0.05);
        for fi in 0..n_frames {
            let t = fi as f64 * HOP_SEC;
            if t >= mid_t0 && t <= mid_t1 {
                let u = ((t - mid_t0) / (mid_t1 - mid_t0).max(0.02)) as f32;
                let env = (std::f32::consts::PI * u.clamp(0.0, 1.0)).sin();
                for k in 0..64 {
                    let frac = k as f32 / 63.0;
                    // Soft natural breath contour around -5.8 Np -> -7.6 Np
                    let base = -5.8 - 1.8 * frac;
                    spec64_all[fi][k] = floor_64[k] + (base - floor_64[k]) * env;
                }
            }
        }
    }

    let mut lcod_items = Vec::with_capacity(n_frames);
    let rd_u16 = ((1.20f32 / 5.0) * 65535.0).round() as u16;
    for fi in 0..n_frames {
        let mut row = vec![0u8; 98];
        row[0] = 0; // unvoiced
        row[1..5].copy_from_slice(&f_val.to_le_bytes());
        row[5..7].copy_from_slice(&rd_u16.to_le_bytes());
        let sp = &spec64_all[fi];
        let mut cmin = f32::INFINITY;
        let mut cmax = f32::NEG_INFINITY;
        for &v in sp {
            cmin = cmin.min(v);
            cmax = cmax.max(v);
        }
        if (cmax - cmin) < 1e-6 {
            cmax = cmin + 1.0;
        }
        row[7..11].copy_from_slice(&cmin.to_le_bytes());
        row[11..15].copy_from_slice(&cmax.to_le_bytes());
        let mut sp_u8 = [0u8; 64];
        for k in 0..64 {
            sp_u8[k] = (((sp[k] - cmin) / (cmax - cmin)) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        row[15] = sp_u8[0];
        row[16] = 0;
        for blk in 0..4 {
            let off = 17 + blk * 17;
            row[off] = 0x88;
            row[off + 1..off + 17].copy_from_slice(&sp_u8[blk * 16..(blk + 1) * 16]);
        }
        // bap5 = [1.0; 5]
        let bmin = 0.999f32;
        let bmax = 1.000f32;
        row[85..89].copy_from_slice(&bmin.to_le_bytes());
        row[89..93].copy_from_slice(&bmax.to_le_bytes());
        for k in 0..5 {
            row[93 + k] = 255;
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

    let (txt, txtp) = build_txt_and_txtp(phonemes, boundaries, &[]);
    let diphones: Vec<(String, String)> = phonemes.windows(2).map(|w| (w[0].clone(), w[1].clone())).collect();
    PackedUnit {
        txt,
        txtp,
        thumb_desc,
        thumb_items,
        lcod_desc,
        lcod_items,
        llsm_desc: Vec::new(),
        llsm_items: Vec::new(),
        median_f0: f_val,
        n_frames,
        diphones,
        extracted_clips: Vec::new(),
        train_data: None,
        f0_track: None,
    }
}

fn make_silent_or_breath_clip(n_frames: usize, f_val: f32, is_breath: bool) -> PhoneClip {
    let n = n_frames.max(2);
    let floor_64: Vec<f32> = (0..64).map(|k| -10.8 - 2.4 * (k as f32 / 63.0)).collect();
    let mut spec64 = vec![floor_64.clone(); n];
    if is_breath {
        for fi in 0..n {
            let u = fi as f32 / (n - 1).max(1) as f32;
            let env = (std::f32::consts::PI * u.clamp(0.0, 1.0)).sin().max(0.0).powf(0.85);
            for k in 0..64 {
                let frac = k as f32 / 63.0;
                let base = -5.20 - 2.60 * frac;
                spec64[fi][k] = floor_64[k] + (base - floor_64[k]) * env;
            }
        }
    }
    let rd_u16 = ((1.20f32 / 5.0) * 65535.0).round() as u16;
    let mut lcod_rows = Vec::with_capacity(n);
    for fi in 0..n {
        let mut row = vec![0u8; 98];
        row[0] = 0;
        row[1..5].copy_from_slice(&f_val.to_le_bytes());
        row[5..7].copy_from_slice(&rd_u16.to_le_bytes());
        let sp = &spec64[fi];
        let mut cmin = f32::INFINITY;
        let mut cmax = f32::NEG_INFINITY;
        for &v in sp {
            cmin = cmin.min(v);
            cmax = cmax.max(v);
        }
        if (cmax - cmin) < 1e-6 {
            cmax = cmin + 1.0;
        }
        row[7..11].copy_from_slice(&cmin.to_le_bytes());
        row[11..15].copy_from_slice(&cmax.to_le_bytes());
        let mut sp_u8 = [0u8; 64];
        for k in 0..64 {
            sp_u8[k] = (((sp[k] - cmin) / (cmax - cmin)) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        row[15] = sp_u8[0];
        row[16] = 0;
        for blk in 0..4 {
            let off = 17 + blk * 17;
            row[off] = 0x88;
            row[off + 1..off + 17].copy_from_slice(&sp_u8[blk * 16..(blk + 1) * 16]);
        }
        row[85..89].copy_from_slice(&0.999f32.to_le_bytes());
        row[89..93].copy_from_slice(&1.000f32.to_le_bytes());
        for k in 0..5 {
            row[93 + k] = 255;
        }
        lcod_rows.push(row);
    }
    PhoneClip { lcod_rows, spec64 }
}


fn repack_lcod_spec64(row: &mut [u8], sp: &[f32]) {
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
}

fn taper_clip_to_cl(clip: &PhoneClip) -> PhoneClip {
    let mut out = clip.clone();
    let n = out.spec64.len();
    let k = n.min(3);
    for j in 0..k {
        let fi = n - k + j;
        let frac = if k > 1 { j as f32 / (k - 1) as f32 } else { 1.0 };
        let att = -0.35 + (-2.40 - (-0.35)) * frac;
        for v in &mut out.spec64[fi] {
            *v = (*v + att).max(-12.0);
        }
        repack_lcod_spec64(&mut out.lcod_rows[fi], &out.spec64[fi]);
    }
    out
}

fn taper_clip_from_cl(clip: &PhoneClip) -> PhoneClip {
    let mut out = clip.clone();
    let k = out.spec64.len().min(2);
    for j in 0..k {
        let frac = if k > 1 { j as f32 / (k - 1) as f32 } else { 0.0 };
        let att = -1.80 + (-0.45 - (-1.80)) * frac;
        for v in &mut out.spec64[j] {
            *v = (*v + att).max(-12.0);
        }
        repack_lcod_spec64(&mut out.lcod_rows[j], &out.spec64[j]);
    }
    out
}

fn force_row_unvoiced(row: &mut [u8]) {
    if row.len() >= 98 {
        row[0] = 0;
        row[85..89].copy_from_slice(&0.999f32.to_le_bytes());
        row[89..93].copy_from_slice(&1.000f32.to_le_bytes());
        for k in 0..5 {
            row[93 + k] = 255;
        }
    }
}

fn taper_clip_to_br(clip: &PhoneClip, unvoiced_only: bool) -> PhoneClip {
    let mut out = clip.clone();
    if unvoiced_only {
        for row in &mut out.lcod_rows {
            force_row_unvoiced(row);
        }
    }
    let n = out.spec64.len();
    let k = n.min(4);
    for j in 0..k {
        let fi = n - k + j;
        let frac = if k > 1 { j as f32 / (k - 1) as f32 } else { 1.0 };
        let att = -0.60 + (-4.50 - (-0.60)) * frac;
        for v in &mut out.spec64[fi] {
            *v = (*v + att).max(-12.0);
        }
        repack_lcod_spec64(&mut out.lcod_rows[fi], &out.spec64[fi]);
    }
    if let Some(last) = out.lcod_rows.last_mut() {
        if !last.is_empty() {
            last[0] = 0;
        }
    }
    out
}

fn taper_clip_from_br(clip: &PhoneClip, unvoiced_only: bool) -> PhoneClip {
    let mut out = clip.clone();
    if unvoiced_only {
        for row in &mut out.lcod_rows {
            force_row_unvoiced(row);
        }
    }
    let k = out.spec64.len().min(3);
    for j in 0..k {
        let frac = if k > 1 { j as f32 / (k - 1) as f32 } else { 0.0 };
        let att = -3.50 + (-0.50 - (-3.50)) * frac;
        for v in &mut out.spec64[j] {
            *v = (*v + att).max(-12.0);
        }
        repack_lcod_spec64(&mut out.lcod_rows[j], &out.spec64[j]);
    }
    out
}

fn make_spliced_cl_br_unit(
    segments: &[(&str, &PhoneClip)],
    tables: &CoderTables,
    group_f0_hz: f32,
) -> PackedUnit {
    let f_val = group_f0_hz.clamp(80.0, 1200.0);
    let mut phonemes: Vec<String> = Vec::with_capacity(segments.len());
    let mut boundaries: Vec<f64> = Vec::with_capacity(segments.len() + 1);
    boundaries.push(0.0);
    let mut lcod_items: Vec<Vec<u8>> = Vec::new();
    let mut spec64_all: Vec<Vec<f32>> = Vec::new();

    for &(ph, clip) in segments {
        phonemes.push(ph.to_string());
        lcod_items.extend(clip.lcod_rows.iter().cloned());
        spec64_all.extend(clip.spec64.iter().cloned());
        boundaries.push(lcod_items.len() as f64 * HOP_SEC);
    }
    let n_frames = lcod_items.len();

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

    let (txt, txtp) = build_txt_and_txtp(&phonemes, &boundaries, &[]);
    let diphones: Vec<(String, String)> = phonemes.windows(2).map(|w| (w[0].clone(), w[1].clone())).collect();
    PackedUnit {
        txt,
        txtp,
        thumb_desc,
        thumb_items,
        lcod_desc,
        lcod_items,
        llsm_desc: Vec::new(),
        llsm_items: Vec::new(),
        median_f0: f_val,
        n_frames,
        diphones,
        extracted_clips: Vec::new(),
        train_data: None,
        f0_track: None,
    }
}

fn build_txt_and_txtp(phonemes: &[String], boundaries: &[f64], x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    // Merge only consecutive silence labels (never identical vowels) + set flag=0 on trailing silence after unvoiced consonant
    let mut segs: Vec<(f64, u8, String)> = Vec::with_capacity(phonemes.len());
    for (i, ph) in phonemes.iter().enumerate() {
        let ep = boundaries[i + 1];
        if let Some(last) = segs.last_mut() {
            if last.2 == *ph && is_silence(ph) {
                last.0 = ep;
                continue;
            }
        }
        segs.push((ep, 1u8, ph.clone()));
    }
    // Keep flag=1 on all segments so English/multilingual coda releases (t->sil, k->sil, p->sil, s->sil)
    // and br->sil diphones remain selectable by SynthV Studio instead of triggering C->vowel fallbacks.

    let mut txt = Vec::new();
    txt.extend_from_slice(&0x0000_FCFCu32.to_le_bytes());
    txt.extend_from_slice(&(segs.len() as u32).to_le_bytes());
    for (ep, fl, ph) in &segs {
        let pb = ph.as_bytes();
        txt.extend_from_slice(&ep.to_le_bytes());
        txt.push(*fl);
        txt.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        txt.extend_from_slice(pb);
    }

    // Acoustic stop/plosive burst-onset .txtp alignment (matching Python build_acoustic_txtp_from_wav)
    let mut eps: Vec<f64> = segs.iter().map(|s| s.0).collect();
    let x_hp: Vec<f32> = if x.len() >= 64 {
        let mut hp = vec![0.0f32; x.len()];
        hp[0] = x[0];
        for i in 1..x.len() {
            hp[i] = x[i] - 0.92 * x[i - 1];
        }
        hp
    } else {
        Vec::new()
    };
    let win_n = ((0.004 * SAMPLE_RATE as f64).round() as usize).max(16);
    let half_w = win_n / 2;

    for i in 1..segs.len() {
        let lb = segs[i].2.as_str();
        let is_stop = matches!(
            lb,
            "k" | "ky" | "kw" | "kwh" | "t" | "ty" | "p" | "py" | "b" | "by" | "d" | "dy" | "g" | "gy" | "gw"
            | "ch" | "ts" | "j" | "tr" | "dr" | "dx" | "dz" | "jh" | "cl" | "q" | "ph" | "kh" | "tsh"
            | "pf" | "tS" | "dZ" | "tSw" | "dZw" | "p_t" | "t_t" | "k_t"
            | "ts\\" | "ts\\h" | "ts\\_h" | "ts`" | "ts`h" | "dz\\" | ":p_}" | ":t_}" | ":k_}" | "?"
        );
        if !is_stop {
            continue;
        }
        let prev_ep = segs[i - 1].0;
        let cur_ep = segs[i].0;
        let dur = cur_ep - prev_ep;
        if dur <= 0.004 {
            continue;
        }
        if lb == "cl" || x_hp.is_empty() {
            eps[i - 1] = prev_ep + 0.50 * dur;
            continue;
        }
        let s0 = ((prev_ep * SAMPLE_RATE as f64).round() as isize).clamp(0, x_hp.len() as isize) as usize;
        let s1 = ((cur_ep * SAMPLE_RATE as f64).round() as isize).clamp(0, x_hp.len() as isize) as usize;
        let slen = s1.saturating_sub(s0);
        if slen < win_n + 4 {
            eps[i - 1] = prev_ep + 0.50 * dur;
            continue;
        }
        let mut psum = vec![0.0f64; slen + 1];
        for j in 0..slen {
            let v = x_hp[s0 + j] as f64;
            psum[j + 1] = psum[j] + v * v;
        }
        let mut seg_e = vec![0.0f64; slen];
        for j in 0..slen {
            let a = j.saturating_sub(half_w);
            let b = (j + half_w + 1).min(slen);
            seg_e[j] = (psum[b] - psum[a]) / (b - a).max(1) as f64;
        }
        // Skip initial 25% of stop segment when locating release peak so preceding-vowel bleed cannot hijack burst onset
        let search_start = if slen >= win_n * 4 { (slen / 4).max(win_n) } else { 0 };
        let mut mx = 0.0f64;
        let mut pk_idx = search_start;
        for j in search_start..slen {
            if seg_e[j] > mx {
                mx = seg_e[j];
                pk_idx = j;
            }
        }
        if mx <= 1e-8 {
            eps[i - 1] = prev_ep + 0.50 * dur;
            continue;
        }
        let thresh = 0.20 * mx;
        let mut onset_idx = pk_idx;
        while onset_idx > 0 && seg_e[onset_idx] > thresh {
            onset_idx -= 1;
        }
        let min_frac = (0.005 / dur).min(0.40);
        let max_frac = (1.0 - (0.008 / dur).min(0.45)).max(min_frac + 0.05);
        let frac = (onset_idx as f64 / slen as f64).clamp(min_frac, max_frac);
        eps[i - 1] = prev_ep + frac * dur;
    }

    let mut txtp = Vec::new();
    txtp.extend_from_slice(&0x0000_FCFCu32.to_le_bytes());
    txtp.extend_from_slice(&(segs.len() as u32).to_le_bytes());
    let mut prev_t = 0.0f64;
    for (idx, (_, fl, ph)) in segs.iter().enumerate() {
        let ep_c = eps[idx].max(prev_t);
        prev_t = ep_c;
        let pb = ph.as_bytes();
        txtp.extend_from_slice(&ep_c.to_le_bytes());
        txtp.push(*fl);
        txtp.extend_from_slice(&(pb.len() as u16).to_le_bytes());
        txtp.extend_from_slice(pb);
    }
    (txt, txtp)
}

fn refine_f0_harmonic_continuity(f0: &mut [f32], v_mask: &[bool]) {
    let n = f0.len();
    if n < 5 {
        return;
    }
    let mut voiced_vals: Vec<f32> = f0.iter().zip(v_mask.iter()).filter(|&(&f, &v)| v && f > 65.0).map(|(&f, _)| f).collect();
    if voiced_vals.len() < 5 {
        return;
    }
    voiced_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = voiced_vals[voiced_vals.len() / 2];

    for i in 0..n {
        if v_mask[i] && f0[i] > 65.0 {
            if f0[i] > med * 1.75 && f0[i] * 0.5 >= 65.0 {
                f0[i] *= 0.5;
            } else if f0[i] < med * 0.58 && f0[i] * 2.0 <= 1200.0 {
                f0[i] *= 2.0;
            }
        }
    }
    let orig = f0.to_vec();
    for i in 2..(n - 2) {
        if v_mask[i] && orig[i] > 65.0 {
            let mut w: Vec<f32> = (i - 2..=i + 2)
                .filter(|&k| v_mask[k] && orig[k] > 65.0)
                .map(|k| orig[k])
                .collect();
            if w.len() >= 3 {
                w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                f0[i] = w[w.len() / 2];
            }
        }
    }
}

fn analyze_and_pack_unit(
    smp: &AnnotatedSample,
    voiced_map: &HashMap<String, bool>,
    tables: &CoderTables,
    expected_f0_hz: Option<f64>,
    target_dbfs: f64,
    pitch_mode: PitchEstimatorMode,
    neural_align: bool,
    reg_comp_db: f64,
    store_llsm: bool,
) -> Result<PackedUnit, String> {
    let raw_x = load_wav_mono_44k(&smp.wav_path)?;
    // Trim excessive leading/trailing silence (>0.20s) while shifting boundaries cleanly
    let mut trim_start = 0.0_f64;
    let mut trim_end = raw_x.len() as f64 / SAMPLE_RATE as f64;
    if let (Some(first_ns), Some(last_ns)) = (
        smp.phonemes.iter().position(|p| !is_silence(p)),
        smp.phonemes.iter().rposition(|p| !is_silence(p)),
    ) {
        if last_ns + 1 < smp.boundaries.len() {
            let lead = (smp.boundaries[first_ns] - 0.18).max(0.0);
            let trail = (smp.boundaries[last_ns + 1] + 0.18).min(trim_end);
            if trail > lead + 0.10 && (lead > 0.25 || trim_end - trail > 0.25) {
                trim_start = lead;
                trim_end = trail;
            }
        }
    }
    let s0_trim = ((trim_start * SAMPLE_RATE as f64).round() as usize).min(raw_x.len());
    let s1_trim = ((trim_end * SAMPLE_RATE as f64).round() as usize).min(raw_x.len()).max((s0_trim + 1).min(raw_x.len()));
    let mut x = raw_x[s0_trim..s1_trim].to_vec();
    let trimmed_dur = x.len() as f64 / SAMPLE_RATE as f64;
    let mut adj_bounds: Vec<f64> = smp
        .boundaries
        .iter()
        .map(|&t| (t - trim_start).clamp(0.0, trimmed_dur))
        .collect();
    if let Some(first_b) = adj_bounds.first_mut() { *first_b = 0.0; }
    if let Some(last_b) = adj_bounds.last_mut() { *last_b = trimmed_dur; }
    let mut adj_smp = smp.clone();
    adj_smp.boundaries = adj_bounds;
    let smp = &adj_smp;
    let n_frames = ((x.len() + HOP_SAMPLES - 1) / HOP_SAMPLES).max(1);
    let mut v_mask = vec![false; n_frames];
    let mut sil_mask = vec![false; n_frames];
    let mut h_mask = vec![false; n_frames];
    let is_vob_ph = |p: &str| {
        matches!(p, "b" | "d" | "g" | "z" | "j" | "v" | "by" | "dy" | "gy" | "gw" | "dz" | "jh" | "dh" | "zh" | "dr")
    };
    let n_segs = smp.phonemes.len();
    for (i, ph) in smp.phonemes.iter().enumerate() {
        let fa = ((smp.boundaries[i] / HOP_SEC).round() as usize).min(n_frames);
        let fb = ((smp.boundaries[i + 1] / HOP_SEC).round() as usize).min(n_frames);
        if fb <= fa {
            continue;
        }
        let is_sil_only = is_silence(ph);
        let is_s = is_sil_only || ph == "cl";
        let is_v = is_phone_voiced(ph, voiced_map);
        if is_s {
            // Keep 7-frame (35ms) buffer around sil/phone boundaries when neural_align is active so
            // genuine speech onsets/offsets aren't nuked to -100 dB before boundary snapping!
            let guard_f = if neural_align && is_sil_only { 3 } else { 2 };
            let sil_start = if is_sil_only && i > 0 {
                (fa + guard_f).min(fb)
            } else {
                fa
            };
            let sil_end = if is_sil_only && i + 1 < n_segs {
                fb.saturating_sub(guard_f).max(sil_start)
            } else {
                fb
            };
            for fi in sil_start..sil_end {
                sil_mask[fi] = true;
            }
        } else if is_vob_ph(ph.as_str()) || is_v {
            // Keep voiced obstruents (b/d/g/z/j/v) naturally voiced (matching official official R2 STD 95.2% voiced vob);
            // let real F0 detection + BAP5 express mixed voicing & frication instead of forcing unvoiced hiss.
            for fi in fa..fb {
                v_mask[fi] = true;
            }
        }
        if ph == "h" || ph == "hy" || ph == "hh" {
            for fi in fa..fb {
                h_mask[fi] = true;
            }
        }
    }

    // Pre-STFT ~200 Hz high-pass auto-gain + 50% sustained-vowel dynamic leveling (matching Python L498-531)
    if x.len() >= HOP_SAMPLES * 2 {
        let mut xhp = vec![0.0f32; x.len()];
        xhp[0] = x[0];
        for i in 1..x.len() {
            xhp[i] = x[i] - 0.97 * x[i - 1];
        }
        let v_frm: Vec<usize> = (0..n_frames)
            .filter(|&fi| v_mask[fi] && (fi + 1) * HOP_SAMPLES <= x.len())
            .collect();
        if v_frm.len() >= 2 {
            let mut frm_rms: Vec<f32> = v_frm
                .iter()
                .map(|&fi| {
                    let s0 = fi * HOP_SAMPLES;
                    let e: f32 = xhp[s0..s0 + HOP_SAMPLES].iter().map(|&v| v * v).sum::<f32>() / HOP_SAMPLES as f32;
                    e.sqrt()
                })
                .collect();
            frm_rms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let top_k = &frm_rms[frm_rms.len() / 2..];
            let act_rms = if !top_k.is_empty() { top_k[top_k.len() / 2] } else { frm_rms[frm_rms.len() / 2] };
            let has_any_vowel = smp.phonemes.iter().any(|p| is_vowel(p));
            if act_rms > 1e-5 {
                let pre_gain = if has_any_vowel {
                    (0.10 / act_rms).clamp(0.03, 64.0)
                } else {
                    (0.032 / act_rms).clamp(0.03, 2.0)
                };
                for s in &mut x {
                    *s *= pre_gain;
                }
                if v_frm.len() >= 12 {
                    let all_f = x.len() / HOP_SAMPLES;
                    let mut raw_fe = vec![0.0f32; all_f];
                    for fi in 0..all_f {
                        let s0 = fi * HOP_SAMPLES;
                        let e: f32 = x[s0..s0 + HOP_SAMPLES].iter().map(|&v| v * v).sum::<f32>() / HOP_SAMPLES as f32;
                        raw_fe[fi] = e.sqrt();
                    }
                    let mut env = vec![0.0f32; all_f];
                    for fi in 0..all_f {
                        let mut acc = 0.0f32;
                        for d in -7isize..=7isize {
                            let j = (fi as isize + d).clamp(0, all_f as isize - 1) as usize;
                            acc += raw_fe[j];
                        }
                        env[fi] = acc / 15.0;
                    }
                    let mut v_envs: Vec<f32> = v_frm.iter().filter(|&&fi| fi < all_f).map(|&fi| env[fi]).collect();
                    v_envs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let v_env_med = if !v_envs.is_empty() { v_envs[v_envs.len() / 2] } else { 0.0 };
                    if v_env_med > 1e-4 {
                        let mut fgain = vec![1.0f32; all_f];
                        let mut any_trim = false;
                        for fi in 0..all_f {
                            if v_mask[fi] && env[fi] > v_env_med * 0.35 {
                                let ratio = (v_env_med / env[fi].max(1e-6)).sqrt();
                                fgain[fi] = ratio.clamp(0.50, 1.78);
                                any_trim = true;
                            }
                        }
                        if any_trim {
                            let mut fg_sm = vec![1.0f32; all_f];
                            for fi in 0..all_f {
                                let mut acc = 0.0f32;
                                for d in -5isize..=5isize {
                                    let j = (fi as isize + d).clamp(0, all_f as isize - 1) as usize;
                                    acc += fgain[j];
                                }
                                fg_sm[fi] = acc / 11.0;
                            }
                            for (si, s) in x.iter_mut().enumerate() {
                                let pos = (si as f32 / HOP_SAMPLES as f32 - 0.5).clamp(0.0, (all_f - 1) as f32);
                                let f0i = (pos.floor() as usize).min(all_f - 1);
                                let f1i = (f0i + 1).min(all_f - 1);
                                let frac = pos - f0i as f32;
                                *s *= fg_sm[f0i] * (1.0 - frac) + fg_sm[f1i] * frac;
                            }
                        }
                    }
                }
            }
        }
    }

    let (f0_min, f0_max) = match expected_f0_hz {
        Some(ef) if (65.0..=1050.0).contains(&ef) => ((ef * 0.65).max(65.0), (ef * 1.55).min(1050.0)),
        _ => (65.0, 1050.0),
    };
    let f0 = if pitch_mode == PitchEstimatorMode::SwiftF0Onnx {
        match crate::swiftf0::estimate_f0_swiftf0(&x, n_frames, &v_mask, f0_min, f0_max) {
            Ok(mut s_f0) => {
                refine_f0_harmonic_continuity(&mut s_f0, &v_mask);
                s_f0
            }
            Err(_) => {
                let mut fb = estimate_f0_yin(&x, n_frames, &v_mask, f0_min, f0_max);
                refine_f0_harmonic_continuity(&mut fb, &v_mask);
                fb
            }
        }
    } else {
        let mut y = estimate_f0_yin(&x, n_frames, &v_mask, f0_min, f0_max);
        if pitch_mode == PitchEstimatorMode::HarmonicRefined {
            refine_f0_harmonic_continuity(&mut y, &v_mask);
        }
        y
    };
    let mut f0 = f0;
    // Bridge 1-2 frame (<=10ms) isolated pitch dropouts inside non-obstruent voiced segments
    let mut is_vob_frame = vec![false; n_frames];
    for (i, ph) in smp.phonemes.iter().enumerate() {
        if is_vob_ph(ph.as_str()) {
            let fa = ((smp.boundaries[i] / HOP_SEC).round() as usize).min(n_frames);
            let fb = ((smp.boundaries[i + 1] / HOP_SEC).round() as usize).min(n_frames);
            for fi in fa..fb {
                is_vob_frame[fi] = true;
            }
        }
    }
    for fi in 1..n_frames.saturating_sub(1) {
        if v_mask[fi] && !is_vob_frame[fi] && f0[fi] <= 65.0 {
            if f0[fi - 1] > 65.0 && f0[fi + 1] > 65.0 {
                f0[fi] = 0.5 * (f0[fi - 1] + f0[fi + 1]);
            } else if fi + 2 < n_frames && f0[fi - 1] > 65.0 && f0[fi + 1] <= 65.0 && f0[fi + 2] > 65.0 && v_mask[fi + 1] && !is_vob_frame[fi + 1] {
                f0[fi] = f0[fi - 1] * (2.0 / 3.0) + f0[fi + 2] * (1.0 / 3.0);
                f0[fi + 1] = f0[fi - 1] * (1.0 / 3.0) + f0[fi + 2] * (2.0 / 3.0);
            }
        }
    }
    let mut pos_f0: Vec<f32> = Vec::new();
    for fi in 0..n_frames {
        if v_mask[fi] && f0[fi] > 65.0 {
            // For voiced obstruents (b/d/g/z/j/v), do not force v_mask=true on unvoiced high-freq burst frames
            let mut keep_v = true;
            if is_vob_frame[fi] {
                let s0 = fi * HOP_SAMPLES;
                let s1 = (s0 + HOP_SAMPLES).min(x.len());
                if s1 > s0 + 8 {
                    let mut e_tot = 0.0f32;
                    let mut e_hf = 0.0f32;
                    for k in (s0 + 1)..s1 {
                        e_tot += x[k] * x[k];
                        let d = x[k] - x[k - 1];
                        e_hf += d * d;
                    }
                    if e_tot > 1e-10 && (e_hf / e_tot) > 1.25 {
                        keep_v = false;
                    }
                }
            }
            if keep_v {
                pos_f0.push(f0[fi]);
            } else {
                v_mask[fi] = false;
            }
        } else {
            // CRITICAL (matching Python L538): never mark unvoiced/closure frames with f0==0 as voiced!
            v_mask[fi] = false;
        }
    }
    pos_f0.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_f0 = if pos_f0.is_empty() { 220.0 } else { pos_f0[pos_f0.len() / 2] };
    // Fill unvoiced frames with last valid F0 / med_f0 (NEVER 50 Hz bass mud!)
    let mut last_v = med_f0;
    for fi in 0..n_frames {
        if v_mask[fi] {
            last_v = f0[fi];
        } else {
            f0[fi] = last_v;
        }
    }

    // STFT + CheapTrick-smoothed 64-dim Mel-DCT + 5-band SFM bap5
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let ifft = planner.plan_fft_inverse(N_FFT);
    let fft_bap = planner.plan_fft_forward(N_FFT * 2);
    let mut cep_buf = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
    let mut buf_bap = vec![Complex::new(0.0f32, 0.0f32); N_FFT * 2];
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
        .collect();
    let win_e: f32 = win.iter().map(|w| w * w).sum::<f32>().max(1.0);

    let sil_floor_np: f32 = 0.5 * (1e-10f32).ln(); // -11.5129 Np (-100 dB, matching Python)
    let mut spec64_all = vec![vec![sil_floor_np; 64]; n_frames];
    let mut raw_log_spec1025: Vec<[f32; 1025]> = if store_llsm { vec![[-14.0f32; 1025]; n_frames] } else { Vec::new() };
    let mut raw_spec64_pre: Vec<Vec<f32>> = if store_llsm { vec![vec![sil_floor_np; 64]; n_frames] } else { Vec::new() };
    let mut bap5_all = vec![[1.0f32; 5]; n_frames];
    let mut rd_all = vec![0.80f32; n_frames];
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
    let bap_floor = [0.010f32, 0.08, 0.35, 0.68, 0.82];
    let bap_ceil = [0.65f32, 0.88, 0.96, 0.98, 0.99];

    let mut hrms_dbs = Vec::new();
    let mut hrms_np_all = vec![-12.0f32; n_frames];
    let mut u_class = vec![0u8; n_frames];
    let mut stab_exclude = vec![false; n_frames];
    for (si, ph) in smp.phonemes.iter().enumerate() {
        let fa = ((smp.boundaries[si] / HOP_SEC).round() as usize).min(n_frames);
        let fb = ((smp.boundaries[si + 1] / HOP_SEC).round() as usize).min(n_frames);
        let p = ph.as_str();
        let uc: u8 = match p {
            "p" | "t" | "k" | "ch" | "ts" | "tr" | "py" | "ty" | "ky" | "kw" | "q"
            | "ph" | "kh" | "tsh" | "ts\\" | "ts\\h" | "ts`" | "ts`h" => 1,
            "f" | "fy" | "th" | "C" | "x" => 2,
            "s" | "sh" | "s\\" | "s`" | "s_t" => 3,
            "br" => 4,
            _ => 0,
        };
        let is_vob = matches!(
            p,
            "b" | "d" | "g" | "z" | "j" | "v" | "by" | "dy" | "gy" | "gw" | "dz" | "jh" | "dh" | "zh" | "dr"
            | "m" | "n" | "my" | "ny" | "ng" | "N" | "J" | "r" | "ry" | "l" | "w" | "y" | "rr" | "ll" | "dx"
        );
        let nxt_sil = si + 1 < smp.phonemes.len() && is_silence(&smp.phonemes[si + 1]);
        let taper_start = if nxt_sil && is_vowel(p) && fb > fa {
            let tn = ((0.015f64 / HOP_SEC).round() as usize).max(1).min(fb - fa);
            fb - tn
        } else {
            fb
        };
        let bnd_ex = si > 0 && si + 1 <= smp.phonemes.len();
        for fi in fa..fb {
            if uc > 0 { u_class[fi] = uc; }
            let near_bnd = bnd_ex && (fi < fa + 2 || fi + 2 >= fb);
            if is_vob || fi >= taper_start || near_bnd { stab_exclude[fi] = true; }
        }
    }
    let df = SAMPLE_RATE as f64 / N_FFT as f64;
    // Pitch-adaptive 3.0 * T0 Hann window for voiced spectral envelope (matches Python L575: prevents 3-6 kHz FM smearing)
    let mut win_len_v = ((3.0 * SAMPLE_RATE as f64 / (med_f0 as f64).max(75.0)).round() as usize).clamp(256, 1536);
    if win_len_v % 2 != 0 {
        win_len_v += 1;
    }
    let hw_v = win_len_v / 2;
    let win_v: Vec<f32> = (0..win_len_v)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (win_len_v - 1) as f32).cos())
        .collect();
    let win_v_e: f32 = win_v.iter().map(|w| w * w).sum::<f32>().max(1e-6);
    let mut buf_v = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
    // Short 512-sample (11.6 ms) Hann window for unvoiced consonants (4x sharper plosive/fricative transients)
    let win_len_u: usize = 512;
    let hw_u: usize = win_len_u / 2;
    let win_u: Vec<f32> = (0..win_len_u)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (win_len_u - 1) as f32).cos())
        .collect();
    let win_u_e: f32 = win_u.iter().map(|w| w * w).sum::<f32>().max(1e-6);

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

        // Smooth PSD by f0 width for voiced frames using pitch-adaptive 3.0 * T0 window
        let mut sm = pwr.clone();
        if !v_mask[fi] {
            // Short 11.6 ms (512-sample) zero-padded FFT for crisp plosive/fricative consonant attacks
            for b in &mut buf_v {
                *b = Complex::new(0.0, 0.0);
            }
            for i in 0..win_len_u {
                let idx = center as isize + i as isize - hw_u as isize;
                let s = if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 };
                buf_v[i] = Complex::new(s * win_u[i], 0.0);
            }
            fft.process(&mut buf_v);
            let mut pwr_u = vec![1e-12f32; 1025];
            for i in 0..1025 {
                pwr_u[i] = (buf_v[i].norm_sqr() / win_u_e).max(1e-12);
            }
            sm[0] = pwr_u[0];
            sm[1024] = pwr_u[1024];
            for i in 1..1024 {
                sm[i] = ((pwr_u[i - 1] + pwr_u[i] + pwr_u[i + 1]) / 3.0).max(1e-12);
            }
        }
        if v_mask[fi] {
            for b in &mut buf_v {
                *b = Complex::new(0.0, 0.0);
            }
            for i in 0..win_len_v {
                let idx = center as isize + i as isize - hw_v as isize;
                let s = if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 };
                buf_v[i] = Complex::new(s * win_v[i], 0.0);
            }
            fft.process(&mut buf_v);
            let mut pwr_v = vec![1e-12f32; 1025];
            for i in 0..1025 {
                pwr_v[i] = (buf_v[i].norm_sqr() / win_v_e).max(1e-12);
            }
            let f = f0[fi].max(65.0) as f64;
            let hw = ((f / df) * 0.5).round().max(1.0) as usize;
            let mut cs = vec![0.0f64; 1026];
            for i in 0..1025 {
                cs[i + 1] = cs[i] + pwr_v[i] as f64;
            }
            for i in 0usize..1025 {
                let a = i.saturating_sub(hw);
                let b = (i + hw + 1).min(1025);
                sm[i] = ((cs[b] - cs[a]) / (b - a) as f64).max(1e-12) as f32;
            }
            // Fill sub-F0 bins (0..f0) with H1 envelope level (matching Python L602 for warm fundamental support)
            let f0_b = ((f / df).round() as usize).clamp(1, 1024);
            let h1_lvl = sm[f0_b];
            for i in 0..f0_b {
                sm[i] = h1_lvl.max(1e-12);
            }
            // Stage 2: Per-frame WORLD CheapTrick quefrency lifter (q0=1.18, q1=-0.09, q*f0 < 0.75)
            // Removes source-pitch harmonic comb ripples so pitch-shifted notes never sound metallic/buzzy!
            for i in 0..1025 {
                let lp = sm[i].max(1e-12).ln().max(-20.0);
                cep_buf[i] = Complex::new(lp, 0.0);
            }
            for i in 1..1024 {
                cep_buf[N_FFT - i] = cep_buf[i];
            }
            ifft.process(&mut cep_buf);
            let inv_n = 1.0f32 / N_FFT as f32;
            let f0_lift = (f as f32).max(85.0);
            for q in 0..1025 {
                let q_arg = f0_lift * (q as f32 / SAMPLE_RATE as f32);
                let w = if q_arg < 0.75 {
                    let sinc = if q_arg.abs() < 1e-6 {
                        1.0f32
                    } else {
                        let x_pi = std::f32::consts::PI * q_arg;
                        x_pi.sin() / x_pi
                    };
                    sinc * (1.18 - 0.18 * (2.0 * std::f32::consts::PI * q_arg).cos())
                } else {
                    0.0f32
                };
                let v = cep_buf[q].re * inv_n * w;
                cep_buf[q] = Complex::new(v, 0.0);
                if q > 0 && q < 1024 {
                    cep_buf[N_FFT - q] = Complex::new(v, 0.0);
                }
            }
            fft.process(&mut cep_buf);
            for i in 0..1025 {
                sm[i] = cep_buf[i].re.clamp(-22.0, 10.0).exp();
            }
            // 5-band Peak-Locked Harmonic-Valley Aperiodicity (BAP5, 4096-pt zero-padded FFT):
            // Tracks each harmonic's local peak and samples the true inter-harmonic valley (+0.5*f0),
            // preventing low-F0 (A2/C3) mainlobe leakage & high-harmonic comb drift from inflating BAP5 to 0.50!
            for i in 0..N_FFT {
                let idx = center as isize + i as isize - half as isize;
                let s = if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 };
                buf_bap[i] = Complex::new(s * win[i], 0.0);
            }
            for i in N_FFT..(N_FFT * 2) {
                buf_bap[i] = Complex::new(0.0, 0.0);
            }
            fft_bap.process(&mut buf_bap);
            let n_bap_bins = N_FFT + 1;
            let df_bap = SAMPLE_RATE as f64 / (N_FFT * 2) as f64;
            let mut lp_bap = vec![0.0f64; n_bap_bins];
            for k in 0..n_bap_bins {
                lp_bap[k] = ((buf_bap[k].norm_sqr() / win_e) as f64).max(1e-20).ln();
            }
            let bap_edges_hz: [(f64, f64); 5] = [
                (100.0, 4400.0),
                (4400.0, 8800.0),
                (8800.0, 13200.0),
                (13200.0, 17600.0),
                (17600.0, 22000.0),
            ];
            let f0_bap = f.max(65.0);
            let half_step = ((0.5 * f0_bap / df_bap).round() as usize).max(2);
            let search_hw = (half_step / 2).clamp(1, 3);
            let mut diffs = Vec::with_capacity(64);
            for (b, &(f_lo, f_hi)) in bap_edges_hz.iter().enumerate() {
                diffs.clear();
                let m_lo = (f_lo / f0_bap).ceil().max(1.0) as usize;
                let m_hi = (f_hi / f0_bap).floor() as usize;
                for m in m_lo..m_hi {
                    let k0 = ((m as f64) * f0_bap / df_bap).round() as usize;
                    if k0 < search_hw + 1 || k0 + half_step + 1 >= n_bap_bins {
                        continue;
                    }
                    let mut k_pk = k0 - search_hw;
                    let mut best_v = lp_bap[k_pk];
                    for k in (k0 - search_hw + 1)..=(k0 + search_hw) {
                        if lp_bap[k] > best_v {
                            best_v = lp_bap[k];
                            k_pk = k;
                        }
                    }
                    let k_vl = k_pk + half_step;
                    if k_vl >= n_bap_bins - 1 {
                        continue;
                    }
                    let v_val = 0.5 * (lp_bap[k_vl] + lp_bap[k_vl - 1]);
                    diffs.push(v_val - best_v);
                }
                let nhr = if !diffs.is_empty() {
                    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let med_diff = diffs[diffs.len() / 2];
                    let p_ratio = med_diff.clamp(-20.0, 20.0).exp();
                    (p_ratio / (1.0 + p_ratio)).clamp(0.0, 1.0) as f32
                } else {
                    bap_floor[b]
                };
                bap5_all[fi][b] = nhr.max(bap_floor[b]).min(bap_ceil[b]);
            }
            let low_e: f32 = sm[10..48].iter().sum::<f32>() / 38.0 + 1e-18;
            let mid_e: f32 = sm[70..186].iter().sum::<f32>() / 116.0 + 1e-18;
            let tilt_db = 10.0 * (low_e / mid_e).log10();
            // Universal acoustic glottal Rd spanning modal/power (~0.4), clear (~0.75), normal (~1.0), nasal (~1.6), & whisper (~1.9-2.4)
            let breathy_rd = (bap5_all[fi][0] - 0.03).max(0.0) * 2.20;
            rd_all[fi] = (0.32 + 0.024 * tilt_db.clamp(0.0, 24.0) + breathy_rd).clamp(0.30, 2.50);
        }

        // Project 0.5 * ln(sm) onto 64 Mel bins (and retain true 1025-bin log spectrum for Full LLSM)
        let mut sp = vec![0.0f32; 64];
        for i in 0..1025 {
            let lv = (0.5 * sm[i].max(1e-30).ln()).max(-20.0);
            if store_llsm {
                raw_log_spec1025[fi][i] = lv;
            }
            let row = &tables.proj_spec64[i * 64..(i + 1) * 64];
            for k in 0..64 {
                let w = row[k];
                if w != 0.0 {
                    sp[k] += lv * w;
                }
            }
        }
        if store_llsm {
            raw_spec64_pre[fi] = sp.clone();
        }
        spec64_all[fi] = sp;
    }

    // Phoneme-boundary-preserving interior temporal smoothing (3-frame + 7-frame Gaussian)
    // matching Python 11-bank official R2 STD calibration (zero blur across phoneme boundaries!)
    let mut seg_id = vec![-1i32; n_frames];
    for si in 0..smp.phonemes.len() {
        let fa = ((smp.boundaries[si] / HOP_SEC).round() as isize).clamp(0, n_frames as isize) as usize;
        let fb = ((smp.boundaries[si + 1] / HOP_SEC).round() as isize).clamp(0, n_frames as isize) as usize;
        for fi in fa..fb {
            seg_id[fi] = si as i32;
        }
    }
    if n_frames >= 5 {
        let orig_sp = spec64_all.clone();
        let orig_bp = bap5_all.clone();
        let orig_rd = rd_all.clone();
        for fi in 2..(n_frames - 2) {
            if v_mask[fi - 1] && v_mask[fi] && v_mask[fi + 1]
                && seg_id[fi] >= 0
                && seg_id[fi - 2] == seg_id[fi] && seg_id[fi - 1] == seg_id[fi]
                && seg_id[fi + 1] == seg_id[fi] && seg_id[fi + 2] == seg_id[fi]
            {
                for k in 0..64 {
                    spec64_all[fi][k] = 0.25 * orig_sp[fi - 1][k] + 0.50 * orig_sp[fi][k] + 0.25 * orig_sp[fi + 1][k];
                }
                for b in 0..5 {
                    bap5_all[fi][b] = 0.25 * orig_bp[fi - 1][b] + 0.50 * orig_bp[fi][b] + 0.25 * orig_bp[fi + 1][b];
                }
                rd_all[fi] = 0.25 * orig_rd[fi - 1] + 0.50 * orig_rd[fi] + 0.25 * orig_rd[fi + 1];
            }
        }
    }
    if n_frames >= 7 {
        let orig_sp = spec64_all.clone();
        let orig_bp = bap5_all.clone();
        for fi in 3..(n_frames - 3) {
            let is_steady_v = seg_id[fi] >= 0 && {
                let p = smp.phonemes[seg_id[fi] as usize].as_str();
                matches!(
                    p,
                    "a" | "i" | "u" | "e" | "o"
                    | "aa" | "ae" | "ah" | "ao" | "ax" | "eh" | "er" | "ih" | "iy" | "uh" | "uw"
                    | "i\\" | "7" | "y" | "@`" | "E" | "A" | "O" | "M" | "V" | "6" | "9" | "2" | "I" | "U"
                )
            };
            if is_steady_v
                && seg_id[fi - 3] == seg_id[fi]
                && seg_id[fi + 3] == seg_id[fi]
                && v_mask[fi - 3] && v_mask[fi - 2] && v_mask[fi - 1]
                && v_mask[fi]
                && v_mask[fi + 1] && v_mask[fi + 2] && v_mask[fi + 3]
            {
                for k in 0..64 {
                    spec64_all[fi][k] = 0.06 * orig_sp[fi - 3][k]
                        + 0.11 * orig_sp[fi - 2][k]
                        + 0.18 * orig_sp[fi - 1][k]
                        + 0.30 * orig_sp[fi][k]
                        + 0.18 * orig_sp[fi + 1][k]
                        + 0.11 * orig_sp[fi + 2][k]
                        + 0.06 * orig_sp[fi + 3][k];
                }
                for b in 0..5 {
                    bap5_all[fi][b] = 0.06 * orig_bp[fi - 3][b]
                        + 0.11 * orig_bp[fi - 2][b]
                        + 0.18 * orig_bp[fi - 1][b]
                        + 0.30 * orig_bp[fi][b]
                        + 0.18 * orig_bp[fi + 1][b]
                        + 0.11 * orig_bp[fi + 2][b]
                        + 0.06 * orig_bp[fi + 3][b];
                }
            }
        }
    }

    // Compute exact post-smoothing harmonic RMS (matching Python L750-762)
    for fi in 0..n_frames {
        if v_mask[fi] && !sil_mask[fi] {
            let sp = &spec64_all[fi];
            let f = f0[fi].max(65.0) as f64;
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
            let hdb = 10.0 * (hpwr + 1e-18).log10();
            hrms_dbs.push(hdb);
            hrms_np_all[fi] = (hdb / 8.6858896) as f32;
        }
    }

    // Calibrate harmonic RMS to 11-bank official R2 STD parity (-17.8 dB + adaptive pitch-center comp)
    // + per-class unvoiced ceilings + bidirectional voiced harmonic-RMS stabilizer!
    if !hrms_dbs.is_empty() {
        hrms_dbs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_hdb = hrms_dbs[hrms_dbs.len() / 2];
        let cons_only_att = if smp.phonemes.iter().any(|p| is_vowel(p)) { 0.0 } else { -7.5 };
        let target_hdb = target_dbfs + reg_comp_db + cons_only_att;
        let target_hrms_np = (target_hdb / 8.6858896) as f32;
        let delta_np = ((target_hdb - med_hdb).clamp(-36.0, 36.0) / 8.6858896) as f32;
        let u_delta = (delta_np * 0.70 - 0.15).clamp(-2.5, 2.0);

        for fi in 0..n_frames {
            if sil_mask[fi] {
                continue;
            }
            if v_mask[fi] {
                for v in &mut spec64_all[fi] {
                    *v += delta_np;
                }
                hrms_np_all[fi] += delta_np;
            } else {
                for v in &mut spec64_all[fi] {
                    *v += u_delta;
                }
                if h_mask[fi] {
                    // Keep aspirate h/hy/hh naturally airy without burying articulation
                    for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                        *v += -0.20 - 0.30 * (k as f32 / 63.0);
                    }
                }
                let u_mean: f32 = spec64_all[fi].iter().sum::<f32>() / 64.0;
                match u_class[fi] {
                    1 => {
                        // Plosives: lift actual burst frames (u_mean > -6.5 Np) to crisp Renri-parity attack
                        if u_mean > -6.50 {
                            let lift = (-3.70 - u_mean).clamp(0.0, 0.85);
                            for v in &mut spec64_all[fi] { *v += lift; }
                        }
                    }
                    2 => {
                        // Soft fricatives (f, th, h, C, x): crisp ceiling -4.05 Np + light HF polish
                        let cut = (-4.05 - u_mean).clamp(-1.20, 0.0);
                        for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                            *v += cut - 0.25 * (k as f32 / 63.0);
                        }
                    }
                    3 => {
                        // Sibilants (s, sh): crisp Renri-parity ceiling -3.65 Np + light HF polish
                        let cut = (-3.65 - u_mean).clamp(-1.20, 0.0);
                        for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                            *v += cut - 0.15 * (k as f32 / 63.0);
                        }
                    }
                    4 => {
                        // Breath (br): keep soft natural breath contour below -5.80 Np + warm HF rolloff
                        let cut = (-5.80 - u_mean).clamp(-3.50, 0.0);
                        for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                            *v += cut - 0.65 * (k as f32 / 63.0);
                        }
                    }
                    _ => {}
                }
                // Soft unvoiced knee (-3.05 Np, matching official Renri max=-3.06 Np)
                let u_mean2: f32 = spec64_all[fi].iter().sum::<f32>() / 64.0;
                if u_mean2 > -3.05 {
                    let u_lim = -3.05 + 0.35 * ((u_mean2 + 3.05) / 0.35).tanh();
                    let u_att = u_lim - u_mean2;
                    for v in &mut spec64_all[fi] { *v += u_att; }
                }
            }
        }

        // Bidirectional voiced harmonic-RMS stabilizer (31-frame local smooth, 45% pull, 15-frame gain smooth)
        let mut h_fill = vec![target_hrms_np; n_frames];
        let mut active_v = vec![false; n_frames];
        for fi in 0..n_frames {
            if v_mask[fi] && !sil_mask[fi] && !stab_exclude[fi] {
                h_fill[fi] = hrms_np_all[fi];
                if hrms_np_all[fi] > target_hrms_np - 2.07 {
                    active_v[fi] = true;
                }
            }
        }
        let mut raw_corr = vec![0.0f32; n_frames];
        for fi in 0..n_frames {
            if active_v[fi] {
                let lo = fi.saturating_sub(15);
                let hi = (fi + 16).min(n_frames);
                let h_sm: f32 = h_fill[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
                raw_corr[fi] = ((target_hrms_np - h_sm) * 0.45).clamp(-0.48, 0.54);
            }
        }
        for fi in 0..n_frames {
            if v_mask[fi] && !sil_mask[fi] {
                let lo = fi.saturating_sub(7);
                let hi = (fi + 8).min(n_frames);
                let c_sm: f32 = raw_corr[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
                for v in &mut spec64_all[fi] { *v += c_sm; }
                hrms_np_all[fi] += c_sm;
            }
        }
        // Final soft voiced harmonic-RMS peak ceiling + smoothed 8-22 kHz studio air restoration
        let fmt_knee = target_hrms_np + 0.10;
        let fmt_head = 0.12f32;
        let mut air_need_all = vec![0.0f32; n_frames];
        for fi in 0..n_frames {
            if v_mask[fi] && !sil_mask[fi] {
                if hrms_np_all[fi] > fmt_knee {
                    let lim = fmt_knee + fmt_head * ((hrms_np_all[fi] - fmt_knee) / fmt_head).tanh();
                    let att = lim - hrms_np_all[fi];
                    for v in &mut spec64_all[fi] { *v += att; }
                }
                let is_dark_v = seg_id[fi] >= 0 && matches!(
                    smp.phonemes[seg_id[fi] as usize].as_str(),
                    "u" | "o" | "N" | "m" | "n" | "my" | "ny" | "ng" | "uw" | "uh" | "ow" | "ao" | "w"
                );
                let v_low: f32 = spec64_all[fi][0..16].iter().sum::<f32>() / 16.0;
                let v_air: f32 = spec64_all[fi][48..64].iter().sum::<f32>() / 16.0;
                if !is_dark_v && v_air >= -8.0 {
                    air_need_all[fi] = ((v_low - 6.60) - v_air).clamp(0.0, 0.35);
                }
            }
        }
        for fi in 0..n_frames {
            if v_mask[fi] && !sil_mask[fi] {
                let lo = fi.saturating_sub(4);
                let hi = (fi + 5).min(n_frames);
                let air_sm: f32 = air_need_all[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
                if air_sm > 0.0 {
                    for k in 42..64 {
                        let w = if k < 52 { (k - 42) as f32 / 9.0 } else { 1.0 };
                        spec64_all[fi][k] += air_sm * w;
                    }
                }
            }
        }
    } else {
        // Pure-unvoiced units (e.g. standalone br/s/h/k-s): still apply -1.10 Np alignment, h_mask de-hiss, and consonant balancing (Python L790-866)
        for fi in 0..n_frames {
            if sil_mask[fi] || v_mask[fi] {
                continue;
            }
            for v in &mut spec64_all[fi] {
                *v -= 0.15;
            }
            if h_mask[fi] {
                for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                    *v += -0.20 - 0.30 * (k as f32 / 63.0);
                }
            }
            let u_mean: f32 = spec64_all[fi].iter().sum::<f32>() / 64.0;
            match u_class[fi] {
                1 => {
                    if u_mean > -6.50 {
                        let lift = (-3.70 - u_mean).clamp(0.0, 0.85);
                        for v in &mut spec64_all[fi] { *v += lift; }
                    }
                }
                2 => {
                    let cut = (-4.05 - u_mean).clamp(-1.20, 0.0);
                    for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                        *v += cut - 0.25 * (k as f32 / 63.0);
                    }
                }
                3 => {
                    let cut = (-3.65 - u_mean).clamp(-1.20, 0.0);
                    for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                        *v += cut - 0.15 * (k as f32 / 63.0);
                    }
                }
                4 => {
                    let cut = (-5.80 - u_mean).clamp(-3.50, 0.0);
                    for (k, v) in spec64_all[fi].iter_mut().enumerate() {
                        *v += cut - 0.65 * (k as f32 / 63.0);
                    }
                }
                _ => {}
            }
            let u_mean2: f32 = spec64_all[fi].iter().sum::<f32>() / 64.0;
            if u_mean2 > -3.05 {
                let u_lim = -3.05 + 0.35 * ((u_mean2 + 3.05) / 0.35).tanh();
                let u_att = u_lim - u_mean2;
                for v in &mut spec64_all[fi] { *v += u_att; }
            }
        }
    }

    // Smooth per-bin soft ceiling (-0.10 Np knee / 0.35 Np head) for heavy-parameter R2 headroom
    let bin_knee = -0.10f32;
    let bin_head = 0.35f32;
    for fi in 0..n_frames {
        if sil_mask[fi] {
            continue;
        }
        for v in &mut spec64_all[fi] {
            if *v > bin_knee {
                *v = bin_knee + bin_head * ((*v - bin_knee) / bin_head).tanh();
            }
        }
    }

    // Vowel-only 15 ms / -6.0 dB (-0.70 Np) anti-click release taper into trailing silence
    for si in 0..smp.phonemes.len() {
        let ph = smp.phonemes[si].as_str();
        let nxt_sil = si + 1 < smp.phonemes.len() && is_silence(&smp.phonemes[si + 1]);
        if nxt_sil && is_vowel(ph) {
            let f0_i = ((smp.boundaries[si] / HOP_SEC).round() as isize).clamp(0, n_frames as isize) as usize;
            let f1_i = ((smp.boundaries[si + 1] / HOP_SEC).round() as isize).clamp(0, n_frames as isize) as usize;
            let taper_n = ((0.015f64 / HOP_SEC).round() as usize).max(1).min(f1_i.saturating_sub(f0_i));
            if taper_n > 0 && f1_i > f0_i {
                let t_start = f1_i - taper_n;
                for fi in t_start..f1_i {
                    let u = (fi - t_start + 1) as f32 / taper_n as f32;
                    let dip_scale = if matches!(ph, "oy" | "ay" | "ey" | "ow" | "aw") { 0.35f32 } else { 1.0f32 };
                    let t_val = 0.5 * (1.0 - (std::f32::consts::PI * u).cos()) * dip_scale;
                    for v in &mut spec64_all[fi] {
                        *v = (*v - 0.70 * t_val).max(-12.0);
                    }
                    if v_mask[fi] {
                        for b in 0..5 {
                            if bap5_all[fi][b] < 0.65 {
                                bap5_all[fi][b] = (bap5_all[fi][b] + (0.65 - bap5_all[fi][b]) * 0.5 * t_val).min(1.0);
                            }
                        }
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

    let final_bnds = if neural_align && smp.phonemes.len() >= 2 {
        let v_f32: Vec<f32> = v_mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        crate::boundary_refiner::refine_boundaries_from_features(
            &smp.phonemes,
            &smp.boundaries,
            &v_f32,
            &spec64_all,
            &bap5_all,
            HOP_SEC,
            0.032,
            0.012,
            2,
        )
    } else {
        smp.boundaries.clone()
    };
    let mut extracted_clips: Vec<(String, PhoneClip)> = Vec::new();
    for (pi, ph) in smp.phonemes.iter().enumerate() {
        if matches!(ph.as_str(), "sil" | "pau" | "sp") {
            continue;
        }
        let f0 = ((final_bnds[pi] / HOP_SEC).round() as usize).min(n_frames);
        let f1 = ((final_bnds[pi + 1] / HOP_SEC).round() as usize).min(n_frames);
        let flen = f1.saturating_sub(f0);
        let is_v = is_vowel(ph);
        let clip_range = if is_v && flen >= 12 {
            if matches!(ph.as_str(), "ay" | "ey" | "oy" | "aw" | "ow") {
                Some((f0, f1.min(f0 + 36).min(n_frames)))
            } else {
                let mid = (f0 + f1) / 2;
                let s0 = mid.saturating_sub(10).max(f0);
                let s1 = (mid + 10).min(f1).min(n_frames);
                Some((s0, s1))
            }
        } else if !is_v && flen >= 4 {
            Some((f0, f1.min(f0 + 28).min(n_frames)))
        } else {
            None
        };
        if let Some((s0, s1)) = clip_range {
            if s1 > s0 {
                extracted_clips.push((
                    ph.clone(),
                    PhoneClip {
                        lcod_rows: lcod_items[s0..s1].to_vec(),
                        spec64: spec64_all[s0..s1].to_vec(),
                    },
                ));
            }
        }
    }

    let (llsm_desc, llsm_items) = if store_llsm {
        let mut cal_psd_1025 = vec![[1e-12f32; 1025]; n_frames];
        for fi in 0..n_frames {
            for b in 0..1025 {
                let mut coarse_cal = 0.0f32;
                let mut coarse_raw = 0.0f32;
                for k in 0..64 {
                    let w = tables.recon_spec64[k * 1025 + b];
                    if w != 0.0 {
                        coarse_cal += spec64_all[fi][k] * w;
                        coarse_raw += raw_spec64_pre[fi][k] * w;
                    }
                }
                let detail = (raw_log_spec1025[fi][b] - coarse_raw).clamp(-1.8, 1.8);
                let lv = (coarse_cal + detail).clamp(-15.0, 6.0);
                cal_psd_1025[fi][b] = (2.0 * lv).exp().max(1e-12);
            }
        }
        let mut trs_blobs: Vec<Option<Vec<u8>>> = vec![None; n_frames];
        for si in 0..smp.phonemes.len() {
            let fa = ((smp.boundaries[si] / HOP_SEC).round() as usize).min(n_frames);
            let fb = ((smp.boundaries[si + 1] / HOP_SEC).round() as usize).min(n_frames);
            if fb <= fa || u_class[fa] != 1 {
                continue;
            }
            let mut best_fi = None;
            let mut best_e = 1e-6f32;
            for fi in fa..fb {
                if v_mask[fi] || sil_mask[fi] { continue; }
                let s0 = fi * HOP_SAMPLES;
                let s1 = (s0 + HOP_SAMPLES).min(x.len());
                if s1 > s0 + 4 {
                    let e: f32 = x[s0..s1].iter().map(|&v| v * v).sum::<f32>() / (s1 - s0) as f32;
                    if e > best_e {
                        best_e = e;
                        best_fi = Some(fi);
                    }
                }
            }
            if let Some(pk_fi) = best_fi {
                let t_cnt = 529usize; // ~12 ms transient burst window at 44.1 kHz
                let half = t_cnt / 2;
                let e_thresh = (best_e * 0.05).max(1e-6);
                for fi in fa..fb {
                    if v_mask[fi] || sil_mask[fi] { continue; }
                    let s0 = fi * HOP_SAMPLES;
                    let s1 = (s0 + HOP_SAMPLES).min(x.len());
                    if s1 <= s0 + 4 { continue; }
                    let e: f32 = x[s0..s1].iter().map(|&v| v * v).sum::<f32>() / (s1 - s0) as f32;
                    if fi != pk_fi && e < e_thresh { continue; }
                    let center = fi * HOP_SAMPLES + HOP_SAMPLES / 2;
                    let mut t_slice = vec![0.0f32; t_cnt];
                    let mut t_peak = 0.0f32;
                    for i in 0..t_cnt {
                        let idx = center as isize + i as isize - half as isize;
                        if idx >= 0 && (idx as usize) < x.len() {
                            let v = x[idx as usize];
                            t_slice[i] = v;
                            t_peak = t_peak.max(v.abs());
                        }
                    }
                    if t_peak > 1e-4 {
                        let toff = -(half as f32) / SAMPLE_RATE as f32;
                        let mut blob9 = Vec::with_capacity(16 + t_cnt * 2);
                        blob9.extend_from_slice(&(t_cnt as i32).to_le_bytes());
                        blob9.extend_from_slice(&(SAMPLE_RATE as f32).to_le_bytes());
                        blob9.extend_from_slice(&toff.to_le_bytes());
                        blob9.extend_from_slice(&t_peak.to_le_bytes());
                        for &v in &t_slice {
                            let q = ((v / t_peak) * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
                            blob9.extend_from_slice(&q.to_le_bytes());
                        }
                        trs_blobs[fi] = Some(blob9);
                    }
                }
            }
        }
        build_llsm_table_from_features(&v_mask, &f0, &rd_all, &spec64_all, &bap5_all, Some(&cal_psd_1025), Some(&trs_blobs), tables, HOP_SEC as f32)
    } else {
        (Vec::new(), Vec::new())
    };

    let td_spec64: Vec<[f32; 64]> = spec64_all
        .iter()
        .map(|s| {
            let mut a = [0.0f32; 64];
            a.copy_from_slice(&s[..64]);
            a
        })
        .collect();
    let train_data = Some(UnitTrainData {
        phonemes: smp.phonemes.clone(),
        boundaries: final_bnds.clone(),
        voiced: v_mask.clone(),
        rd: rd_all,
        spec64: td_spec64,
        bap5: bap5_all,
    });

    let (txt, txtp) = build_txt_and_txtp(&smp.phonemes, &final_bnds, &x);
    Ok(PackedUnit {
        txt,
        txtp,
        thumb_desc,
        thumb_items,
        lcod_desc,
        lcod_items,
        llsm_desc,
        llsm_items,
        median_f0: med_f0,
        n_frames,
        diphones: smp.phonemes.windows(2).map(|w| (w[0].clone(), w[1].clone())).collect(),
        extracted_clips,
        train_data,
        f0_track: Some(UnitF0Track {
            f0_hz: f0,
            voiced: v_mask,
            phonemes: smp.phonemes.clone(),
            boundaries: final_bnds,
            median_f0: med_f0,
        }),
    })
}

pub struct BuildConfig {
    pub output_nofs: PathBuf,
    pub voice_name: String,
    pub voice_version: String,
    pub voice_vendor: String,
    pub profile_png: Option<PathBuf>,
    pub background_png: Option<PathBuf>,
    pub target_dbfs: f64,
    pub auto_sanitize: bool,
    pub export_sfpk: bool,
    pub selected_groups: Vec<String>,
    pub voice_colors: Vec<String>,
    pub synth_missing_cl_br: bool,
    pub pitch_mode: PitchEstimatorMode,
    pub analysis_threads: usize, // 0 = Auto
    pub store_llsm: bool,
    pub neural_align: bool,
    pub auto_pitch_mode: AutoPitchMode,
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
    let mut explicit_vc: HashSet<String> = work_proj.vocal_mode_groups.clone();
    for vc in &cfg.voice_colors {
        let t = vc.trim();
        if !t.is_empty() {
            explicit_vc.insert(t.to_string());
        }
    }
    // (final_group_dir, display_label, pitch_label, median_f0, is_voice_color, units)
    let mut built_groups: Vec<(String, String, String, f32, bool, Vec<PackedUnit>)> = Vec::new();
    let mut ph_durs: HashMap<String, Vec<f64>> = HashMap::new();

    // Pre-probe all active groups to compute bank-adaptive geometric-mean pitch center (ref_f0_hz)
    let mut group_exp_f0s: Vec<Option<f64>> = Vec::with_capacity(active_groups.len());
    for gname in &active_groups {
        if let Some(smps) = work_proj.samples_by_group.get(gname) {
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
                        if is_phone_voiced(ph, &work_proj.voiced_map) {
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
            if probe_f0s.len() >= 3 {
                group_exp_f0s.push(Some(probe_f0s[probe_f0s.len() / 2] as f64));
            } else {
                group_exp_f0s.push(None);
            }
        } else {
            group_exp_f0s.push(None);
        }
    }
    let valid_f0s: Vec<f64> = group_exp_f0s.iter().filter_map(|&x| x).filter(|&f| (65.0..=1000.0).contains(&f)).collect();
    let ref_f0_hz: f64 = if !valid_f0s.is_empty() {
        let log_mean: f64 = valid_f0s.iter().map(|f| f.ln()).sum::<f64>() / valid_f0s.len() as f64;
        log_mean.exp()
    } else {
        293.66
    };
    log(format!("[Loudness] Adaptive bank pitch center = {ref_f0_hz:.1} Hz across {} pitch layer(s).", valid_f0s.len().max(1)));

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

        let exp_f0 = group_exp_f0s[gi];
        if let Some(m) = exp_f0 {
            log(format!("[{gname}] Locked pitch window around group median {m:.1} Hz ({} WAVs)", smps.len()));
        }
        let reg_comp_db = if let Some(m) = exp_f0 {
            (-1.2 * (m / ref_f0_hz).log2()).clamp(-1.5, 1.5)
        } else {
            0.0
        };

        let pitch_mode = cfg.pitch_mode;
        let run_pack = || -> Vec<PackedUnit> {
            smps.par_iter()
                .filter_map(|s| {
                    analyze_and_pack_unit(s, &work_proj.voiced_map, &tables, exp_f0, cfg.target_dbfs, pitch_mode, cfg.neural_align, reg_comp_db, cfg.store_llsm).ok()
                })
                .collect()
        };
        let mut units: Vec<PackedUnit> = if cfg.analysis_threads > 0 {
            match rayon::ThreadPoolBuilder::new().num_threads(cfg.analysis_threads).build() {
                Ok(pool) => pool.install(run_pack),
                Err(_) => run_pack(),
            }
        } else {
            run_pack()
        };

        let mut g_f0s: Vec<f32> = units.iter().map(|u| u.median_f0).filter(|&v| v > 65.0).collect();
        g_f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let g_med = if g_f0s.is_empty() { 261.6 } else { g_f0s[g_f0s.len() / 2] };
        let auto_p = pitch_name_from_hz(g_med);

        // Verify whether real recorded cl / br segments already exist in this group
        let mut real_cl_cnt = 0usize;
        let mut real_br_cnt = 0usize;
        for s in smps {
            for (i, ph) in s.phonemes.iter().enumerate() {
                let dt = s.boundaries[i + 1] - s.boundaries[i];
                if ph == "cl" && dt >= 0.015 {
                    real_cl_cnt += 1;
                } else if ph == "br" && dt >= 0.030 {
                    real_br_cnt += 1;
                }
            }
        }
        let supports_cl = matches!(work_proj.language.to_lowercase().as_str(), "japanese" | "english");
        let need_cl = supports_cl && real_cl_cnt == 0;
        let supports_br = !work_proj.language.eq_ignore_ascii_case("korean");
        let need_br = supports_br && real_br_cnt < 10;

        if real_cl_cnt > 0 || real_br_cnt > 0 {
            log(format!(
                "[{gname}] Verified real recorded segments: cl={real_cl_cnt}, br={real_br_cnt} (keeping pure recorded units)."
            ));
        }
        if (need_cl || need_br) && cfg.synth_missing_cl_br {
            let (core_vowels, core_consonants): (Vec<&str>, Vec<&str>) = match work_proj.language.to_lowercase().as_str() {
                "english" => (
                    vec!["aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"],
                    vec!["b", "ch", "d", "dx", "dr", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng", "p", "r", "s", "sh", "t", "tr", "th", "v", "w", "y", "z", "zh"],
                ),
                "mandarin" => (
                    vec!["a", "e", "i", "o", "u", "y"],
                    vec!["p", "ph", "t", "th", "k", "kh", "ts", "tsh", "x", "f", "s", "m", "n", "l", "w", "j"],
                ),
                "cantonese" => (
                    vec!["a", "6", "E", "i", "O", "u", "y"],
                    vec!["p", "ph", "b", "t", "th", "d", "k", "kh", "g", "f", "s", "h", "m", "n", "N", "l", "w", "j"],
                ),
                "spanish" => (
                    vec!["a", "e", "i", "o", "u"],
                    vec!["I", "U", "y", "ll", "b", "B", "d", "D", "g", "k", "p", "t", "l", "rr", "r", "m", "n", "N", "J", "f", "s", "C", "sh", "ch", "x"],
                ),
                "korean" => (
                    vec!["6", "e_o", "i", "o", "u", "M"],
                    vec!["b", "d", "g", "h", "j", "k", "l", "m", "n", "N", "p", "s", "t", "w"],
                ),
                "french" => (
                    vec!["a", "e", "E", "@", "i", "o", "O", "9", "2", "u", "y", "E_~", "A_~", "O_~"],
                    vec!["j", "H", "w", "b", "d", "f", "g", "k", "l", "m", "n", "J", "N", "p", "R", "s", "S", "t", "v", "z", "Z", "dZ"],
                ),
                "german" => (
                    vec!["a", "2", "6", "9", "@", "e", "E", "i", "I", "o", "O", "u", "U", "y", "Y", "Oy", "aU", "ai"],
                    vec!["b", "d", "g", "k", "p", "t", "l", "m", "n", "N", "C", "j", "f", "h", "R", "pf", "s", "S", "tS", "ts", "v", "x", "Z", "z"],
                ),
                "portuguese" => (
                    vec!["a", "6", "E", "{", "e", "i", "O", "o", "u", "6~", "e~", "i~", "o~", "u~"],
                    vec!["p", "b", "t", "d", "k", "g", "kw", "gw", "f", "v", "s", "z", "S", "Z", "m", "n", "N", "J", "l", "L", "4", "R", "r\\", "rr", "X", "w", "j", "tS", "dZ"],
                ),
                _ => (
                    vec!["a", "i", "u", "e", "o", "N"],
                    vec!["t", "ty", "d", "dy", "k", "ky", "kw", "g", "gy", "gw", "p", "py", "b", "by", "s", "sh", "z", "j", "ts", "ch", "h", "hy", "f", "fy", "v", "m", "my", "n", "ny", "r", "ry", "w", "y"],
                ),
            };
            // Build map of REAL recorded phone clips from this group's analyzed units
            // so we NEVER inject fake silent vowels/consonants into the voicebank!
            let mut real_clips: HashMap<String, PhoneClip> = HashMap::new();
            for u in &mut units {
                for (ph, clip) in u.extracted_clips.drain(..) {
                    let replace = match real_clips.get(&ph) {
                        None => true,
                        Some(prev) => clip.lcod_rows.len() > prev.lcod_rows.len(),
                    };
                    if replace {
                        real_clips.insert(ph, clip);
                    }
                }
            }
            let sil_c = make_silent_or_breath_clip(10, g_med, false);
            let cl_c = make_silent_or_breath_clip(8, g_med, false);
            let br_c = real_clips
                .get("br")
                .filter(|c| c.lcod_rows.len() >= 6)
                .map(|c| {
                    let bn = c.lcod_rows.len().min(24);
                    let mut out = PhoneClip {
                        lcod_rows: c.lcod_rows[..bn].to_vec(),
                        spec64: c.spec64[..bn].to_vec(),
                    };
                    for row in &mut out.lcod_rows {
                        if row.len() >= 98 {
                            row[0] = 0;
                            row[85..89].copy_from_slice(&0.999f32.to_le_bytes());
                            row[89..93].copy_from_slice(&1.000f32.to_le_bytes());
                            for k in 0..5 {
                                row[93 + k] = 255;
                            }
                        }
                    }
                    let ek = 3usize.min(bn / 2);
                    for j in 0..ek {
                        let frac = if ek > 1 { j as f32 / (ek - 1) as f32 } else { 1.0 };
                        let att_in = -2.5 + (-0.4 - (-2.5)) * frac;
                        let att_out = -0.4 + (-2.5 - (-0.4)) * frac;
                        for v in &mut out.spec64[j] {
                            *v = (*v + att_in).max(-12.0);
                        }
                        repack_lcod_spec64(&mut out.lcod_rows[j], &out.spec64[j]);
                        let fi = bn - ek + j;
                        for v in &mut out.spec64[fi] {
                            *v = (*v + att_out).max(-12.0);
                        }
                        repack_lcod_spec64(&mut out.lcod_rows[fi], &out.spec64[fi]);
                    }
                    out
                })
                .unwrap_or_else(|| make_silent_or_breath_clip(36, g_med, true));

            let mut added_syn = 0usize;
            if need_cl {
                units.push(make_spliced_cl_br_unit(&[("sil", &sil_c), ("cl", &cl_c), ("sil", &sil_c)], &tables, g_med));
                added_syn += 1;
                for &v in &core_vowels {
                    if let Some(vc) = real_clips.get(v) {
                        let vc_to = taper_clip_to_cl(vc);
                        let vc_from = taper_clip_from_cl(vc);
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), (v, &vc_to), ("cl", &cl_c), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), ("cl", &cl_c), (v, &vc_from), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        added_syn += 2;
                    }
                }
                for &c in &core_consonants {
                    if let Some(cc) = real_clips.get(c) {
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), ("cl", &cl_c), (c, cc), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        added_syn += 1;
                    }
                }
            }
            if need_br {
                units.push(make_spliced_cl_br_unit(&[("sil", &sil_c), ("br", &br_c), ("sil", &sil_c)], &tables, g_med));
                added_syn += 1;
                for &v in &core_vowels {
                    if let Some(vc) = real_clips.get(v) {
                        let vc_to = taper_clip_to_br(vc, false);
                        let vc_from = taper_clip_from_br(vc, false);
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), (v, &vc_to), ("br", &br_c), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), ("br", &br_c), (v, &vc_from), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        added_syn += 2;
                    }
                }
                for &c in &core_consonants {
                    if let Some(cc) = real_clips.get(c) {
                        let is_stop = matches!(
                            c,
                            "k" | "ky" | "kw" | "t" | "ty" | "p" | "py" | "b" | "by" | "d" | "dy"
                            | "g" | "gy" | "gw" | "ch" | "ts" | "tr" | "dr" | "dx" | "jh"
                            | "ph" | "kh" | "tsh" | "p_t" | "t_t" | "k_t"
                        );
                        let is_unv_stop = matches!(
                            c,
                            "k" | "ky" | "kw" | "t" | "ty" | "p" | "py" | "ch" | "ts" | "tr"
                            | "ph" | "kh" | "tsh" | "p_t" | "t_t" | "k_t"
                        );
                        let cn = cc.lcod_rows.len().min(if is_stop { 6 } else { 12 });
                        let c_slice = if is_stop {
                            let s0 = cc.lcod_rows.len().saturating_sub(cn);
                            PhoneClip {
                                lcod_rows: cc.lcod_rows[s0..].to_vec(),
                                spec64: cc.spec64[s0..].to_vec(),
                            }
                        } else {
                            PhoneClip {
                                lcod_rows: cc.lcod_rows[..cn].to_vec(),
                                spec64: cc.spec64[..cn].to_vec(),
                            }
                        };
                        let cc_to = taper_clip_to_br(&c_slice, is_unv_stop);
                        let cc_from = taper_clip_from_br(&c_slice, is_unv_stop);
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), ("br", &br_c), (c, &cc_from), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        units.push(make_spliced_cl_br_unit(
                            &[("sil", &sil_c), (c, &cc_to), ("br", &br_c), ("sil", &sil_c)],
                            &tables,
                            g_med,
                        ));
                        added_syn += 2;
                    }
                }
            }
            log(format!(
                "[{gname}] Added {added_syn} fallback unit(s) for unrecorded {}{} (real recorded units untouched).",
                if need_cl { "cl" } else { "" },
                if need_cl && need_br { "/br" } else if need_br { "br" } else { "" }
            ));
        } else if need_cl || need_br {
            log(format!(
                "[{gname}] Note: no recorded {}{} found (optional auto-fill disabled).",
                if need_cl { "cl" } else { "" },
                if need_cl && need_br { "/br" } else if need_br { "br" } else { "" }
            ));
        }

        for u in &mut units {
            u.extracted_clips.clear();
        }
        // Preserve voice-color prefix (e.g. "SG_C4", "Soft_F4") or single-pitch vocal mode name (e.g. "Soft")
        let is_vc = crate::project::is_group_vocal_mode(gname, &explicit_vc);
        let final_group_label = if let Some((prefix, _tail)) = gname.rsplit_once('_') {
            if !prefix.is_empty() {
                format!("{prefix}_{auto_p}")
            } else {
                auto_p.clone()
            }
        } else if is_vc {
            gname.clone()
        } else {
            auto_p.clone()
        };
        let is_vc_final = is_vc || crate::project::is_group_vocal_mode(&final_group_label, &explicit_vc);
        let display_label = work_proj
            .group_aliases
            .get(gname)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| final_group_label.clone());
        let role_tag = if is_vc_final { " [Voice Color]" } else { "" };
        let alias_tag = if display_label != final_group_label {
            format!(" as alias '{display_label}'")
        } else {
            String::new()
        };
        log(format!(
            "[{gname}] Analyzed {} units -> group '{}'{alias_tag} ({g_med:.1} Hz, pitch {auto_p}){role_tag}",
            units.len(),
            final_group_label
        ));
        built_groups.push((final_group_label, display_label, auto_p, g_med, is_vc_final, units));
        let _ = tx.send(BuildEvent::Progress((gi + 1) as f32 / total_groups as f32 * 0.85));
    }

    // Sort: base pitch layers first (low -> high), then each voice color family (low -> high)
    built_groups.sort_by(|a, b| {
        let fam_a = if a.4 {
            a.1.split_once('_').map(|(p, _)| p).unwrap_or(&a.1).to_ascii_uppercase()
        } else {
            String::new()
        };
        let fam_b = if b.4 {
            b.1.split_once('_').map(|(p, _)| p).unwrap_or(&b.1).to_ascii_uppercase()
        } else {
            String::new()
        };
        (a.4, fam_a, pitch_midi(&a.2)).cmp(&(b.4, fam_b, pitch_midi(&b.2)))
    });
    let mut merged_groups: Vec<(String, String, String, f32, bool, Vec<PackedUnit>)> = Vec::new();
    for (dir_n, disp_l, p, hz, is_vc, mut units) in built_groups {
        if let Some(last) = merged_groups.last_mut() {
            if last.0 == dir_n && last.1 == disp_l && last.4 == is_vc {
                let n0 = last.5.len().max(1) as f32;
                let n1 = units.len().max(1) as f32;
                last.3 = (last.3 * n0 + hz * n1) / (n0 + n1);
                last.5.append(&mut units);
                log(format!("[{disp_l}] Merged duplicate auto-detected pitch layer into single '{disp_l}' group."));
                continue;
            }
        }
        merged_groups.push((dir_n, disp_l, p, hz, is_vc, units));
    }
    let mut built_groups = merged_groups;

    // Nearest-neighbor cross-group diphone backfill (strictly within matching base/voice-color family)
    if built_groups.len() > 1 {
        let mut family_keys: Vec<String> = Vec::with_capacity(built_groups.len());
        let mut group_sets: Vec<HashSet<(String, String)>> = Vec::with_capacity(built_groups.len());
        let mut group_midis: Vec<i32> = Vec::with_capacity(built_groups.len());
        let mut fam_all_diphones: HashMap<String, HashSet<(String, String)>> = HashMap::new();
        for (_dir_n, disp_l, p, _, is_vc, units) in &built_groups {
            let fkey = if *is_vc {
                format!("VC:{}", disp_l.split_once('_').map(|(pre, _)| pre).unwrap_or(disp_l).to_ascii_uppercase())
            } else {
                "__BASE__".to_string()
            };
            let mut set = HashSet::new();
            let fam_set = fam_all_diphones.entry(fkey.clone()).or_default();
            for u in units {
                for dp in &u.diphones {
                    set.insert(dp.clone());
                    fam_set.insert(dp.clone());
                }
            }
            family_keys.push(fkey);
            group_sets.push(set);
            group_midis.push(pitch_midi(p));
        }

        let mut borrowed_per_group: Vec<Vec<PackedUnit>> = vec![Vec::new(); built_groups.len()];
        for i in 0..built_groups.len() {
            let Some(all_diphones) = fam_all_diphones.get(&family_keys[i]) else { continue };
            let missing: Vec<(String, String)> = all_diphones
                .iter()
                .filter(|dp| !group_sets[i].contains(*dp))
                .cloned()
                .collect();
            if missing.is_empty() {
                continue;
            }
            let mut neighbors: Vec<usize> = (0..built_groups.len())
                .filter(|&j| j != i && family_keys[j] == family_keys[i])
                .collect();
            if neighbors.is_empty() {
                continue;
            }
            neighbors.sort_by_key(|&j| (group_midis[j] - group_midis[i]).abs());

            let mut covered_now = group_sets[i].clone();
            for dp in missing {
                if covered_now.contains(&dp) {
                    continue;
                }
                'find_donor: for &nb in &neighbors {
                    if let Some(unit) = built_groups[nb].5.iter().find(|u| u.diphones.contains(&dp)) {
                        for u_dp in &unit.diphones {
                            covered_now.insert(u_dp.clone());
                        }
                        borrowed_per_group[i].push(unit.clone());
                        break 'find_donor;
                    }
                }
            }
        }
        for i in 0..built_groups.len() {
            if !borrowed_per_group[i].is_empty() {
                let n_b = borrowed_per_group[i].len();
                let p_lbl = built_groups[i].1.clone();
                built_groups[i].5.append(&mut borrowed_per_group[i]);
                log(format!("[{p_lbl}] Nearest-neighbor backfill: borrowed {n_b} real unit(s) from closest pitch neighbor."));
            }
        }
    }

    let mut group_names = Vec::new();
    let mut group_labels = Vec::new();
    let mut pitch_names = Vec::new();
    let mut group_f0s = Vec::new();
    let mut base_pitch_groups = Vec::new();
    let mut voice_color_groups = Vec::new();
    let mut used_labels: HashSet<String> = HashSet::new();
    for (dir_n, disp_l, p, hz, is_vc, _) in &built_groups {
        let mut final_lbl = disp_l.clone();
        if used_labels.contains(&final_lbl) {
            let with_p = format!("{disp_l}_{p}");
            if !used_labels.contains(&with_p) {
                final_lbl = with_p;
            } else {
                let mut idx = 2usize;
                while used_labels.contains(&format!("{disp_l}_{p}_{idx}")) {
                    idx += 1;
                }
                final_lbl = format!("{disp_l}_{p}_{idx}");
            }
            log(format!("[VoiceColor] Renamed duplicate Voice Color '{}' -> '{}'.", disp_l, final_lbl));
        }
        used_labels.insert(final_lbl.clone());
        group_names.push(dir_n.clone());
        group_labels.push(final_lbl.clone());
        pitch_names.push(p.clone());
        group_f0s.push(*hz);
        if *is_vc {
            voice_color_groups.push(final_lbl);
        } else {
            base_pitch_groups.push(final_lbl);
        }
    }
    if base_pitch_groups.is_empty() {
        base_pitch_groups = group_labels.clone();
        voice_color_groups.clear();
    }
    if !voice_color_groups.is_empty() {
        log(format!(
            "Base pitch groups: {:?} | Voice Colors: {:?}",
            base_pitch_groups, voice_color_groups
        ));
    }

    // Serialize NOFS v10
    let mut writer = NofsWriter::new();
    let use_enc_only = !cfg.store_llsm;
    if cfg.store_llsm {
        log("Encoding High-Definition LLSM vocal layer (full harmonic + 256-bin noise detail)...".into());
    } else {
        log("Encoding Standard LCOD72 voicebank (use_enc_only=1)...".into());
    }
    let x91 = build_root_config_x91(
        &work_proj.language,
        &work_proj.phoneset,
        &group_names,
        &group_labels,
        &pitch_names,
        &voice_color_groups,
        HOP_SAMPLES,
        SAMPLE_RATE,
        use_enc_only,
    );
    writer.add_plaintext(b"\x91", x91, false);
    writer.add_plaintext(b".name", cfg.voice_name.as_bytes().to_vec(), false);
    writer.add_plaintext(b".version", cfg.voice_version.as_bytes().to_vec(), false);
    let vendor_str = if cfg.voice_vendor.trim().is_empty() { "Silica Creator" } else { cfg.voice_vendor.trim() };
    writer.add_plaintext(b".vendor", vendor_str.as_bytes().to_vec(), false);
    writer.add_plaintext(b".language", work_proj.language.as_bytes().to_vec(), false);
    writer.add_plaintext(b".phoneset", work_proj.phoneset.as_bytes().to_vec(), false);
    writer.add_plaintext(b".groups", group_names.join(",").into_bytes(), false);
    writer.add_plaintext(b"\x7f\x7f\x7f\x7f", crate::nofs::build_silica_watermark(&cfg.voice_name, &work_proj.language, "1.5.0"), false);

    let inv = ude_phones_for_language(&work_proj.language);
    let mut cons_durs: Vec<f64> = ph_durs
        .iter()
        .filter(|(k, _)| !is_vowel(k) && !is_silence(k))
        .flat_map(|(_, ds)| ds.iter().copied())
        .collect();
    cons_durs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let is_arpabet = work_proj.phoneset.eq_ignore_ascii_case("arpabet");
    let base_dur = if is_arpabet {
        if cons_durs.is_empty() {
            0.050
        } else {
            cons_durs[(cons_durs.len() * 45 / 100).min(cons_durs.len() - 1)].clamp(0.044, 0.062)
        }
    } else if cons_durs.is_empty() {
        0.044
    } else {
        cons_durs[(cons_durs.len() * 40 / 100).min(cons_durs.len() - 1)].clamp(0.038, 0.056)
    };
    // Target substitution rules (\x92 / 0xFDFD)
    let active_rules = if !work_proj.rules.is_empty() {
        work_proj.rules.clone()
    } else {
        default_rules_for_language(&work_proj.language)
    };
    if !active_rules.is_empty() {
        writer.add_plaintext(b"\x92", encode_substitution_rules(&active_rules), false);
        log(format!("Embedded {} phoneme substitution rule(s).", active_rules.len()));
    }

    // Clean, studio-calibrated R2 models by default:
    // - Scratch UDE calibrated to the bank's measured phoneme durations (stable diphone selection)
    // - Clean 0-component pass-through pt_model_<i> (matching Python R2 headroom calibration)
    // - Zero-residual psdres.weights (prevents synthetic static/buzz on vowels, breaths, and silence)
    for m_idx in 0..5 {
        let mut key = vec![0x8D, 0xC6, b'+', b'[', b'i'];
        key.extend_from_slice(m_idx.to_string().as_bytes());
        writer.add_plaintext(&key, build_scratch_ude(&inv, &ph_durs, base_dur, m_idx), false);
    }
    let group_td: Vec<Vec<&UnitTrainData>> = built_groups
        .iter()
        .map(|(_, _, _, _, _, units)| units.iter().filter_map(|u| u.train_data.as_ref()).collect())
        .collect();
    let group_is_vc: Vec<bool> = built_groups.iter().map(|(_, _, _, _, is_vc, _)| *is_vc).collect();
    let learned_pts = train_pitch_transform_models(&group_td, &group_f0s, &group_is_vc, &tables, HOP_SEC, 4000);
    let mut learned_pt_count = 0usize;
    for g_idx in 0..group_f0s.len() {
        let pt_blob = if let Some(ref b) = learned_pts[g_idx] {
            learned_pt_count += 1;
            b.clone()
        } else {
            build_pt_model0_stream(None, F_NYQ)
        };
        writer.add_plaintext(format!("pt_model_{g_idx}").as_bytes(), pt_blob, true);
    }
    if learned_pt_count > 0 {
        log(format!("Trained {learned_pt_count} multi-pitch tone adaptation model(s) (pt_model)."));
    } else {
        log("Built pitch-calibrated tone adaptation model(s) (pt_model).".into());
    }
    writer.add_plaintext(b"psdres.weights", build_res_generator_stream(), false);
    match cfg.auto_pitch_mode {
        AutoPitchMode::Off => {}
        AutoPitchMode::Gen1 => {
            let f0_tracks: Vec<UnitF0Track> = built_groups
                .iter()
                .flat_map(|(_, _, _, _, _, units)| units.iter().filter_map(|u| u.f0_track.clone()))
                .collect();
            let (f0_blob, ap_sum) = train_and_build_f0model(&f0_tracks);
            writer.add_plaintext(b"f0model", f0_blob, false);
            log(format!(
                "[Auto-Pitch] Trained Standard f0model (_f0ebv1): {} exemplars ({} real from takes), MIDI {:.0}..{:.0}, vib ~{:.1} cents ({:.1} KB).",
                ap_sum.num_exemplars,
                ap_sum.real_exemplars,
                ap_sum.midi_min,
                ap_sum.midi_max,
                ap_sum.mean_vib_cents,
                ap_sum.blob_bytes as f64 / 1024.0,
            ));
        }
        AutoPitchMode::Gen3 => {
            let f0_tracks: Vec<UnitF0Track> = built_groups
                .iter()
                .flat_map(|(_, _, _, _, _, units)| units.iter().filter_map(|u| u.f0_track.clone()))
                .collect();
            let (f0_blob, ap_sum) = train_and_build_f0model_g3(&f0_tracks, &work_proj.language, &work_proj.phoneset);
            writer.add_plaintext(b"f0model-g3", f0_blob, false);
            log(format!(
                "[Auto-Pitch] Trained Gen-3 f0model-g3: {} syllables analyzed, MIDI {:.0}..{:.0}, vib ~{:.1} cents ({:.1} KB).",
                ap_sum.real_exemplars,
                ap_sum.midi_min,
                ap_sum.midi_max,
                ap_sum.mean_vib_cents,
                ap_sum.blob_bytes as f64 / 1024.0,
            ));
        }
    }
    // Donor-free LLSM builds use unitsynth = ["", ""] (direct LLSM concatenation without dummy neural weights).

    let mut total_units = 0usize;
    let mut total_frames = 0usize;
    for (g_idx, (_, _, _, _, _, units)) in built_groups.into_iter().enumerate() {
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

            if !use_enc_only {
                let (llsm_d, llsm_i) = if !u.llsm_items.is_empty() {
                    (u.llsm_desc, u.llsm_items)
                } else {
                    build_llsm_table_from_lcod(&u.lcod_items, &tables, HOP_SEC as f32)
                };
                let mut k_ll = g_name.as_bytes().to_vec();
                k_ll.extend_from_slice(b"/\xa2/");
                k_ll.extend_from_slice(format!("{u_i}.llsm").as_bytes());
                writer.add_table(&k_ll, llsm_d, llsm_i, true);
            }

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
        match pack_sfpk(&nofs_bytes, &sfpk_path, &cfg.voice_name, &cfg.voice_version, cfg.profile_png.as_deref(), cfg.background_png.as_deref()) {
            Ok(sz) => summary.push_str(&format!("\nExported package: {} ({:.2} MB)", sfpk_path.display(), sz as f64 / 1_048_576.0)),
            Err(e) => log(format!("Warning: .sfpk export failed: {e}")),
        }
    }

    let _ = tx.send(BuildEvent::Progress(1.0));
    let _ = tx.send(BuildEvent::Finished(Ok(summary)));
}

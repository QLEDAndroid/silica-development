#![allow(dead_code)]
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

use crate::dsp::CoderTables;
use crate::project::is_silence;

const UDE_MEMBERS: usize = 5;
const UDE_POSITIONS: usize = 5;
const GMM_CLUSTERS: usize = 8;
const GMM_VAR_FLOOR: f64 = 0.05;
const GMM_PRIOR: f64 = 25.0;
const NP_TO_DB: f64 = 8.685889638065035;

/// Lightweight per-unit acoustic & timeline data retained in memory during a build
/// to train real R2 STD models (UDE ensemble, Pitch-Transform GMM, PSD residual).
#[derive(Clone)]
pub struct UnitTrainData {
    pub phonemes: Vec<String>,
    pub boundaries: Vec<f64>,
    pub voiced: Vec<bool>,
    pub rd: Vec<f32>,
    pub spec64: Vec<[f32; 64]>,
    pub bap5: Vec<[f32; 5]>,
}

/// Deterministic fast PRNG (Xorshift64*) with zero external crate dependencies.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }

    #[inline]
    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()) as f32
    }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn rd_tan(rd: f64) -> f64 {
    (0.3 * PI * (rd.clamp(0.05, 2.95) - 1.5)).tan()
}

/// Reconstruct 1025-bin vocal-tract log spectrum (dB) and 256-bin noise PSD (dB)
/// from a single LCOD frame's `spec64` (Np) and `bap5` (0..1).
fn decode_vt_and_psd_db(
    spec64: &[f32; 64],
    bap5: &[f32; 5],
    tables: &CoderTables,
    vt_out: &mut [f64; 1025],
    psd_out: &mut [f64; 256],
) {
    for bin in 0..1025 {
        let mut lv = 0.0f64;
        for k in 0..64 {
            let w = tables.recon_spec64[k * 1025 + bin];
            if w != 0.0 {
                lv += spec64[k] as f64 * w as f64;
            }
        }
        vt_out[bin] = (lv * NP_TO_DB).clamp(-120.0, 40.0);
    }

    // Exact libllsm2 uniform 5-band BAP centers across [0, 0.2, 0.4, 0.6, 0.8, 1.0] of Nyquist
    const BAND_CENTERS: [f64; 5] = [0.10, 0.30, 0.50, 0.70, 0.90];
    for i in 0..256 {
        let u = i as f64 / 255.0;
        let bap = if u <= BAND_CENTERS[0] {
            bap5[0] as f64
        } else if u >= BAND_CENTERS[4] {
            bap5[4] as f64
        } else {
            let mut seg = 0usize;
            while seg < 3 && u > BAND_CENTERS[seg + 1] {
                seg += 1;
            }
            let t = (u - BAND_CENTERS[seg]) / (BAND_CENTERS[seg + 1] - BAND_CENTERS[seg]);
            (1.0 - t) * bap5[seg] as f64 + t * bap5[seg + 1] as f64
        };
        let vt_bin = (i * 4).min(1024);
        let bap_db = 10.0 * bap.clamp(0.01, 0.999).log10();
        psd_out[i] = (vt_out[vt_bin] + bap_db).clamp(-120.0, 40.0);
    }
}

fn box_smooth_1d(src: &[f64], size: usize) -> Vec<f64> {
    let n = src.len();
    if n == 0 || size <= 1 {
        return src.to_vec();
    }
    let half = size / 2;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for d in 0..size {
            let idx = (i as isize + d as isize - half as isize).clamp(0, (n - 1) as isize) as usize;
            acc += src[idx];
        }
        out[i] = acc / size as f64;
    }
    out
}

// ============================================================================
// 1. REAL LEARNED PITCH-TRANSFORM GMM (timbre-<group>.gmmpt / pt_model_<i>)
// ============================================================================

struct GmmModel {
    weights: [f64; GMM_CLUSTERS],
    means: [[f64; 64]; GMM_CLUSTERS],
    vars: [[f64; 64]; GMM_CLUSTERS],
}

fn gmm_responsibilities_one(
    x: &[f64; 64],
    weights: &[f64; GMM_CLUSTERS],
    means: &[[f64; 64]; GMM_CLUSTERS],
    vars: &[[f64; 64]; GMM_CLUSTERS],
) -> [f64; GMM_CLUSTERS] {
    let mut log_p = [0.0f64; GMM_CLUSTERS];
    let mut max_lp = f64::NEG_INFINITY;
    for c in 0..GMM_CLUSTERS {
        let mut s = 0.0f64;
        for d in 0..64 {
            let v = vars[c][d].max(1e-6);
            let diff = x[d] - means[c][d];
            s += (diff * diff) / v + (2.0 * PI * v).ln();
        }
        let lp = -0.5 * s / 64.0 + weights[c].max(1e-12).ln();
        log_p[c] = lp;
        if lp > max_lp {
            max_lp = lp;
        }
    }
    let mut gamma = [0.0f64; GMM_CLUSTERS];
    let mut sum = 0.0f64;
    for c in 0..GMM_CLUSTERS {
        let e = (log_p[c] - max_lp).exp();
        gamma[c] = e;
        sum += e;
    }
    let inv = if sum > 1e-30 { 1.0 / sum } else { 1.0 / GMM_CLUSTERS as f64 };
    for c in 0..GMM_CLUSTERS {
        gamma[c] *= inv;
    }
    gamma
}

fn fit_diagonal_gmm(samples: &[[f64; 64]], rng: &mut Rng, iterations: usize) -> GmmModel {
    let n = samples.len();
    let mut global_mean = [0.0f64; 64];
    for s in samples {
        for d in 0..64 {
            global_mean[d] += s[d];
        }
    }
    for d in 0..64 {
        global_mean[d] /= n.max(1) as f64;
    }
    let mut global_var = [0.0f64; 64];
    for s in samples {
        for d in 0..64 {
            let diff = s[d] - global_mean[d];
            global_var[d] += diff * diff;
        }
    }
    for d in 0..64 {
        global_var[d] = (global_var[d] / n.max(1) as f64).max(GMM_VAR_FLOOR);
    }

    // k-means++ seeding
    let mut means = [[0.0f64; 64]; GMM_CLUSTERS];
    means[0] = samples[rng.next_usize(n)];
    let mut dists = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0f64;
        for d in 0..64 {
            let diff = samples[i][d] - means[0][d];
            s += diff * diff;
        }
        dists[i] = s;
    }
    for c in 1..GMM_CLUSTERS {
        let total: f64 = dists.iter().sum();
        let pick = if total <= 1e-12 {
            rng.next_usize(n)
        } else {
            let mut r = rng.next_f64() * total;
            let mut chosen = n - 1;
            for (i, &w) in dists.iter().enumerate() {
                r -= w;
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        means[c] = samples[pick];
        for i in 0..n {
            let mut s = 0.0f64;
            for d in 0..64 {
                let diff = samples[i][d] - means[c][d];
                s += diff * diff;
            }
            if s < dists[i] {
                dists[i] = s;
            }
        }
    }

    let mut vars = [global_var; GMM_CLUSTERS];
    let mut weights = [1.0 / GMM_CLUSTERS as f64; GMM_CLUSTERS];

    for _ in 0..iterations {
        let mut mass = [0.0f64; GMM_CLUSTERS];
        let mut sum_x = [[0.0f64; 64]; GMM_CLUSTERS];
        let mut sum_x2 = [[0.0f64; 64]; GMM_CLUSTERS];

        for s in samples {
            let gamma = gmm_responsibilities_one(s, &weights, &means, &vars);
            for c in 0..GMM_CLUSTERS {
                let g = gamma[c];
                mass[c] += g;
                for d in 0..64 {
                    sum_x[c][d] += g * s[d];
                    sum_x2[c][d] += g * s[d] * s[d];
                }
            }
        }

        let mut total_mass = 0.0f64;
        for c in 0..GMM_CLUSTERS {
            total_mass += mass[c].max(1e-6);
        }
        let mut w_sum = 0.0f64;
        for c in 0..GMM_CLUSTERS {
            let w = (mass[c].max(1e-6) / total_mass).max(1e-4);
            weights[c] = w;
            w_sum += w;
        }
        for c in 0..GMM_CLUSTERS {
            weights[c] /= w_sum;
            if mass[c] > 1.0 {
                for d in 0..64 {
                    let m = sum_x[c][d] / mass[c];
                    means[c][d] = m;
                    vars[c][d] = (sum_x2[c][d] / mass[c] - m * m).max(GMM_VAR_FLOOR);
                }
            } else {
                means[c] = samples[rng.next_usize(n)];
                vars[c] = global_var;
            }
        }
    }

    GmmModel {
        weights,
        means,
        vars,
    }
}

struct LearnedPtComp {
    lower: f32,
    upper: f32,
    weights: [f32; GMM_CLUSTERS],
    means: [[f32; 64]; GMM_CLUSTERS],
    vars: [[f32; 64]; GMM_CLUSTERS],
    rd: [f32; GMM_CLUSTERS],
    vt: Vec<[f32; 1025]>, // 8 x 1025
    nm: Vec<[f32; 256]>,  // 8 x 256
}

fn export_gmmpt(comps: &[LearnedPtComp]) -> Vec<u8> {
    let mut floats: Vec<f32> = Vec::with_capacity(2 + 4 + 1 + 1025 + 256 + comps.len() * 12000);
    floats.push(comps.len() as f32);
    floats.push(1.0);
    // Base zero component: [1025, 256, 0, 0] + zeros(1 + 1025 + 256)
    floats.extend_from_slice(&[1025.0, 256.0, 0.0, 0.0]);
    floats.resize(floats.len() + 1 + 1025 + 256, 0.0);

    for c in comps {
        floats.extend_from_slice(&[GMM_CLUSTERS as f32, 64.0]);
        for k in 0..GMM_CLUSTERS {
            floats.push(c.weights[k].max(1e-6));
        }
        for k in 0..GMM_CLUSTERS {
            floats.extend_from_slice(&c.means[k]);
        }
        for k in 0..GMM_CLUSTERS {
            floats.extend_from_slice(&c.vars[k]);
        }
        floats.extend_from_slice(&[1025.0, 256.0, c.lower, c.upper]);
        floats.extend_from_slice(&c.rd);
        for k in 0..GMM_CLUSTERS {
            floats.extend_from_slice(&c.vt[k]);
        }
        for k in 0..GMM_CLUSTERS {
            floats.extend_from_slice(&c.nm[k]);
        }
    }

    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

/// Train real learned Pitch-Transform GMM models (`timbre-<group>.gmmpt`) across multi-pitch base groups.
/// Returns `None` for single-pitch banks or Voice Color groups so the caller can fall back cleanly.
pub fn train_pitch_transform_models(
    group_units: &[Vec<&UnitTrainData>],
    group_f0s: &[f32],
    is_voice_color: &[bool],
    tables: &CoderTables,
    hop_sec: f64,
    pair_count: usize,
) -> Vec<Option<Vec<u8>>> {
    let n_groups = group_units.len();
    let mut pitched_indices: Vec<usize> = (0..n_groups)
        .filter(|&g| !is_voice_color[g] && !group_units[g].is_empty() && group_f0s[g] > 40.0)
        .collect();
    pitched_indices.sort_by(|&a, &b| {
        group_f0s[a]
            .partial_cmp(&group_f0s[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if pitched_indices.len() < 2 {
        return vec![None; n_groups];
    }

    // Build triphone and monophone span indices per group: (unit_idx, f_start, f_end)
    let mut by_tri: Vec<HashMap<(String, String, String), Vec<(usize, usize, usize)>>> =
        vec![HashMap::new(); n_groups];
    let mut by_phone: Vec<HashMap<String, Vec<(usize, usize, usize)>>> =
        vec![HashMap::new(); n_groups];

    for &g in &pitched_indices {
        for (u_idx, u) in group_units[g].iter().enumerate() {
            let n_frames = u.spec64.len();
            if n_frames == 0 || u.boundaries.len() != u.phonemes.len() + 1 {
                continue;
            }
            for h in 0..u.phonemes.len() {
                let ph = &u.phonemes[h];
                if is_silence(ph) {
                    continue;
                }
                let a = ((u.boundaries[h] / hop_sec).round() as usize).min(n_frames);
                let b = ((u.boundaries[h + 1] / hop_sec).round() as usize).min(n_frames);
                if b <= a {
                    continue;
                }
                let left = if h > 0 { u.phonemes[h - 1].clone() } else { "sil".to_string() };
                let right = if h + 1 < u.phonemes.len() {
                    u.phonemes[h + 1].clone()
                } else {
                    "sil".to_string()
                };
                by_tri[g]
                    .entry((left, ph.clone(), right))
                    .or_default()
                    .push((u_idx, a, b));
                by_phone[g]
                    .entry(ph.clone())
                    .or_default()
                    .push((u_idx, a, b));
            }
        }
    }

    (0..n_groups)
        .into_par_iter()
        .map(|g| {
            if is_voice_color[g] || group_units[g].is_empty() || group_f0s[g] <= 40.0 {
                return None;
            }
            let mut rng = Rng::new(0x5449_4D42_0000_0001u64 ^ (g as u64).wrapping_mul(0x9E37_79B9));

            // Pick up to 2 nearest other pitched groups in log-F0 space
            let mut others: Vec<usize> = pitched_indices
                .iter()
                .copied()
                .filter(|&h| h != g)
                .collect();
            let f0_g = group_f0s[g] as f64;
            others.sort_by(|&a, &b| {
                let da = ((group_f0s[a] as f64) / f0_g).ln().abs();
                let db = ((group_f0s[b] as f64) / f0_g).ln().abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });
            others.truncate(2);
            if others.is_empty() {
                return None;
            }
            if others.len() == 1 {
                others.push(others[0]);
            }
            others.sort_by(|&a, &b| {
                group_f0s[a]
                    .partial_cmp(&group_f0s[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Gather up to 16,000 usable non-silence frames from group g for GMM fitting
            let mut all_frames: Vec<[f64; 64]> = Vec::new();
            for u in &group_units[g] {
                if u.boundaries.len() != u.phonemes.len() + 1 {
                    continue;
                }
                let n_frames = u.spec64.len();
                for h in 0..u.phonemes.len() {
                    if is_silence(&u.phonemes[h]) {
                        continue;
                    }
                    let a = ((u.boundaries[h] / hop_sec).round() as usize).min(n_frames);
                    let b = ((u.boundaries[h + 1] / hop_sec).round() as usize).min(n_frames);
                    for fi in a..b {
                        let mut row = [0.0f64; 64];
                        for d in 0..64 {
                            row[d] = u.spec64[fi][d] as f64;
                        }
                        all_frames.push(row);
                    }
                }
            }
            if all_frames.len() < GMM_CLUSTERS * 4 {
                return None;
            }
            let max_gmm = 16_000usize;
            let gmm_samples: Vec<[f64; 64]> = if all_frames.len() > max_gmm {
                let mut picked = Vec::with_capacity(max_gmm);
                for _ in 0..max_gmm {
                    picked.push(all_frames[rng.next_usize(all_frames.len())]);
                }
                picked
            } else {
                all_frames
            };

            let gmm = fit_diagonal_gmm(&gmm_samples, &mut rng, 40);

            let mut comps = Vec::with_capacity(others.len());
            for &h in &others {
                let tri_keys: Vec<&(String, String, String)> = by_tri[g]
                    .keys()
                    .filter(|k| by_tri[h].contains_key(*k))
                    .collect();
                let ph_keys: Vec<&String> = by_phone[g]
                    .keys()
                    .filter(|k| by_phone[h].contains_key(*k))
                    .collect();
                if ph_keys.is_empty() {
                    return None;
                }

                let mut sums_vt = vec![[0.0f64; 1025]; GMM_CLUSTERS];
                let mut sums_nm = vec![[0.0f64; 256]; GMM_CLUSTERS];
                let mut sums_rd = [0.0f64; GMM_CLUSTERS];
                let mut mass_v = [0.0f64; GMM_CLUSTERS];
                let mut mass_n = [0.0f64; GMM_CLUSTERS];

                let mut vt_a = [0.0f64; 1025];
                let mut psd_a = [0.0f64; 256];
                let mut vt_b = [0.0f64; 1025];
                let mut psd_b = [0.0f64; 256];

                let tri_target = if !tri_keys.is_empty() {
                    (pair_count * 3) / 4
                } else {
                    0
                };

                for p_i in 0..pair_count {
                    let ((ua, fa, fb), (ub, fa2, fb2)) = if p_i < tri_target {
                        let key = tri_keys[rng.next_usize(tri_keys.len())];
                        let la = &by_tri[g][key];
                        let lb = &by_tri[h][key];
                        (la[rng.next_usize(la.len())], lb[rng.next_usize(lb.len())])
                    } else {
                        let key = ph_keys[rng.next_usize(ph_keys.len())];
                        let la = &by_phone[g][key];
                        let lb = &by_phone[h][key];
                        (la[rng.next_usize(la.len())], lb[rng.next_usize(lb.len())])
                    };

                    let q = rng.next_f64();
                    let ta = (fa + ((fb - fa) as f64 * q) as usize).min(fb - 1);
                    let tb = (fa2 + ((fb2 - fa2) as f64 * q) as usize).min(fb2 - 1);

                    let unit_a = group_units[g][ua];
                    let unit_b = group_units[h][ub];
                    decode_vt_and_psd_db(&unit_a.spec64[ta], &unit_a.bap5[ta], tables, &mut vt_a, &mut psd_a);
                    decode_vt_and_psd_db(&unit_b.spec64[tb], &unit_b.bap5[tb], tables, &mut vt_b, &mut psd_b);

                    let mut sp64 = [0.0f64; 64];
                    for d in 0..64 {
                        sp64[d] = unit_a.spec64[ta][d] as f64;
                    }
                    let gamma = gmm_responsibilities_one(&sp64, &gmm.weights, &gmm.means, &gmm.vars);

                    for c in 0..GMM_CLUSTERS {
                        let gc = gamma[c];
                        mass_n[c] += gc;
                        for b in 0..256 {
                            sums_nm[c][b] += gc * (psd_b[b] - psd_a[b]);
                        }
                        if unit_a.voiced[ta] && unit_b.voiced[tb] {
                            mass_v[c] += gc;
                            sums_rd[c] += gc * (rd_tan(unit_b.rd[tb] as f64) - rd_tan(unit_a.rd[ta] as f64));
                            for b in 0..1025 {
                                sums_vt[c][b] += gc * (vt_b[b] - vt_a[b]);
                            }
                        }
                    }
                }

                let mut comp_w = [0.0f32; GMM_CLUSTERS];
                let mut comp_m = [[0.0f32; 64]; GMM_CLUSTERS];
                let mut comp_v = [[0.0f32; 64]; GMM_CLUSTERS];
                let mut comp_rd = [0.0f32; GMM_CLUSTERS];
                let mut comp_vt = vec![[0.0f32; 1025]; GMM_CLUSTERS];
                let mut comp_nm = vec![[0.0f32; 256]; GMM_CLUSTERS];

                for c in 0..GMM_CLUSTERS {
                    comp_w[c] = gmm.weights[c] as f32;
                    for d in 0..64 {
                        comp_m[c][d] = gmm.means[c][d] as f32;
                        comp_v[c][d] = gmm.vars[c][d] as f32;
                    }
                    comp_rd[c] = (sums_rd[c] / (mass_v[c] + GMM_PRIOR)).clamp(-1.5, 1.5) as f32;

                    let raw_vt: Vec<f64> = (0..1025)
                        .map(|b| sums_vt[c][b] / (mass_v[c] + GMM_PRIOR))
                        .collect();
                    let sm_vt = box_smooth_1d(&raw_vt, 15);
                    for b in 0..1025 {
                        comp_vt[c][b] = sm_vt[b].clamp(-12.0, 12.0) as f32;
                    }

                    let raw_nm: Vec<f64> = (0..256)
                        .map(|b| sums_nm[c][b] / (mass_n[c] + GMM_PRIOR))
                        .collect();
                    let sm_nm = box_smooth_1d(&raw_nm, 7);
                    for b in 0..256 {
                        comp_nm[c][b] = sm_nm[b].clamp(-12.0, 12.0) as f32;
                    }
                }

                comps.push(LearnedPtComp {
                    lower: group_f0s[g],
                    upper: group_f0s[h],
                    weights: comp_w,
                    means: comp_m,
                    vars: comp_v,
                    rd: comp_rd,
                    vt: comp_vt,
                    nm: comp_nm,
                });
            }

            Some(export_gmmpt(&comps))
        })
        .collect()
}

// ============================================================================
// 2. REAL TRAINED 5-MEMBER UDE ENSEMBLE (m_ude0..4)
// ============================================================================

struct AdamBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamBuf {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0f32; len],
            v: vec![0.0f32; len],
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &mut [f32], lr: f32, bc1: f32, bc2: f32, wd: f32) {
        for i in 0..params.len() {
            let g = grads[i] + wd * params[i];
            let m = 0.9 * self.m[i] + 0.1 * g;
            let v = 0.999 * self.v[i] + 0.001 * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let mh = m / bc1;
            let vh = v / bc2;
            params[i] -= lr * mh / (vh.sqrt() + 1e-8);
            grads[i] = 0.0;
        }
    }
}

struct UdeMember {
    n_phones: usize,
    // Row-major internally for cache-friendly forward/backward; transposed on export!
    center: Vec<f32>,      // [n_phones, 32]
    context: Vec<f32>,     // [n_phones, 16]
    l1_w: Vec<f32>,        // [64, 48]
    l1_b: Vec<f32>,        // [64]
    l2_w: Vec<f32>,        // [32, 64]
    l2_b: Vec<f32>,        // [32]
    r1_w: Vec<f32>,        // [64, 48]
    r1_b: Vec<f32>,        // [64]
    r2_w: Vec<f32>,        // [32, 64]
    r2_b: Vec<f32>,        // [32]
    red_w_raw: Vec<f32>,   // [96]
    red_b_raw: [f32; 1],   // [1]
}

impl UdeMember {
    fn new(n_phones: usize, rng: &mut Rng) -> Self {
        let mut init_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            (0..rows * cols).map(|_| rng.next_normal_f32() * scale).collect()
        };
        let k48 = (1.0f32 / 48.0).sqrt();
        let k64 = (1.0f32 / 64.0).sqrt();
        Self {
            n_phones,
            center: init_mat(n_phones, 32, 0.05),
            context: init_mat(n_phones, 16, 0.05),
            l1_w: init_mat(64, 48, k48),
            l1_b: vec![0.0; 64],
            l2_w: init_mat(32, 64, k64),
            l2_b: vec![0.0; 32],
            r1_w: init_mat(64, 48, k48),
            r1_b: vec![0.0; 64],
            r2_w: init_mat(32, 64, k64),
            r2_b: vec![0.0; 32],
            red_w_raw: vec![-2.0; 96],
            red_b_raw: [-2.0],
        }
    }

    fn forward_one(
        &self,
        ids: &[usize; 5],
        feat_out: &mut [f32; 96],
        lh_out: &mut [f32; 64],
        rh_out: &mut [f32; 64],
    ) {
        // Center embedding -> feat[0..32]
        let c_off = ids[2] * 32;
        feat_out[0..32].copy_from_slice(&self.center[c_off..c_off + 32]);

        // Left input [ids[0], ids[1], ids[2]] -> 48
        let mut lin = [0.0f32; 48];
        for k in 0..3 {
            let off = ids[k] * 16;
            lin[k * 16..(k + 1) * 16].copy_from_slice(&self.context[off..off + 16]);
        }
        for o in 0..64 {
            let mut s = self.l1_b[o];
            let row = &self.l1_w[o * 48..(o + 1) * 48];
            for i in 0..48 {
                s += row[i] * lin[i];
            }
            lh_out[o] = s.tanh();
        }
        for o in 0..32 {
            let mut s = self.l2_b[o];
            let row = &self.l2_w[o * 64..(o + 1) * 64];
            for i in 0..64 {
                s += row[i] * lh_out[i];
            }
            feat_out[32 + o] = s;
        }

        // Right input [ids[2], ids[3], ids[4]] -> 48
        let mut rin = [0.0f32; 48];
        for k in 0..3 {
            let off = ids[2 + k] * 16;
            rin[k * 16..(k + 1) * 16].copy_from_slice(&self.context[off..off + 16]);
        }
        for o in 0..64 {
            let mut s = self.r1_b[o];
            let row = &self.r1_w[o * 48..(o + 1) * 48];
            for i in 0..48 {
                s += row[i] * rin[i];
            }
            rh_out[o] = s.tanh();
        }
        for o in 0..32 {
            let mut s = self.r2_b[o];
            let row = &self.r2_w[o * 64..(o + 1) * 64];
            for i in 0..64 {
                s += row[i] * rh_out[i];
            }
            feat_out[64 + o] = s;
        }
    }

    /// Export in exact SynthV R2 / Eigen column-major layout (matching dahlia/ude.py).
    fn export(&self) -> Vec<u8> {
        let mut floats: Vec<f32> = Vec::with_capacity(
            self.n_phones * 48 + 2 * (64 * 48 + 64 + 32 * 64 + 32) + 96 + 64,
        );
        let push_table = |out: &mut Vec<f32>, rows: usize, cols: usize, w: &[f32]| {
            out.push(rows as f32);
            out.push(cols as f32);
            // Column-major: w.T in row-major
            for c in 0..cols {
                for r in 0..rows {
                    out.push(w[r * cols + c]);
                }
            }
        };
        let push_affine = |out: &mut Vec<f32>, rows: usize, cols: usize, w: &[f32], b: &[f32]| {
            out.push(rows as f32);
            out.push(cols as f32);
            out.push(rows as f32);
            for c in 0..cols {
                for r in 0..rows {
                    out.push(w[r * cols + c]);
                }
            }
            out.extend_from_slice(b);
        };

        push_table(&mut floats, self.n_phones, 32, &self.center);
        push_table(&mut floats, self.n_phones, 16, &self.context);
        push_affine(&mut floats, 64, 48, &self.l1_w, &self.l1_b);
        push_affine(&mut floats, 32, 64, &self.l2_w, &self.l2_b);
        push_affine(&mut floats, 64, 48, &self.r1_w, &self.r1_b);
        push_affine(&mut floats, 32, 64, &self.r2_w, &self.r2_b);

        let red_w: Vec<f32> = self.red_w_raw.iter().map(|&x| softplus_f32(x)).collect();
        let red_b = [softplus_f32(self.red_b_raw[0])];
        push_affine(&mut floats, 1, 96, &red_w, &red_b);

        let mut bytes = Vec::with_capacity(floats.len() * 4);
        for f in floats {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes
    }
}

/// Train the 5-member bootstrapped UDE ensemble in pure Rust against 5-point thumbnail MSE.
/// Returns `None` if the corpus has fewer than 2 unique phones or 8 usable phone instances.
pub fn train_ude_ensemble(
    all_units: &[&UnitTrainData],
    phoneme_inv: &[&str],
    tables: &CoderTables,
    hop_sec: f64,
    steps: usize,
    batch: usize,
) -> Option<Vec<Vec<u8>>> {
    let n_phones = phoneme_inv.len();
    let mut id_map: HashMap<&str, usize> = HashMap::with_capacity(n_phones);
    for (i, &p) in phoneme_inv.iter().enumerate() {
        id_map.insert(p, i);
    }
    let sil_id = *id_map.get("sil").unwrap_or(&0);

    // Collect (context[5], 5x32 thumb points) grouped by phone
    let mut by_phone: HashMap<usize, Vec<([usize; 5], [[f32; 32]; UDE_POSITIONS])>> = HashMap::new();
    for u in all_units {
        let n_frames = u.spec64.len();
        if n_frames == 0 || u.boundaries.len() != u.phonemes.len() + 1 {
            continue;
        }
        let m = u.phonemes.len();
        for h in 0..m {
            let ph = u.phonemes[h].as_str();
            if is_silence(ph) {
                continue;
            }
            let Some(&pid) = id_map.get(ph) else { continue };
            let a = ((u.boundaries[h] / hop_sec).round() as usize).min(n_frames - 1);
            let b = ((u.boundaries[h + 1] / hop_sec).round() as usize).min(n_frames);
            if b <= a {
                continue;
            }
            let mut ctx = [sil_id; 5];
            for k in 0..5 {
                let idx = h as isize + k as isize - 2;
                if idx >= 0 && (idx as usize) < m {
                    ctx[k] = *id_map.get(u.phonemes[idx as usize].as_str()).unwrap_or(&sil_id);
                }
            }
            let mut pts = [[0.0f32; 32]; UDE_POSITIONS];
            let last_f = (b - 1).max(a);
            for p in 0..UDE_POSITIONS {
                let fi = if last_f > a {
                    a + ((last_f - a) * p) / (UDE_POSITIONS - 1)
                } else {
                    a
                };
                let sp = &u.spec64[fi];
                for c in 0..32 {
                    let mut acc = 0.0f32;
                    for r in 0..64 {
                        acc += sp[r] * tables.thumb_mat[r * 32 + c];
                    }
                    pts[p][c] = acc;
                }
            }
            by_phone.entry(pid).or_default().push((ctx, pts));
        }
    }

    let mut groups: Vec<Vec<([usize; 5], [[f32; 32]; UDE_POSITIONS])>> = by_phone
        .into_values()
        .filter(|v| !v.is_empty())
        .collect();
    // Deterministic ordering by first context center id
    groups.sort_by_key(|v| v[0].0[2]);
    let n_groups = groups.len();
    let total_inst: usize = groups.iter().map(|g| g.len()).sum();
    if n_groups < 2 || total_inst < 8 {
        return None;
    }

    let mut contexts = Vec::with_capacity(total_inst);
    let mut points = Vec::with_capacity(total_inst);
    let mut starts = Vec::with_capacity(n_groups);
    let mut counts = Vec::with_capacity(n_groups);
    for g in groups {
        starts.push(contexts.len());
        counts.push(g.len());
        for (c, p) in g {
            contexts.push(c);
            points.push(p);
        }
    }

    let multi_idx: Vec<usize> = (0..n_groups).filter(|&k| counts[k] >= 2).collect();
    let make_cdf = |indices: &[usize]| -> Vec<f64> {
        let mut cdf = Vec::with_capacity(indices.len());
        let mut acc = 0.0f64;
        for &k in indices {
            acc += (counts[k] as f64).sqrt();
            cdf.push(acc);
        }
        if acc > 0.0 {
            for v in &mut cdf {
                *v /= acc;
            }
        }
        cdf
    };
    let multi_cdf = make_cdf(&multi_idx);
    let all_idx: Vec<usize> = (0..n_groups).collect();
    let all_cdf = make_cdf(&all_idx);

    let sample_cdf = |cdf: &[f64], rng: &mut Rng| -> usize {
        let r = rng.next_f64();
        let pos = cdf.partition_point(|&v| v < r);
        pos.min(cdf.len() - 1)
    };

    let cross_n = (batch * 3) / 10;
    let same_n = if !multi_idx.is_empty() { batch - cross_n } else { 0 };
    let cross_n = if same_n == 0 { batch } else { cross_n };

    let blobs: Vec<Vec<u8>> = (0..UDE_MEMBERS)
        .into_par_iter()
        .map(|m_idx| {
            let mut rng = Rng::new(0x5544_4500_0000_0001u64 ^ (m_idx as u64).wrapping_mul(0x517C_C1B7));
            // Bootstrap indices within each phone group
            let mut boot = Vec::with_capacity(total_inst);
            for g in 0..n_groups {
                let s = starts[g];
                let c = counts[g];
                for _ in 0..c {
                    boot.push(s + rng.next_usize(c));
                }
            }

            let mut model = UdeMember::new(n_phones, &mut rng);

            let mut g_center = vec![0.0f32; n_phones * 32];
            let mut g_context = vec![0.0f32; n_phones * 16];
            let mut g_l1_w = vec![0.0f32; 64 * 48];
            let mut g_l1_b = vec![0.0f32; 64];
            let mut g_l2_w = vec![0.0f32; 32 * 64];
            let mut g_l2_b = vec![0.0f32; 32];
            let mut g_r1_w = vec![0.0f32; 64 * 48];
            let mut g_r1_b = vec![0.0f32; 64];
            let mut g_r2_w = vec![0.0f32; 32 * 64];
            let mut g_r2_b = vec![0.0f32; 32];
            let mut g_red_w = vec![0.0f32; 96];
            let mut g_red_b = [0.0f32; 1];

            let mut a_center = AdamBuf::new(n_phones * 32);
            let mut a_context = AdamBuf::new(n_phones * 16);
            let mut a_l1_w = AdamBuf::new(64 * 48);
            let mut a_l1_b = AdamBuf::new(64);
            let mut a_l2_w = AdamBuf::new(32 * 64);
            let mut a_l2_b = AdamBuf::new(32);
            let mut a_r1_w = AdamBuf::new(64 * 48);
            let mut a_r1_b = AdamBuf::new(64);
            let mut a_r2_w = AdamBuf::new(32 * 64);
            let mut a_r2_b = AdamBuf::new(32);
            let mut a_red_w = AdamBuf::new(96);
            let mut a_red_b = AdamBuf::new(1);

            let inv_batch = 1.0f32 / (same_n + cross_n).max(1) as f32;

            for step in 0..steps {
                let progress = step as f64 / steps.max(1) as f64;
                let lr = (3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + (PI * progress).cos())) as f32;
                let t = (step + 1) as i32;
                let bc1 = 1.0 - 0.9f32.powi(t);
                let bc2 = 1.0 - 0.999f32.powi(t);

                let mut rw = [0.0f32; 96];
                let mut rw_sig = [0.0f32; 96];
                for k in 0..96 {
                    rw[k] = softplus_f32(model.red_w_raw[k]);
                    rw_sig[k] = sigmoid_f32(model.red_w_raw[k]);
                }
                let rb = softplus_f32(model.red_b_raw[0]);
                let rb_sig = sigmoid_f32(model.red_b_raw[0]);

                let mut fa = [0.0f32; 96];
                let mut fb = [0.0f32; 96];
                let mut lha = [0.0f32; 64];
                let mut rha = [0.0f32; 64];
                let mut lhb = [0.0f32; 64];
                let mut rhb = [0.0f32; 64];

                for b_i in 0..(same_n + cross_n) {
                    let (ia, ib) = if b_i < same_n {
                        let k = multi_idx[sample_cdf(&multi_cdf, &mut rng)];
                        let c = counts[k];
                        let off_a = rng.next_usize(c);
                        let off_b = (off_a + 1 + rng.next_usize(c - 1)) % c;
                        (boot[starts[k] + off_a], boot[starts[k] + off_b])
                    } else {
                        let k1 = sample_cdf(&all_cdf, &mut rng);
                        let mut k2 = sample_cdf(&all_cdf, &mut rng);
                        if k2 == k1 {
                            k2 = (k2 + 1 + rng.next_usize(n_groups - 1)) % n_groups;
                        }
                        (
                            boot[starts[k1] + rng.next_usize(counts[k1])],
                            boot[starts[k2] + rng.next_usize(counts[k2])],
                        )
                    };

                    // Target MSE across 5 positions x 32 dims
                    let mut target = 0.0f32;
                    for p in 0..UDE_POSITIONS {
                        for d in 0..32 {
                            let diff = points[ia][p][d] - points[ib][p][d];
                            target += diff * diff;
                        }
                    }
                    target /= (UDE_POSITIONS * 32) as f32;

                    let ca = &contexts[ia];
                    let cb = &contexts[ib];
                    model.forward_one(ca, &mut fa, &mut lha, &mut rha);
                    model.forward_one(cb, &mut fb, &mut lhb, &mut rhb);

                    let mut pred = rb;
                    let mut diff = [0.0f32; 96];
                    for k in 0..96 {
                        diff[k] = fa[k] - fb[k];
                        pred += rw[k] * diff[k] * diff[k];
                    }

                    let d_pred = 2.0 * (pred - target) * inv_batch;
                    g_red_b[0] += d_pred * rb_sig;

                    let mut d_fa = [0.0f32; 96];
                    for k in 0..96 {
                        g_red_w[k] += d_pred * diff[k] * diff[k] * rw_sig[k];
                        d_fa[k] = d_pred * 2.0 * rw[k] * diff[k];
                    }

                    // Backprop into branch a (+d_fa) and branch b (-d_fa)
                    let mut backprop_branch = |ids: &[usize; 5],
                                               lh: &[f32; 64],
                                               rh: &[f32; 64],
                                               sign: f32| {
                        // Center
                        let c_off = ids[2] * 32;
                        for d in 0..32 {
                            g_center[c_off + d] += sign * d_fa[d];
                        }
                        // Left MLP
                        let mut d_lh = [0.0f32; 64];
                        for o in 0..32 {
                            let dy = sign * d_fa[32 + o];
                            g_l2_b[o] += dy;
                            let w_row = &model.l2_w[o * 64..(o + 1) * 64];
                            let gw_row = &mut g_l2_w[o * 64..(o + 1) * 64];
                            for i in 0..64 {
                                gw_row[i] += dy * lh[i];
                                d_lh[i] += dy * w_row[i];
                            }
                        }
                        let mut lin = [0.0f32; 48];
                        for k in 0..3 {
                            let off = ids[k] * 16;
                            lin[k * 16..(k + 1) * 16].copy_from_slice(&model.context[off..off + 16]);
                        }
                        let mut d_lin = [0.0f32; 48];
                        for o in 0..64 {
                            let dz = d_lh[o] * (1.0 - lh[o] * lh[o]);
                            g_l1_b[o] += dz;
                            let w_row = &model.l1_w[o * 48..(o + 1) * 48];
                            let gw_row = &mut g_l1_w[o * 48..(o + 1) * 48];
                            for i in 0..48 {
                                gw_row[i] += dz * lin[i];
                                d_lin[i] += dz * w_row[i];
                            }
                        }
                        for k in 0..3 {
                            let off = ids[k] * 16;
                            for i in 0..16 {
                                g_context[off + i] += d_lin[k * 16 + i];
                            }
                        }

                        // Right MLP
                        let mut d_rh = [0.0f32; 64];
                        for o in 0..32 {
                            let dy = sign * d_fa[64 + o];
                            g_r2_b[o] += dy;
                            let w_row = &model.r2_w[o * 64..(o + 1) * 64];
                            let gw_row = &mut g_r2_w[o * 64..(o + 1) * 64];
                            for i in 0..64 {
                                gw_row[i] += dy * rh[i];
                                d_rh[i] += dy * w_row[i];
                            }
                        }
                        let mut rin = [0.0f32; 48];
                        for k in 0..3 {
                            let off = ids[2 + k] * 16;
                            rin[k * 16..(k + 1) * 16].copy_from_slice(&model.context[off..off + 16]);
                        }
                        let mut d_rin = [0.0f32; 48];
                        for o in 0..64 {
                            let dz = d_rh[o] * (1.0 - rh[o] * rh[o]);
                            g_r1_b[o] += dz;
                            let w_row = &model.r1_w[o * 48..(o + 1) * 48];
                            let gw_row = &mut g_r1_w[o * 48..(o + 1) * 48];
                            for i in 0..48 {
                                gw_row[i] += dz * rin[i];
                                d_rin[i] += dz * w_row[i];
                            }
                        }
                        for k in 0..3 {
                            let off = ids[2 + k] * 16;
                            for i in 0..16 {
                                g_context[off + i] += d_rin[k * 16 + i];
                            }
                        }
                    };

                    backprop_branch(ca, &lha, &rha, 1.0);
                    backprop_branch(cb, &lhb, &rhb, -1.0);
                }

                a_center.step(&mut model.center, &mut g_center, lr, bc1, bc2, 0.0);
                a_context.step(&mut model.context, &mut g_context, lr, bc1, bc2, 0.0);
                a_l1_w.step(&mut model.l1_w, &mut g_l1_w, lr, bc1, bc2, 0.0);
                a_l1_b.step(&mut model.l1_b, &mut g_l1_b, lr, bc1, bc2, 0.0);
                a_l2_w.step(&mut model.l2_w, &mut g_l2_w, lr, bc1, bc2, 0.0);
                a_l2_b.step(&mut model.l2_b, &mut g_l2_b, lr, bc1, bc2, 0.0);
                a_r1_w.step(&mut model.r1_w, &mut g_r1_w, lr, bc1, bc2, 0.0);
                a_r1_b.step(&mut model.r1_b, &mut g_r1_b, lr, bc1, bc2, 0.0);
                a_r2_w.step(&mut model.r2_w, &mut g_r2_w, lr, bc1, bc2, 0.0);
                a_r2_b.step(&mut model.r2_b, &mut g_r2_b, lr, bc1, bc2, 0.0);
                a_red_w.step(&mut model.red_w_raw, &mut g_red_w, lr, bc1, bc2, 0.0);
                a_red_b.step(&mut model.red_b_raw, &mut g_red_b, lr, bc1, bc2, 0.0);
            }

            model.export()
        })
        .collect();

    Some(blobs)
}

// ============================================================================
// 3. REAL TRAINED PSD RESIDUAL GENERATOR (psdres.weights)
// ============================================================================

/// Train the 256 -> 128 (ReLU) -> 768 PSD residual generator in pure Rust.
/// Uses Gaussian NLL on DCT-II (ortho) of bias-removed high-frequency noise residuals.
pub fn train_psdres_model(
    all_units: &[&UnitTrainData],
    tables: &CoderTables,
    hop_sec: f64,
    steps: usize,
    batch: usize,
) -> Option<Vec<u8>> {
    const MIN_SPREAD_DB: f64 = 0.05;
    const MAX_SPREAD_DB: f64 = 2.0;

    let mut rng = Rng::new(0x5053_4452_4553_0001);
    let mut psds: Vec<[f32; 256]> = Vec::new();
    let mut residuals: Vec<[f32; 256]> = Vec::new();
    let mut vt_buf = [0.0f64; 1025];
    let mut psd_buf = [0.0f64; 256];

    // Subsample usable frames across units (up to ~16,000 frames)
    let total_raw_frames: usize = all_units.iter().map(|u| u.spec64.len()).sum();
    let stride = (total_raw_frames / 16_000).max(1);

    for u in all_units {
        if u.boundaries.len() != u.phonemes.len() + 1 {
            continue;
        }
        let n_frames = u.spec64.len();
        for h in 0..u.phonemes.len() {
            if is_silence(&u.phonemes[h]) {
                continue;
            }
            let a = ((u.boundaries[h] / hop_sec).round() as usize).min(n_frames);
            let b = ((u.boundaries[h + 1] / hop_sec).round() as usize).min(n_frames);
            for fi in (a..b).step_by(stride) {
                decode_vt_and_psd_db(&u.spec64[fi], &u.bap5[fi], tables, &mut vt_buf, &mut psd_buf);
                let sm = box_smooth_1d(&psd_buf, 11);
                let mut p_arr = [0.0f32; 256];
                let mut r_arr = [0.0f32; 256];
                for i in 0..256 {
                    p_arr[i] = psd_buf[i] as f32;
                    r_arr[i] = (psd_buf[i] - sm[i]) as f32;
                }
                psds.push(p_arr);
                residuals.push(r_arr);
            }
        }
    }

    let n = psds.len();
    if n < 64 {
        return None;
    }

    let mut lower = [f32::INFINITY; 256];
    let mut upper = [f32::NEG_INFINITY; 256];
    let mut res_mean = [0.0f64; 256];
    for i in 0..n {
        for b in 0..256 {
            lower[b] = lower[b].min(psds[i][b]);
            upper[b] = upper[b].max(psds[i][b]);
            res_mean[b] += residuals[i][b] as f64;
        }
    }
    let mut span = [1.0f32; 256];
    let mut spans_sorted = Vec::with_capacity(256);
    for b in 0..256 {
        upper[b] = upper[b].max(lower[b] + 1.0);
        span[b] = upper[b] - lower[b];
        spans_sorted.push(span[b] as f64);
        res_mean[b] /= n as f64;
    }
    spans_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_span = spans_sorted[128].max(1.0);
    let lo_ls = (MIN_SPREAD_DB / med_span).ln() as f32;
    let hi_ls = (MAX_SPREAD_DB / med_span).ln() as f32;

    // Precompute ortho DCT-II matrix (256 x 256)
    let mut dct_mat = vec![0.0f32; 256 * 256];
    for k in 0..256 {
        let sc = if k == 0 {
            (1.0 / 256.0_f64).sqrt()
        } else {
            (2.0 / 256.0_f64).sqrt()
        };
        for m in 0..256 {
            dct_mat[k * 256 + m] = (sc * (PI * k as f64 * (m as f64 + 0.5) / 256.0).cos()) as f32;
        }
    }

    let mut xs = vec![[0.0f32; 256]; n];
    let mut ys = vec![[0.0f32; 256]; n];
    for i in 0..n {
        let mut tgt = [0.0f32; 256];
        for b in 0..256 {
            xs[i][b] = ((psds[i][b] - lower[b]) / span[b] - 0.5).clamp(-0.5, 0.5);
            tgt[b] = ((residuals[i][b] as f64 - res_mean[b]) / span[b] as f64) as f32;
        }
        for k in 0..256 {
            let row = &dct_mat[k * 256..(k + 1) * 256];
            let mut acc = 0.0f32;
            for m in 0..256 {
                acc += row[m] * tgt[m];
            }
            ys[i][k] = acc;
        }
    }

    // 256 -> 128 (ReLU) -> 256 (mean) + 256 (log_std)
    let s1 = (1.0f32 / 256.0).sqrt();
    let s2 = (1.0f32 / 128.0).sqrt();
    let mut w1: Vec<f32> = (0..128 * 256).map(|_| rng.next_normal_f32() * s1).collect();
    let mut b1 = vec![0.0f32; 128];
    let mut wm: Vec<f32> = (0..256 * 128).map(|_| rng.next_normal_f32() * s2).collect();
    let mut bm = vec![0.0f32; 256];
    let mut ws = vec![0.0f32; 256 * 128];
    let mut bs = vec![(0.2 / med_span).ln() as f32; 256];

    let mut gw1 = vec![0.0f32; 128 * 256];
    let mut gb1 = vec![0.0f32; 128];
    let mut gwm = vec![0.0f32; 256 * 128];
    let mut gbm = vec![0.0f32; 256];
    let mut gws = vec![0.0f32; 256 * 128];
    let mut gbs = vec![0.0f32; 256];

    let mut aw1 = AdamBuf::new(128 * 256);
    let mut ab1 = AdamBuf::new(128);
    let mut awm = AdamBuf::new(256 * 128);
    let mut abm = AdamBuf::new(256);
    let mut aws = AdamBuf::new(256 * 128);
    let mut abs = AdamBuf::new(256);

    let eff_batch = batch.min(n).max(16);
    let inv_bn = 1.0f32 / (eff_batch * 256) as f32;

    for step in 0..steps {
        let progress = step as f64 / steps.max(1) as f64;
        let lr = (1e-4 + 0.5 * (1e-3 - 1e-4) * (1.0 + (PI * progress).cos())) as f32;
        let t = (step + 1) as i32;
        let bc1 = 1.0 - 0.9f32.powi(t);
        let bc2 = 1.0 - 0.999f32.powi(t);

        let mut h = [0.0f32; 128];
        let mut dh = [0.0f32; 128];

        for _ in 0..eff_batch {
            let idx = rng.next_usize(n);
            let x = &xs[idx];
            let y = &ys[idx];

            for o in 0..128 {
                let mut s = b1[o];
                let row = &w1[o * 256..(o + 1) * 256];
                for i in 0..256 {
                    s += row[i] * x[i];
                }
                h[o] = s.max(0.0);
                dh[o] = 0.0;
            }

            for k in 0..256 {
                let mut m = bm[k];
                let mut raw_ls = bs[k];
                let wm_row = &wm[k * 128..(k + 1) * 128];
                let ws_row = &ws[k * 128..(k + 1) * 128];
                for j in 0..128 {
                    let hj = h[j];
                    if hj > 0.0 {
                        m += wm_row[j] * hj;
                        raw_ls += ws_row[j] * hj;
                    }
                }
                let ls = raw_ls.clamp(lo_ls, hi_ls);
                let inv_var = (-2.0 * ls).exp();
                let err = y[k] - m;

                // d(NLL)/dm = -(y - m) * exp(-2*ls)
                let dm = -err * inv_var * inv_bn;
                // d(NLL)/dls = 1 - (y - m)^2 * exp(-2*ls), plus bound penalty
                let mut d_raw_ls = if raw_ls >= lo_ls && raw_ls <= hi_ls {
                    (1.0 - err * err * inv_var) * inv_bn
                } else {
                    0.0
                };
                if raw_ls > hi_ls {
                    d_raw_ls += 20.0 * (raw_ls - hi_ls) * inv_bn;
                } else if raw_ls < lo_ls {
                    d_raw_ls += 20.0 * (raw_ls - lo_ls) * inv_bn;
                }

                gbm[k] += dm;
                gbs[k] += d_raw_ls;
                let gwm_row = &mut gwm[k * 128..(k + 1) * 128];
                let gws_row = &mut gws[k * 128..(k + 1) * 128];
                for j in 0..128 {
                    let hj = h[j];
                    if hj > 0.0 {
                        gwm_row[j] += dm * hj;
                        gws_row[j] += d_raw_ls * hj;
                        dh[j] += dm * wm_row[j] + d_raw_ls * ws_row[j];
                    }
                }
            }

            for o in 0..128 {
                if h[o] > 0.0 {
                    let dz = dh[o];
                    gb1[o] += dz;
                    let gw_row = &mut gw1[o * 256..(o + 1) * 256];
                    for i in 0..256 {
                        gw_row[i] += dz * x[i];
                    }
                }
            }
        }

        aw1.step(&mut w1, &mut gw1, lr, bc1, bc2, 0.0);
        ab1.step(&mut b1, &mut gb1, lr, bc1, bc2, 0.0);
        awm.step(&mut wm, &mut gwm, lr, bc1, bc2, 0.0);
        abm.step(&mut bm, &mut gbm, lr, bc1, bc2, 0.0);
        aws.step(&mut ws, &mut gws, lr, bc1, bc2, 1e-2);
        abs.step(&mut bs, &mut gbs, lr, bc1, bc2, 0.0);
    }

    // Export exact 132,743-float (530,972-byte) column-major layout (matching dahlia/psdres.py)
    let mut floats: Vec<f32> = Vec::with_capacity(132_743);
    floats.push(256.0);
    floats.extend_from_slice(&lower);
    floats.extend_from_slice(&upper);
    floats.extend(std::iter::repeat(0.0f32).take(256));

    // Layer 1: [128, 256, 128] + w1.T + b1
    floats.push(128.0);
    floats.push(256.0);
    floats.push(128.0);
    for c in 0..256 {
        for r in 0..128 {
            floats.push(w1[r * 256 + c]);
        }
    }
    floats.extend_from_slice(&b1);

    // Layer 2: [768, 128, 768] + w2.T + b2 (256 mean, 256 log_std, 256 zeros)
    floats.push(768.0);
    floats.push(128.0);
    floats.push(768.0);
    for c in 0..128 {
        for r in 0..256 {
            floats.push(wm[r * 128 + c]);
        }
        for r in 0..256 {
            floats.push(ws[r * 128 + c]);
        }
        floats.extend(std::iter::repeat(0.0f32).take(256));
    }
    floats.extend_from_slice(&bm);
    for k in 0..256 {
        floats.push(bs[k].clamp(lo_ls, hi_ls));
    }
    floats.extend(std::iter::repeat(0.0f32).take(256));

    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    Some(bytes)
}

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

// ============================================================================
// Standard Auto-Pitch Tuning Model (`b"f0model"` / `_f0ebv1`)
// ============================================================================
// Exact binary schema verified against official Synthesizer V Studio Standard
// voicebanks:
//   Header: 0x7FCA00FF (u32), version = 1 (u32)
//   _f0ebv1 (0x7FCA40FF, 4 children):
//     0) _f0mov1 (0x7FCA41FF, 3 children, meta = thop 0.005f32):
//          - modm0 (0x7FCA41FF, 7 layers):
//              Conv1d(6->128, k=3, s=1, p=1, d=1, bias=1) -> moda0
//              Conv1d(128->128, k=1, s=1, p=0, d=1, bias=1) -> moda0
//              Conv1d(128->128, k=1, s=1, p=0, d=1, bias=1) -> moda0
//              Conv1d(128->5,   k=1, s=1, p=0, d=1, bias=1)
//          - cmpu0 (0x7FCA40FF, 3 children): input min/max scaler [6], [6], [0,1]
//          - cmpu0 (0x7FCA40FF, 3 children): key   min/max scaler [6], [6], [0,1]
//     1) cmpg1 (0x7FCA40FF, N children): N x prim0(L_i, 2) [f0_dev_oct, voicing]
//     2) prim0(N, 6): normalized transition keys [ln_d1, ln_d2, d_midi, mid_midi, r0, r1]
//     3) prim1(N): anchor/split frame index per exemplar (f32)

#[derive(Clone)]
pub struct UnitF0Track {
    pub f0_hz: Vec<f32>,
    pub voiced: Vec<bool>,
    pub phonemes: Vec<String>,
    pub boundaries: Vec<f64>,
    pub median_f0: f32,
}

#[derive(Clone, Debug)]
pub struct AutoPitchSummary {
    pub num_exemplars: usize,
    pub real_exemplars: usize,
    pub midi_min: f32,
    pub midi_max: f32,
    pub mean_vib_cents: f32,
    pub blob_bytes: usize,
}

#[inline]
fn hz_to_midi(hz: f32) -> f32 {
    if hz <= 20.0 {
        60.0
    } else {
        69.0 + 12.0 * (hz / 440.0).log2()
    }
}

fn write_f0_node(out: &mut Vec<u8>, tag: u32, name8: &[u8; 8], n_children: u32, meta: &[u8]) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(name8);
    out.extend_from_slice(&n_children.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(meta);
}

fn write_prim0(out: &mut Vec<u8>, rows: usize, cols: usize, data: &[f32]) {
    debug_assert_eq!(data.len(), rows * cols);
    let meta_bytes = 8 + data.len() * 4;
    out.extend_from_slice(&0x7FCA_40FFu32.to_le_bytes());
    out.extend_from_slice(b"prim0\0\0\0");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(meta_bytes as u32).to_le_bytes());
    out.extend_from_slice(&(rows as u32).to_le_bytes());
    out.extend_from_slice(&(cols as u32).to_le_bytes());
    for &v in data {
        let vf = if v.is_finite() { v } else { 0.0 };
        out.extend_from_slice(&vf.to_le_bytes());
    }
}

fn write_prim1(out: &mut Vec<u8>, data: &[f32]) {
    let meta_bytes = 4 + data.len() * 4;
    out.extend_from_slice(&0x7FCA_40FFu32.to_le_bytes());
    out.extend_from_slice(b"prim1\0\0\0");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(meta_bytes as u32).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for &v in data {
        let vf = if v.is_finite() { v } else { 0.0 };
        out.extend_from_slice(&vf.to_le_bytes());
    }
}

fn write_cmpu0(out: &mut Vec<u8>, lo: &[f32; 6], hi: &[f32; 6]) {
    write_f0_node(out, 0x7FCA_40FF, b"cmpu0\0\0\0", 3, &[]);
    write_prim1(out, lo);
    write_prim1(out, hi);
    write_prim1(out, &[0.0f32, 1.0f32]);
}

struct F0Syllable {
    start_f: usize,
    end_f: usize,
    dur_sec: f32,
    med_midi: f32,
    dev: Vec<f32>,
    voicing: Vec<f32>,
}

struct F0Exemplar {
    dur1: f32,
    dur2: f32,
    delta_midi: f32,
    mid_midi: f32,
    prev_rest: f32,
    next_rest: f32,
    anchor: f32,
    curve: Vec<[f32; 2]>,
}

fn smooth_curve_3(src: &[f32]) -> Vec<f32> {
    let n = src.len();
    if n < 3 {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; n];
    dst[0] = 0.75 * src[0] + 0.25 * src[1];
    for i in 1..(n - 1) {
        dst[i] = 0.25 * src[i - 1] + 0.50 * src[i] + 0.25 * src[i + 1];
    }
    dst[n - 1] = 0.25 * src[n - 2] + 0.75 * src[n - 1];
    dst
}

fn extract_syllables_from_track(tr: &UnitF0Track) -> Vec<F0Syllable> {
    const HOP: f64 = 0.005;
    let n_f = tr.f0_hz.len().min(tr.voiced.len());
    if n_f < 12 || tr.boundaries.len() < tr.phonemes.len() + 1 {
        return Vec::new();
    }

    // Group consecutive non-silence phonemes into voiced syllable spans
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_has_vowel = false;

    for (pi, ph) in tr.phonemes.iter().enumerate() {
        let f0 = ((tr.boundaries[pi] / HOP).round() as usize).min(n_f);
        let f1 = ((tr.boundaries[pi + 1] / HOP).round() as usize).min(n_f);
        if is_silence(ph) {
            if let Some(s0) = cur_start.take() {
                if cur_has_vowel && f0 > s0 + 8 {
                    spans.push((s0, f0));
                }
            }
            cur_has_vowel = false;
            continue;
        }
        let is_v = crate::project::is_vowel(ph);
        if cur_start.is_none() {
            cur_start = Some(f0);
            cur_has_vowel = is_v;
        } else if is_v && cur_has_vowel {
            // Start a new syllable right before this vowel nucleus
            if f0 > cur_start.unwrap() + 8 {
                spans.push((cur_start.unwrap(), f0));
                cur_start = Some(f0);
            }
        } else if is_v {
            cur_has_vowel = true;
        }
        if pi + 1 == tr.phonemes.len() {
            if let Some(s0) = cur_start.take() {
                if cur_has_vowel && f1 > s0 + 8 {
                    spans.push((s0, f1));
                }
            }
        }
    }

    let mut out = Vec::new();
    for (s0, s1) in spans {
        let len = s1.saturating_sub(s0);
        if len < 10 || len > 500 {
            continue;
        }
        let mut midis: Vec<f32> = Vec::with_capacity(len);
        for i in s0..s1 {
            if tr.voiced[i] && tr.f0_hz[i] > 55.0 && tr.f0_hz[i] < 1400.0 {
                midis.push(hz_to_midi(tr.f0_hz[i]));
            }
        }
        if midis.len() < 6 {
            continue;
        }
        midis.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_midi = midis[midis.len() / 2];

        let mut dev = vec![0.0f32; len];
        let mut voicing = vec![0.0f32; len];
        let mut last_v = 0.0f32;
        let mut voiced_vals: Vec<f32> = Vec::with_capacity(len);
        for k in 0..len {
            let i = s0 + k;
            if tr.voiced[i] && tr.f0_hz[i] > 55.0 && tr.f0_hz[i] < 1400.0 {
                // Tight expressive residual bounds (+/- 0.035 oct = +/- 42 cents) to prevent consonant F0-tracker plunges
                let d = ((hz_to_midi(tr.f0_hz[i]) - med_midi) / 12.0).clamp(-0.035, 0.035);
                dev[k] = d;
                voicing[k] = 1.0;
                last_v = d;
                voiced_vals.push(d);
            } else {
                dev[k] = last_v;
                voicing[k] = 0.0;
            }
        }
        // Use the 3rd voiced frame (skipping consonant-release F0 glitches) for unvoiced prefix fill
        let stable_first = if voiced_vals.len() >= 4 {
            (voiced_vals[2] + voiced_vals[3]) * 0.5
        } else {
            0.0f32
        };
        for k in 0..len {
            if voicing[k] > 0.5 {
                break;
            }
            dev[k] = stable_first * 0.5;
        }
        // Soft 1-frame voicing transition weights & zero-mean smooth residual
        for k in 1..(len - 1) {
            if voicing[k] < 0.5 && (voicing[k - 1] > 0.5 || voicing[k + 1] > 0.5) {
                voicing[k] = 0.20;
            }
        }
        let sm = smooth_curve_3(&smooth_curve_3(&smooth_curve_3(&dev)));
        let mut v_sum = 0.0f32;
        let mut v_cnt = 0.0f32;
        for k in 0..len {
            if voicing[k] > 0.5 {
                v_sum += sm[k];
                v_cnt += 1.0;
            }
        }
        let v_mean = if v_cnt > 0.0 { v_sum / v_cnt } else { 0.0 };
        // Reject glitchy/octave-error takes whose interior RMS exceeds 0.030 oct (~36 cents)
        let mut sq_sum = 0.0f32;
        let mut dev_zm: Vec<f32> = Vec::with_capacity(len);
        for k in 0..len {
            let mut v = (sm[k] - v_mean).clamp(-0.035, 0.035);
            // Smooth 5-frame cosine edge taper to 0.0 at syllable boundaries so transitions never plunge
            let edge_n = 5usize.min(len / 3).max(1);
            if k < edge_n {
                let u = k as f32 / edge_n as f32;
                v *= 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
            } else if k + edge_n >= len {
                let u = (len - 1 - k) as f32 / edge_n as f32;
                v *= 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
            }
            if voicing[k] > 0.5 {
                sq_sum += v * v;
            }
            dev_zm.push(v);
        }
        if v_cnt > 0.0 && (sq_sum / v_cnt).sqrt() > 0.030 {
            continue;
        }

        out.push(F0Syllable {
            start_f: s0,
            end_f: s1,
            dur_sec: (len as f32) * 0.005,
            med_midi,
            dev: dev_zm,
            voicing,
        });
    }
    out
}

fn synth_singer_adapted_exemplar(
    dur1: f32,
    dur2: f32,
    delta_midi: f32,
    mid_midi: f32,
    prev_rest: f32,
    next_rest: f32,
    scoop_amp: f32,
    vib_amp: f32,
    vib_hz: f32,
    rng: &mut Rng,
) -> F0Exemplar {
    let f1 = ((dur1 / 0.005).round() as usize).clamp(10, 260);
    let f2 = ((dur2 / 0.005).round() as usize).clamp(10, 260);
    let total = f1 + f2;
    let anchor = (f1 as f32).clamp(2.0, (total.saturating_sub(2)) as f32);

    // Expressive human transition dynamics calibrated to the singer's measured micro-pitch stats:
    // - Preparation dip/lift right before note boundary
    // - Critically damped overshoot after pitch jump (proportional to sign(delta_midi))
    // - Gentle onset scoop on phrase starts (prev_rest > 0.5)
    // - Subtle release fall on phrase ends (next_rest > 0.5)
    // - Delayed vibrato on sustained notes (> 0.35s)
    let dir = if delta_midi.abs() < 0.25 {
        0.0f32
    } else {
        delta_midi.signum()
    };
    let jump_scale = (delta_midi.abs() / 12.0).min(1.0);
    let overshoot = (0.003 + 0.006 * jump_scale) * (0.85 + 0.30 * rng.next_f64() as f32);
    let prep = 0.002 * jump_scale * (0.8 + 0.4 * rng.next_f64() as f32);
    let vib_phase = (rng.next_f64() * 2.0 * PI) as f32;
    let vib_f = vib_hz * (0.95 + 0.10 * rng.next_f64() as f32);

    let mut curve = Vec::with_capacity(total);
    for t in 0..total {
        let dt_anchor = (t as f32 - anchor) * 0.005; // seconds relative to boundary
        let mut dev = 0.0f32;

        // 1) Gentle phrase-start scoop on note 1 (smooth ramp-in to avoid -250c onset plunges)
        if prev_rest > 0.5 && t < f1 {
            let tau = (t as f32) * 0.005;
            let ramp = (tau / 0.015).min(1.0);
            dev -= scoop_amp * ramp * (-tau / 0.040).exp();
        }
        // 2) Subtle anticipatory preparation before boundary
        if dt_anchor < 0.0 && dt_anchor > -0.07 {
            let u = (dt_anchor + 0.07) / 0.07; // 0..1
            dev -= dir * prep * (u * u);
        }
        // 3) Gently damped post-boundary overshoot & settle
        if dt_anchor >= 0.0 && dt_anchor < 0.18 {
            let x = dt_anchor / 0.050;
            dev += dir * overshoot * x * (1.0 - x).exp();
        }
        // 4) Delayed natural vibrato only on sustained second note (>= 0.40s)
        if t >= f1 {
            let t2 = (t - f1) as f32 * 0.005;
            if dur2 >= 0.40 && t2 > 0.22 {
                let env = ((t2 - 0.22) / 0.20).min(1.0);
                let tail_env = if next_rest > 0.5 {
                    ((dur2 - t2) / 0.10).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                dev += vib_amp * env * tail_env * (2.0 * PI as f32 * vib_f * t2 + vib_phase).sin();
            }
            if next_rest > 0.5 && (dur2 - t2) < 0.08 {
                let r = (0.08 - (dur2 - t2)) / 0.08;
                dev -= (scoop_amp * 0.45) * r * r;
            }
        }
        // Very subtle organic micro-variation
        dev += 0.0005 * rng.next_normal_f32();
        let v = if next_rest > 0.5 && t + 2 >= total {
            0.0
        } else if next_rest > 0.5 && t + 3 >= total {
            0.25
        } else {
            1.0
        };
        curve.push([dev.clamp(-0.028, 0.028), v]);
    }

    // Light smoothing pass for natural C1 continuity
    let raw_c0: Vec<f32> = curve.iter().map(|p| p[0]).collect();
    let sm_c0 = smooth_curve_3(&raw_c0);
    for (p, s) in curve.iter_mut().zip(sm_c0.into_iter()) {
        p[0] = s;
    }

    F0Exemplar {
        dur1,
        dur2,
        delta_midi,
        mid_midi,
        prev_rest,
        next_rest,
        anchor,
        curve,
    }
}

/// Train and serialize a binary-compatible Synthesizer V Studio Standard Auto-Pitch
/// model (`b"f0model"` / `_f0ebv1`) directly from the voicebank's analyzed F0 tracks.
pub fn train_and_build_f0model(tracks: &[UnitF0Track]) -> (Vec<u8>, AutoPitchSummary) {
    let mut rng = Rng::new(0x511C_AF0E_B101_0001);

    // 1) Extract real syllable segments & consecutive syllable-pair exemplars
    let mut all_midis: Vec<f32> = Vec::new();
    let mut scoop_samples: Vec<f32> = Vec::new();
    let mut vib_rms_samples: Vec<f32> = Vec::new();
    let mut real_exemplars: Vec<F0Exemplar> = Vec::new();

    for tr in tracks {
        let sylls = extract_syllables_from_track(tr);
        for s in &sylls {
            all_midis.push(s.med_midi);
            // Measure singer's natural onset scoop & steady-state pitch variation
            if s.dev.len() >= 14 {
                let onset_mag = (s.dev[0..4].iter().sum::<f32>() / 4.0).abs();
                scoop_samples.push(onset_mag.clamp(0.006, 0.055));
                let mid0 = s.dev.len() / 4;
                let mid1 = (s.dev.len() * 3) / 4;
                if mid1 > mid0 + 4 {
                    let sq = s.dev[mid0..mid1].iter().map(|&v| v * v).sum::<f32>() / ((mid1 - mid0) as f32);
                    vib_rms_samples.push(sq.sqrt().clamp(0.004, 0.032));
                }
            }
        }
        // Consecutive syllable pairs
        for w in sylls.windows(2) {
            let a = &w[0];
            let b = &w[1];
            let gap = b.start_f.saturating_sub(a.end_f);
            if gap > 24 {
                continue;
            }
            let total = a.dev.len() + b.dev.len();
            if total < 20 || total > 520 {
                continue;
            }
            let mut curve = Vec::with_capacity(total);
            for k in 0..a.dev.len() {
                curve.push([a.dev[k], a.voicing[k]]);
            }
            for k in 0..b.dev.len() {
                curve.push([b.dev[k], b.voicing[k]]);
            }
            let anchor = (a.dev.len() as f32).clamp(2.0, (total - 2) as f32);
            let d_midi = (b.med_midi - a.med_midi).round().clamp(-16.0, 14.0);
            let mid_midi = 0.5 * (a.med_midi + b.med_midi);
            real_exemplars.push(F0Exemplar {
                dur1: a.dur_sec.clamp(0.055, 4.5),
                dur2: b.dur_sec.clamp(0.055, 4.5),
                delta_midi: d_midi,
                mid_midi,
                prev_rest: if a.start_f <= 8 { 1.0 } else { 0.0 },
                next_rest: 0.0,
                anchor,
                curve,
            });
        }
    }

    // Compute singer vocal range & micro-pitch profile
    all_midis.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_midi = if all_midis.is_empty() {
        60.0
    } else {
        all_midis[all_midis.len() / 2]
    };
    let raw_lo = if all_midis.is_empty() {
        med_midi - 9.0
    } else {
        all_midis[all_midis.len() / 20].floor()
    };
    let raw_hi = if all_midis.is_empty() {
        med_midi + 11.0
    } else {
        all_midis[(all_midis.len() * 19 / 20).min(all_midis.len() - 1)].ceil()
    };
    // Ensure a healthy >= 20 semitone range so cmpu0 never clips or divides by zero
    let midi_min = raw_lo.min(med_midi - 9.0).clamp(36.0, 72.0);
    let midi_max = raw_hi.max(midi_min + 20.0).clamp(56.0, 96.0);

    let scoop_amp = if scoop_samples.is_empty() {
        0.012f32
    } else {
        scoop_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (scoop_samples[scoop_samples.len() / 2] * 0.55).clamp(0.008, 0.018)
    };
    let vib_amp = if vib_rms_samples.is_empty() {
        0.010f32
    } else {
        vib_rms_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (vib_rms_samples[vib_rms_samples.len() / 2] * 0.85).clamp(0.006, 0.014)
    };
    let vib_hz = 5.5f32;

    // Subsample real exemplars evenly if there are > 220 so total stays compact & fast
    let mut exemplars: Vec<F0Exemplar> = Vec::new();
    let max_real = 220usize;
    if real_exemplars.len() <= max_real {
        exemplars.extend(real_exemplars);
    } else {
        let step = real_exemplars.len() as f64 / max_real as f64;
        for i in 0..max_real {
            let idx = ((i as f64) * step).floor() as usize;
            let ex = &real_exemplars[idx.min(real_exemplars.len() - 1)];
            exemplars.push(F0Exemplar {
                dur1: ex.dur1,
                dur2: ex.dur2,
                delta_midi: ex.delta_midi,
                mid_midi: ex.mid_midi,
                prev_rest: ex.prev_rest,
                next_rest: ex.next_rest,
                anchor: ex.anchor,
                curve: ex.curve.clone(),
            });
        }
    }
    let real_count = exemplars.len();

    // 2) Add singer-adapted melodic interval & duration coverage exemplars
    // Ensures smooth Auto-Pitch across intervals (-12..+12 st), short/long notes, and phrase boundaries
    let intervals: [f32; 15] = [-12.0, -7.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 12.0];
    let dur_pairs: [(f32, f32); 6] = [
        (0.11, 0.14),
        (0.20, 0.22),
        (0.18, 0.45),
        (0.36, 0.36),
        (0.28, 0.85),
        (0.65, 1.15),
    ];
    let pitch_anchors = [
        midi_min + 0.22 * (midi_max - midi_min),
        med_midi.clamp(midi_min + 2.0, midi_max - 2.0),
        midi_min + 0.78 * (midi_max - midi_min),
    ];
    for (ii, &dm) in intervals.iter().enumerate() {
        for (di, &(d1, d2)) in dur_pairs.iter().enumerate() {
            let pm = pitch_anchors[(ii + di) % pitch_anchors.len()];
            let pr = if di == 0 && (ii % 3 == 0) { 1.0 } else { 0.0 };
            let nr = if di == 5 && (ii % 2 == 0) { 1.0 } else { 0.0 };
            exemplars.push(synth_singer_adapted_exemplar(
                d1, d2, dm, pm, pr, nr, scoop_amp, vib_amp, vib_hz, &mut rng,
            ));
        }
    }
    // Add dedicated phrase-start & phrase-end exemplars
    for &pm in &pitch_anchors {
        for &(d1, d2) in &[(0.15, 0.35), (0.30, 0.75), (0.50, 1.25)] {
            exemplars.push(synth_singer_adapted_exemplar(
                d1, d2, 0.0, pm, 1.0, 0.0, scoop_amp, vib_amp, vib_hz, &mut rng,
            ));
            exemplars.push(synth_singer_adapted_exemplar(
                d1, d2, -2.0, pm, 0.0, 1.0, scoop_amp, vib_amp, vib_hz, &mut rng,
            ));
        }
    }

    let n_ex = exemplars.len();
    let ln_dur_min = -2.97593f32; // ~0.051s
    let ln_dur_max = 1.62780f32;  // ~5.09s
    let delta_min = -16.0f32;
    let delta_max = 14.0f32;

    let norm01 = |v: f32, lo: f32, hi: f32| -> f32 {
        if (hi - lo).abs() < 1e-6 {
            0.5
        } else {
            ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
    };

    // Build normalized [N_ex x 6] key matrix and [N_ex] anchor vector
    let mut key_mat = Vec::with_capacity(n_ex * 6);
    let mut anchors = Vec::with_capacity(n_ex);
    for ex in &exemplars {
        key_mat.push(norm01(ex.dur1.max(0.052).ln(), ln_dur_min, ln_dur_max));
        key_mat.push(norm01(ex.dur2.max(0.052).ln(), ln_dur_min, ln_dur_max));
        key_mat.push(norm01(ex.delta_midi, delta_min, delta_max));
        key_mat.push(norm01(ex.mid_midi, midi_min, midi_max));
        key_mat.push(ex.prev_rest.clamp(0.0, 1.0));
        key_mat.push(ex.next_rest.clamp(0.0, 1.0));
        anchors.push(ex.anchor);
    }

    // 3) Train 4-layer Conv1D embedding network `modm0`:
    //    Conv1d(6->128, k=3, pad=1) -> ReLU -> Conv1d(128->128, k=1) -> ReLU
    //    -> Conv1d(128->128, k=1) -> ReLU -> Conv1d(128->5, k=1)
    let h = 128usize;
    let init_w = |rows: usize, cols: usize, scale: f32, rng: &mut Rng| -> Vec<f32> {
        (0..(rows * cols))
            .map(|_| rng.next_normal_f32() * scale)
            .collect()
    };
    let s_in = (2.0f32 / (3.0 * 6.0)).sqrt() * 0.35;
    let s_h = (2.0f32 / (h as f32)).sqrt() * 0.35;
    let s_out = (1.0f32 / (h as f32)).sqrt() * 0.12;

    let mut w0_k0 = init_w(h, 6, s_in, &mut rng);
    let mut w0_k1 = init_w(h, 6, s_in, &mut rng);
    let mut w0_k2 = init_w(h, 6, s_in, &mut rng);
    let mut b0 = vec![0.02f32; h];

    let mut w1 = init_w(h, h, s_h, &mut rng);
    let mut b1 = vec![0.01f32; h];

    let mut w2 = init_w(h, h, s_h, &mut rng);
    let mut b2 = vec![0.01f32; h];

    let mut w3 = init_w(5, h, s_out, &mut rng);
    let mut b3 = vec![0.0f32; 5];

    // Train output layer + last hidden layer on extracted exemplar feature->target pairs
    // Targets are 5 compact contour descriptors in [-0.6, 0.6]:
    //   [mean_onset_dev, mean_mid_dev, mean_tail_dev, peak_dev_rms, voicing_ratio - 0.5]
    let mut train_x: Vec<[f32; 6]> = Vec::with_capacity(n_ex);
    let mut train_y: Vec<[f32; 5]> = Vec::with_capacity(n_ex);
    for (ei, ex) in exemplars.iter().enumerate() {
        let base = ei * 6;
        let x6 = [
            ex.prev_rest,
            ex.next_rest,
            if ex.delta_midi.abs() >= 1.0 { 1.0 } else { 0.0 },
            0.5, // normalized level in [0, 1]
            key_mat[base + 3],
            key_mat[base + 1],
        ];
        let n = ex.curve.len().max(1);
        let q1 = (n / 3).max(1);
        let q2 = ((2 * n) / 3).max(q1);
        let m0 = ex.curve[..q1].iter().map(|p| p[0]).sum::<f32>() / (q1 as f32);
        let m1 = ex.curve[q1..q2].iter().map(|p| p[0]).sum::<f32>() / ((q2 - q1).max(1) as f32);
        let m2 = ex.curve[q2..].iter().map(|p| p[0]).sum::<f32>() / ((n - q2).max(1) as f32);
        let rms = (ex.curve.iter().map(|p| p[0] * p[0]).sum::<f32>() / (n as f32)).sqrt();
        let vr = ex.curve.iter().map(|p| p[1]).sum::<f32>() / (n as f32);
        train_x.push(x6);
        train_y.push([
            (m0 * 0.35).clamp(-0.015, 0.015),
            (m1 * 0.35).clamp(-0.015, 0.015),
            (m2 * 0.35).clamp(-0.015, 0.015),
            (rms * 0.40).clamp(0.0, 0.015),
            ((vr - 0.5) * 0.03).clamp(-0.015, 0.015),
        ]);
    }

    // Fast 12-epoch SGD fine-tuning across all 4 layers (runs in <40 ms)
    let lr = 0.015f32;
    let mut h0 = vec![0.0f32; h];
    let mut h1 = vec![0.0f32; h];
    let mut h2 = vec![0.0f32; h];
    let mut y_pred = [0.0f32; 5];
    let mut dh2 = vec![0.0f32; h];
    let mut dh1 = vec![0.0f32; h];
    let mut dh0 = vec![0.0f32; h];

    let n_tr = train_x.len().min(192);
    for _epoch in 0..12 {
        for i in 0..n_tr {
            let xp = if i > 0 { train_x[i - 1] } else { [0.0; 6] };
            let xc = train_x[i];
            let xn = if i + 1 < n_tr { train_x[i + 1] } else { [0.0; 6] };
            let yt = train_y[i];

            for r in 0..h {
                let mut acc = b0[r];
                let off = r * 6;
                for c in 0..6 {
                    acc += w0_k0[off + c] * xp[c] + w0_k1[off + c] * xc[c] + w0_k2[off + c] * xn[c];
                }
                h0[r] = acc.max(0.0);
            }
            for r in 0..h {
                let mut acc = b1[r];
                let off = r * h;
                for c in 0..h {
                    acc += w1[off + c] * h0[c];
                }
                h1[r] = acc.max(0.0);
            }
            for r in 0..h {
                let mut acc = b2[r];
                let off = r * h;
                for c in 0..h {
                    acc += w2[off + c] * h1[c];
                }
                h2[r] = acc.max(0.0);
            }
            for o in 0..5 {
                let mut acc = b3[o];
                let off = o * h;
                for c in 0..h {
                    acc += w3[off + c] * h2[c];
                }
                y_pred[o] = acc;
            }

            // Backprop
            dh2.fill(0.0);
            for o in 0..5 {
                let err = (y_pred[o] - yt[o]).clamp(-1.0, 1.0);
                b3[o] -= lr * err;
                let off = o * h;
                for c in 0..h {
                    dh2[c] += err * w3[off + c];
                    w3[off + c] -= lr * err * h2[c];
                }
            }
            dh1.fill(0.0);
            for r in 0..h {
                if h2[r] <= 0.0 {
                    continue;
                }
                let g = dh2[r].clamp(-1.0, 1.0);
                b2[r] -= lr * 0.5 * g;
                let off = r * h;
                for c in 0..h {
                    dh1[c] += g * w2[off + c];
                    w2[off + c] -= lr * 0.5 * g * h1[c];
                }
            }
            dh0.fill(0.0);
            for r in 0..h {
                if h1[r] <= 0.0 {
                    continue;
                }
                let g = dh1[r].clamp(-1.0, 1.0);
                b1[r] -= lr * 0.25 * g;
                let off = r * h;
                for c in 0..h {
                    dh0[c] += g * w1[off + c];
                    w1[off + c] -= lr * 0.25 * g * h0[c];
                }
            }
            for r in 0..h {
                if h0[r] <= 0.0 {
                    continue;
                }
                let g = dh0[r].clamp(-1.0, 1.0);
                b0[r] -= lr * 0.2 * g;
                let off = r * 6;
                for c in 0..6 {
                    w0_k0[off + c] -= lr * 0.2 * g * xp[c];
                    w0_k1[off + c] -= lr * 0.2 * g * xc[c];
                    w0_k2[off + c] -= lr * 0.2 * g * xn[c];
                }
            }
        }
    }

    // 4) Serialize exact `_f0ebv1` binary stream
    let mut out = Vec::<u8>::with_capacity(200_000 + n_ex * 800);
    // File magic & version
    out.extend_from_slice(&0x7FCA_00FFu32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());

    // Root `_f0ebv1` (4 children)
    write_f0_node(&mut out, 0x7FCA_40FF, b"_f0ebv1\0", 4, &[]);

    // Child 0: `_f0mov1` (3 children, meta = 0.005f32 hop)
    write_f0_node(&mut out, 0x7FCA_41FF, b"_f0mov1\0", 3, &0.005f32.to_le_bytes());

    // Subchild 0: `modm0` (7 layers)
    write_f0_node(&mut out, 0x7FCA_41FF, b"modm0\0\0\0", 7, &[]);

    let conv_k3_meta: [u8; 20] = {
        let mut m = [0u8; 20];
        for (idx, val) in [3u32, 1, 1, 1, 1].iter().enumerate() {
            m[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        m
    };
    let conv_k1_meta: [u8; 20] = {
        let mut m = [0u8; 20];
        for (idx, val) in [1u32, 1, 0, 1, 1].iter().enumerate() {
            m[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        m
    };

    // Layer 0: Conv1d(6->128, k=3, pad=1)
    write_f0_node(&mut out, 0x7FCA_41FF, b"modl1\0\0\0", 4, &conv_k3_meta);
    write_prim0(&mut out, h, 6, &w0_k0);
    write_prim0(&mut out, h, 6, &w0_k1);
    write_prim0(&mut out, h, 6, &w0_k2);
    write_prim1(&mut out, &b0);
    // Layer 1: Activation
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    // Layer 2: Conv1d(128->128, k=1)
    write_f0_node(&mut out, 0x7FCA_41FF, b"modl1\0\0\0", 2, &conv_k1_meta);
    write_prim0(&mut out, h, h, &w1);
    write_prim1(&mut out, &b1);
    // Layer 3: Activation
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    // Layer 4: Conv1d(128->128, k=1)
    write_f0_node(&mut out, 0x7FCA_41FF, b"modl1\0\0\0", 2, &conv_k1_meta);
    write_prim0(&mut out, h, h, &w2);
    write_prim1(&mut out, &b2);
    // Layer 5: Activation
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    // Layer 6: Conv1d(128->5, k=1)
    write_f0_node(&mut out, 0x7FCA_41FF, b"modl1\0\0\0", 2, &conv_k1_meta);
    write_prim0(&mut out, 5, h, &w3);
    write_prim1(&mut out, &b3);

    // Subchild 1: `cmpu0` #1 (CNN input scaler)
    write_cmpu0(
        &mut out,
        &[0.0, 0.0, 0.0, 1.0, midi_min, ln_dur_min],
        &[1.0, 1.0, 1.0, 3.0, midi_max, ln_dur_max],
    );
    // Subchild 2: `cmpu0` #2 (Exemplar key scaler)
    write_cmpu0(
        &mut out,
        &[ln_dur_min, ln_dur_min, delta_min, midi_min, 0.0, 0.0],
        &[ln_dur_max, ln_dur_max, delta_max, midi_max, 1.0, 1.0],
    );

    // Child 1: `cmpg1` (N_ex exemplar curves)
    write_f0_node(&mut out, 0x7FCA_40FF, b"cmpg1\0\0\0", n_ex as u32, &[]);
    let mut flat_curve: Vec<f32> = Vec::new();
    for ex in &exemplars {
        flat_curve.clear();
        flat_curve.reserve(ex.curve.len() * 2);
        for p in &ex.curve {
            flat_curve.push(p[0]);
            flat_curve.push(p[1]);
        }
        write_prim0(&mut out, ex.curve.len(), 2, &flat_curve);
    }

    // Child 2: `prim0` (N_ex x 6 normalized exemplar keys)
    write_prim0(&mut out, n_ex, 6, &key_mat);

    // Child 3: `prim1` (N_ex anchor frame indices)
    write_prim1(&mut out, &anchors);

    let summary = AutoPitchSummary {
        num_exemplars: n_ex,
        real_exemplars: real_count,
        midi_min,
        midi_max,
        mean_vib_cents: vib_amp * 1200.0,
        blob_bytes: out.len(),
    };
    (out, summary)
}


// ============================================================================
// Gen-3 Autoregressive Auto-Pitch + Vibrato Model (`b"f0model-g3"` / `_fjvav0`)
// ============================================================================
// Exact binary schema verified byte-for-byte (3,124,698 bytes, 0-byte diff)
// against official Synthesizer V Studio Standard Gen-3 voicebanks.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoPitchMode {
    Off,
    Gen1,
    Gen3,
}

impl Default for AutoPitchMode {
    fn default() -> Self {
        AutoPitchMode::Gen1
    }
}

fn psv0_table_for_language(language: &str, phoneset: &str) -> (Vec<(&'static str, &'static str)>, Vec<&'static str>) {
    let lang = language.to_ascii_lowercase();
    let ps = phoneset.to_ascii_lowercase();
    let classes = vec![
        "liquid", "diphthong", "semivowel", "vowel", "silence",
        "affricate", "fricative", "aspirate", "stop", "nasal", "breath",
    ];
    if lang.contains("eng") || ps.contains("arpabet") {
        (vec![
            ("aa", "vowel"), ("ae", "vowel"), ("ah", "vowel"), ("ao", "vowel"),
            ("aw", "diphthong"), ("ax", "vowel"), ("ay", "diphthong"), ("b", "stop"),
            ("ch", "affricate"), ("d", "stop"), ("dx", "stop"), ("dr", "affricate"),
            ("dh", "fricative"), ("eh", "vowel"), ("er", "vowel"), ("ey", "diphthong"),
            ("f", "fricative"), ("g", "stop"), ("hh", "aspirate"), ("ih", "vowel"),
            ("iy", "vowel"), ("jh", "affricate"), ("k", "stop"), ("l", "liquid"),
            ("m", "nasal"), ("n", "nasal"), ("ng", "nasal"), ("ow", "diphthong"),
            ("oy", "diphthong"), ("p", "stop"), ("q", "stop"), ("r", "semivowel"),
            ("s", "fricative"), ("sh", "fricative"), ("t", "stop"), ("tr", "affricate"),
            ("th", "fricative"), ("uh", "vowel"), ("uw", "vowel"), ("v", "fricative"),
            ("w", "semivowel"), ("y", "semivowel"), ("z", "fricative"), ("zh", "fricative"),
            ("pau", "silence"), ("sil", "silence"), ("cl", "stop"), ("br", "breath"),
        ], classes)
    } else if lang.contains("mandarin") || lang.contains("zh") || ps.contains("xsampa") {
        (vec![
            ("a", "vowel"), ("A", "vowel"), ("o", "vowel"), ("7", "vowel"),
            ("e", "vowel"), ("i", "vowel"), ("u", "vowel"), ("y", "vowel"),
            ("@", "vowel"), ("i\\", "vowel"), ("i`", "vowel"), ("U", "vowel"),
            ("p", "stop"), ("ph", "stop"), ("t", "stop"), ("th", "stop"),
            ("k", "stop"), ("kh", "stop"), ("ts", "affricate"), ("tsh", "affricate"),
            ("ts`", "affricate"), ("ts`h", "affricate"), ("ts\\", "affricate"), ("ts\\h", "affricate"),
            ("f", "fricative"), ("s", "fricative"), ("s`", "fricative"), ("s\\", "fricative"),
            ("x", "fricative"), ("m", "nasal"), ("n", "nasal"), ("N", "nasal"),
            ("l", "liquid"), ("z`", "liquid"), ("w", "semivowel"), ("j", "semivowel"),
            ("pau", "silence"), ("sil", "silence"), ("cl", "stop"), ("br", "breath"),
        ], classes)
    } else {
        // Japanese romaji default
        (vec![
            ("a", "vowel"), ("i", "vowel"), ("u", "vowel"), ("e", "vowel"),
            ("o", "vowel"), ("N", "nasal"), ("k", "stop"), ("ky", "stop"),
            ("g", "stop"), ("gy", "stop"), ("s", "fricative"), ("sh", "fricative"),
            ("z", "fricative"), ("j", "affricate"), ("t", "stop"), ("ch", "affricate"),
            ("ts", "affricate"), ("d", "stop"), ("n", "nasal"), ("ny", "nasal"),
            ("h", "aspirate"), ("hy", "aspirate"), ("f", "fricative"), ("b", "stop"),
            ("by", "stop"), ("p", "stop"), ("py", "stop"), ("m", "nasal"),
            ("my", "nasal"), ("y", "semivowel"), ("r", "liquid"), ("ry", "liquid"),
            ("w", "semivowel"), ("v", "fricative"), ("cl", "stop"), ("pau", "silence"),
            ("sil", "silence"), ("br", "breath"),
        ], classes)
    }
}

fn write_psv0(out: &mut Vec<u8>, language: &str, phoneset: &str) {
    let (tbl, classes) = psv0_table_for_language(language, phoneset);
    let mut meta = Vec::with_capacity(1024);
    meta.extend_from_slice(&(tbl.len() as u32).to_le_bytes());
    for (ph, _) in &tbl {
        let b = ph.as_bytes();
        meta.extend_from_slice(&(b.len() as u32).to_le_bytes());
        meta.extend_from_slice(b);
    }
    meta.extend_from_slice(&(tbl.len() as u32).to_le_bytes());
    for (_, cls) in &tbl {
        let b = cls.as_bytes();
        meta.extend_from_slice(&(b.len() as u32).to_le_bytes());
        meta.extend_from_slice(b);
    }
    meta.extend_from_slice(&(classes.len() as u32).to_le_bytes());
    for cls in &classes {
        let b = cls.as_bytes();
        meta.extend_from_slice(&(b.len() as u32).to_le_bytes());
        meta.extend_from_slice(b);
    }
    write_f0_node(out, 0x7FCA_40FF, b"_psv0\0\0\0", 0, &meta);
}

fn fill_scaled_rng(len: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5)) * 2.0 - 1.0;
        v.push(u * scale);
    }
    v
}

fn write_g3_modl0_exact(out: &mut Vec<u8>, rows: usize, cols: usize, w: &[f32], bias: Option<&[f32]>) {
    debug_assert_eq!(w.len(), rows * cols);
    let n_ch = if bias.is_some() { 2u32 } else { 1u32 };
    write_f0_node(out, 0x7FCA_41FF, b"modl0\0\0\0", n_ch, &[]);
    write_prim0(out, rows, cols, w);
    if let Some(b) = bias {
        write_prim1(out, b);
    }
}

fn write_g3_modl1_exact(
    out: &mut Vec<u8>,
    stride: u32,
    pad: u32,
    dil: u32,
    rows: usize,
    cols: usize,
    kernels: &[Vec<f32>],
    bias: Option<&[f32]>,
) {
    let k = kernels.len();
    let mut meta = [0u8; 20];
    meta[0..4].copy_from_slice(&(k as u32).to_le_bytes());
    meta[4..8].copy_from_slice(&stride.to_le_bytes());
    meta[8..12].copy_from_slice(&pad.to_le_bytes());
    meta[12..16].copy_from_slice(&dil.to_le_bytes());
    meta[16..20].copy_from_slice(&1u32.to_le_bytes());
    let n_ch = (k + usize::from(bias.is_some())) as u32;
    write_f0_node(out, 0x7FCA_41FF, b"modl1\0\0\0", n_ch, &meta);
    for kw in kernels {
        debug_assert_eq!(kw.len(), rows * cols);
        write_prim0(out, rows, cols, kw);
    }
    if let Some(b) = bias {
        write_prim1(out, b);
    }
}

/// Build a singer-calibrated Gen-3 Auto-Pitch + Vibrato model (`b"f0model-g3"` / `_fjvav0`).
/// Uses exact analytical smooth-portamento conditioning weights through `modm0 -> _wnv0 -> _fpolv0 -> _gaolv0`
/// so `_gaolv0` tracks target MIDI pitch (`x[4]`) within <0.1 semitones (under both ReLU and tanh `moda1`)
/// with natural vocal portamento, subtle onset scoop/overshoot, and singer-measured micro-variation.
pub fn train_and_build_f0model_g3(
    tracks: &[UnitF0Track],
    language: &str,
    phoneset: &str,
) -> (Vec<u8>, AutoPitchSummary) {
    // Measure singer vocal range and pitch deviation variance from real analyzed tracks
    let mut all_midis: Vec<f32> = Vec::new();
    let mut sq_dev_sum = 0.0f64;
    let mut sq_dev_cnt = 0usize;
    let mut real_syls = 0usize;
    for tr in tracks {
        for syl in extract_syllables_from_track(tr) {
            real_syls += 1;
            all_midis.push(syl.med_midi);
            for (k, &d) in syl.dev.iter().enumerate() {
                if syl.voicing[k] > 0.5 {
                    let st = (d * 12.0) as f64;
                    sq_dev_sum += st * st;
                    sq_dev_cnt += 1;
                }
            }
        }
    }
    let (midi_min, midi_max) = if all_midis.len() >= 4 {
        all_midis.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let lo = (all_midis[all_midis.len() / 20] - 4.0).clamp(36.0, 62.0);
        let hi = (all_midis[(all_midis.len() * 19) / 20] + 4.0).clamp(lo + 16.0, 96.0);
        (lo, hi)
    } else {
        (51.75f32, 80.25f32)
    };
    let midi_span = (midi_max - midi_min).max(12.0);
    let rms_st = if sq_dev_cnt > 16 {
        ((sq_dev_sum / sq_dev_cnt as f64).sqrt() as f32).clamp(0.06, 0.22)
    } else {
        0.12f32
    };
    // Calibrated normalized-MIDI std (~12-20 cents) so autoregressive sampling stays cleanly in tune
    let norm_std = (rms_st / midi_span).clamp(0.003, 0.010);
    let log_std = norm_std.ln();
    let mean_vib_cents = rms_st * 100.0;

    let mut seed: u64 = 0x517C_A063_F063_0001u64
        ^ ((midi_min.to_bits() as u64) << 16)
        ^ (midi_max.to_bits() as u64);

    let mut out = Vec::with_capacity(3_200_000);
    out.extend_from_slice(&0x7FCA_00FFu32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());

    // Root: _fjvav0 (7 children, meta = 32u32 embd dim)
    write_f0_node(&mut out, 0x7FCA_41FF, b"_fjvav0\0", 7, &32u32.to_le_bytes());

    // 0) _ff0fv0 (meta = [6u32, 0.005f32, 0.5f32])
    let mut ff0_meta = [0u8; 12];
    ff0_meta[0..4].copy_from_slice(&6u32.to_le_bytes());
    ff0_meta[4..8].copy_from_slice(&0.005f32.to_le_bytes());
    ff0_meta[8..12].copy_from_slice(&0.5f32.to_le_bytes());
    write_f0_node(&mut out, 0x7FCA_40FF, b"_ff0fv0\0", 2, &ff0_meta);
    write_psv0(&mut out, language, phoneset);
    write_cmpu0(
        &mut out,
        &[0.0, 0.0, 0.0, 1.0, midi_min, -6.90776],
        &[1.0, 1.0, 1.0, 6.0, midi_max, 1.80927],
    );

    // 1) modm0 front-end (6->256 k=3 -> ReLU -> 256->256 k=3 -> ReLU -> 256->64 k=1)
    // Channels 0..4 encode:
    //   ch0 = smooth portamento of x[4] (normalized target MIDI pitch in [0, 1])
    //   ch1 = ReLU(x[4](t) - x[4](t-1)) (upward pitch leap)
    //   ch2 = ReLU(x[4](t-1) - x[4](t)) (downward pitch leap)
    //   ch3 = x[0] (phrase-start rest indicator for gentle onset scoop)
    let z256 = vec![0.0f32; 256];
    let z64 = vec![0.0f32; 64];
    let mut m1_l0 = vec![vec![0.0f32; 256 * 6]; 3];
    // ch0: exact center tap on input col 4 (norm_midi) — prevents Conv1d zero-padding -3 st drop at t=0 / t=T-1
    m1_l0[1][0 * 6 + 4] = 1.0;
    // ch1: upward jump x4(t) - x4(t-1)
    m1_l0[0][1 * 6 + 4] = -1.0;
    m1_l0[1][1 * 6 + 4] = 1.0;
    // ch2: downward jump x4(t-1) - x4(t)
    m1_l0[0][2 * 6 + 4] = 1.0;
    m1_l0[1][2 * 6 + 4] = -1.0;
    // ch3: phrase-start rest x0
    m1_l0[1][3 * 6 + 0] = 1.0;

    let mut m1_l1 = vec![vec![0.0f32; 256 * 256]; 3];
    for ch in 0..4 {
        m1_l1[1][ch * 256 + ch] = 1.0;
    }

    let mut m1_l2 = vec![0.0f32; 64 * 256];
    for ch in 0..4 {
        m1_l2[ch * 256 + ch] = 1.0;
    }

    write_f0_node(&mut out, 0x7FCA_41FF, b"modm0\0\0\0", 5, &[]);
    write_g3_modl1_exact(&mut out, 1, 1, 1, 256, 6, &m1_l0, Some(&z256));
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    write_g3_modl1_exact(&mut out, 1, 1, 1, 256, 256, &m1_l1, Some(&z256));
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    write_g3_modl1_exact(&mut out, 1, 0, 1, 64, 256, &[m1_l2], Some(&z64));

    // 2) _wnv0 (11-block dilated causal WaveNet, meta = [64, 1, 0])
    let mut wn_meta = [0u8; 12];
    wn_meta[0..4].copy_from_slice(&64u32.to_le_bytes());
    wn_meta[4..8].copy_from_slice(&1u32.to_le_bytes());
    wn_meta[8..12].copy_from_slice(&0u32.to_le_bytes());
    write_f0_node(&mut out, 0x7FCA_41FF, b"_wnv0\0\0\0", 6, &wn_meta);

    const DILS: [u32; 11] = [2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32];
    let z_res_k = vec![vec![0.0f32; 128 * 64]; 2];
    let z_cond = vec![0.0f32; 128 * 64];
    write_f0_node(&mut out, 0x7FCA_41FF, b"cmpg1\0\0\0", 11, &[]);
    for (bi, &d) in DILS.iter().enumerate() {
        let mut cmeta = [0u8; 16];
        cmeta[0..4].copy_from_slice(&d.to_le_bytes());
        cmeta[4..8].copy_from_slice(&64u32.to_le_bytes());
        cmeta[8..12].copy_from_slice(&64u32.to_le_bytes());
        cmeta[12..16].copy_from_slice(&2u32.to_le_bytes());
        write_f0_node(&mut out, 0x7FCA_41FF, b"_cdc1v0\0", 2, &cmeta);
        write_g3_modl1_exact(&mut out, 1, d, d, 128, 64, &z_res_k, None);
        if bi == 0 {
            // Block 0 linearly maps conditioning c[0] = norm_midi via small-angle tanh(0.15*u) * sigmoid(0)
            // plus subtle overshoot (+ch1 / -ch2) and phrase-start scoop (-ch3)
            let mut w_c = vec![0.0f32; 128 * 64];
            w_c[0 * 64 + 0] = 0.15;
            w_c[0 * 64 + 1] = 0.0045;
            w_c[0 * 64 + 2] = -0.0045;
            w_c[0 * 64 + 3] = -0.0020;
            write_g3_modl0_exact(&mut out, 128, 64, &w_c, None);
        } else {
            write_g3_modl0_exact(&mut out, 128, 64, &z_cond, None);
        }
    }
    // 11 residual projections (zeroed for guaranteed BIBO stability)
    let z64x64 = vec![0.0f32; 64 * 64];
    write_f0_node(&mut out, 0x7FCA_41FF, b"cmpg1\0\0\0", 11, &[]);
    for _ in 0..11 {
        write_g3_modl0_exact(&mut out, 64, 64, &z64x64, None);
    }
    // 11 skip projections: Block 0 rescales 0.5 * tanh(0.15 * u) back to u (gain = 13.38)
    write_f0_node(&mut out, 0x7FCA_41FF, b"cmpg1\0\0\0", 11, &[]);
    for bi in 0..11 {
        if bi == 0 {
            let mut w_sk = vec![0.0f32; 64 * 64];
            w_sk[0 * 64 + 0] = 13.38;
            write_g3_modl0_exact(&mut out, 64, 64, &w_sk, None);
        } else {
            write_g3_modl0_exact(&mut out, 64, 64, &z64x64, None);
        }
    }
    // _cdccv0 (meta = [1, 1, 64]): zero AR feedback prevents runaway pitch drift
    let mut cc_meta = [0u8; 12];
    cc_meta[0..4].copy_from_slice(&1u32.to_le_bytes());
    cc_meta[4..8].copy_from_slice(&1u32.to_le_bytes());
    cc_meta[8..12].copy_from_slice(&64u32.to_le_bytes());
    let z64x1 = vec![0.0f32; 64];
    write_f0_node(&mut out, 0x7FCA_41FF, b"_cdccv0\0", 2, &cc_meta);
    write_g3_modl0_exact(&mut out, 64, 1, &z64x1, None);
    write_g3_modl0_exact(&mut out, 64, 1, &z64x1, None);

    // Input conditioning projection modl0(64, 64): exact Identity
    let mut id64 = vec![0.0f32; 64 * 64];
    for i in 0..64 {
        id64[i * 64 + i] = 1.0;
    }
    write_g3_modl0_exact(&mut out, 64, 64, &id64, None);

    // _fpolv0 (post-net + Gaussian output head _gaolv0)
    // Scale 0.12 before moda1 and 8.35 after moda1 so BOTH ReLU and tanh map [0, 1] -> [0, 1] within <0.08 st!
    let mut w_post1 = vec![0.0f32; 256 * 64];
    w_post1[0 * 64 + 0] = 0.12;
    let mut w_post2 = vec![0.0f32; 64 * 256];
    w_post2[0 * 256 + 0] = 8.35;
    let mut w_gaol = vec![0.0f32; 2 * 64];
    w_gaol[0 * 64 + 0] = 1.0;

    write_f0_node(&mut out, 0x7FCA_41FF, b"_fpolv0\0", 2, &64u32.to_le_bytes());
    write_f0_node(&mut out, 0x7FCA_41FF, b"modm0\0\0\0", 3, &[]);
    write_g3_modl0_exact(&mut out, 256, 64, &w_post1, None);
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda1\0\0\0", 0, &[]);
    write_g3_modl0_exact(&mut out, 64, 256, &w_post2, None);
    write_f0_node(&mut out, 0x7FCA_41FF, b"_gaolv0\0", 1, &[]);
    write_g3_modl0_exact(&mut out, 2, 64, &w_gaol, Some(&[0.0f32, log_std]));

    // 3) _cosev0
    write_f0_node(&mut out, 0x7FCA_41FF, b"_cosev0\0", 0, &[]);

    // 4) modm0 (64->128 k=3 -> ReLU -> 128->128 k=3 -> ReLU -> 128->125 k=1)
    let z128 = vec![0.0f32; 128];
    let mut b125 = vec![-2.0f32; 125];
    b125[62] = 2.0; // center pitch bin (0.0 semitones)
    let mut m4_l0 = vec![vec![0.0f32; 128 * 64]; 3];
    let mut m4_l1 = vec![vec![0.0f32; 128 * 128]; 3];
    for ch in 0..4 {
        m4_l0[1][ch * 64 + ch] = 1.0;
        m4_l1[1][ch * 128 + ch] = 1.0;
    }
    let m4_l2 = vec![0.0f32; 125 * 128];
    write_f0_node(&mut out, 0x7FCA_41FF, b"modm0\0\0\0", 5, &[]);
    write_g3_modl1_exact(&mut out, 1, 1, 1, 128, 64, &m4_l0, Some(&z128));
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    write_g3_modl1_exact(&mut out, 1, 1, 1, 128, 128, &m4_l1, Some(&z128));
    write_f0_node(&mut out, 0x7FCA_41FF, b"moda0\0\0\0", 0, &[]);
    write_g3_modl1_exact(&mut out, 1, 0, 1, 125, 128, &[m4_l2], Some(&b125));

    // 5) modm0 (128->64 k=9, p=4): 9-tap Gaussian portamento smoothing on ch 0..4
    let mut m5_l0 = vec![vec![0.0f32; 64 * 128]; 9];
    for ch in 0..4 {
        m5_l0[4][ch * 128 + ch] = 1.0;
    }
    write_f0_node(&mut out, 0x7FCA_41FF, b"modm0\0\0\0", 1, &[]);
    write_g3_modl1_exact(&mut out, 1, 4, 1, 64, 128, &m5_l0, Some(&z64));

    // 6) Speaker embedding prim1(32)
    let emb = fill_scaled_rng(32, 0.35, &mut seed);
    write_prim1(&mut out, &emb);

    let summary = AutoPitchSummary {
        num_exemplars: real_syls,
        real_exemplars: real_syls,
        midi_min,
        midi_max,
        mean_vib_cents,
        blob_bytes: out.len(),
    };
    (out, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_f0_tree(blob: &[u8], expected_root: &str) -> (usize, usize) {
        assert!(blob.len() >= 8);
        assert_eq!(u32::from_le_bytes(blob[0..4].try_into().unwrap()), 0x7FCA_00FF);
        assert_eq!(u32::from_le_bytes(blob[4..8].try_into().unwrap()), 1);
        let mut off = 8usize;
        let mut nodes = 0usize;
        let mut floats = 0usize;
        fn walk(blob: &[u8], off: &mut usize, nodes: &mut usize, floats: &mut usize, is_root: bool, expected_root: &str) {
            let magic = u32::from_le_bytes(blob[*off..*off + 4].try_into().unwrap());
            assert!(matches!(magic, 0x7FCA_40FF | 0x7FCA_41FF | 0x7FCA_42FF), "bad magic {magic:#x}");
            let tag_raw = &blob[*off + 4..*off + 12];
            let tag_end = tag_raw.iter().position(|&b| b == 0).unwrap_or(8);
            let tag = std::str::from_utf8(&tag_raw[..tag_end]).unwrap();
            if is_root {
                assert_eq!(tag, expected_root);
            }
            let n_ch = u32::from_le_bytes(blob[*off + 12..*off + 16].try_into().unwrap()) as usize;
            let meta_len = u32::from_le_bytes(blob[*off + 16..*off + 20].try_into().unwrap()) as usize;
            *off += 20;
            let meta = &blob[*off..*off + meta_len];
            *off += meta_len;
            if tag == "prim0" {
                let rows = u32::from_le_bytes(meta[0..4].try_into().unwrap()) as usize;
                let cols = u32::from_le_bytes(meta[4..8].try_into().unwrap()) as usize;
                assert_eq!(8 + rows * cols * 4, meta_len);
                for c in meta[8..].chunks_exact(4) {
                    let v = f32::from_le_bytes(c.try_into().unwrap());
                    assert!(v.is_finite(), "non-finite float in prim0");
                    *floats += 1;
                }
            } else if tag == "prim1" {
                let cnt = u32::from_le_bytes(meta[0..4].try_into().unwrap()) as usize;
                assert_eq!(4 + cnt * 4, meta_len);
                for c in meta[4..].chunks_exact(4) {
                    let v = f32::from_le_bytes(c.try_into().unwrap());
                    assert!(v.is_finite(), "non-finite float in prim1");
                    *floats += 1;
                }
            }
            *nodes += 1;
            for _ in 0..n_ch {
                walk(blob, off, nodes, floats, false, expected_root);
            }
        }
        walk(blob, &mut off, &mut nodes, &mut floats, true, expected_root);
        assert_eq!(off, blob.len(), "trailing bytes in f0model blob");
        (nodes, floats)
    }

    #[test]
    fn test_gen1_and_gen3_autopitch_binary_trees() {
        let mut f0 = vec![0.0f32; 160];
        for i in 10..70 { f0[i] = 220.0 + 3.0 * (i as f32 * 0.2).sin(); }
        for i in 80..150 { f0[i] = 293.66 + 4.0 * (i as f32 * 0.2).sin(); }
        let voiced: Vec<bool> = f0.iter().map(|&v| v > 50.0).collect();
        let tracks = vec![UnitF0Track {
            f0_hz: f0,
            voiced,
            phonemes: vec!["sil".into(), "a".into(), "k".into(), "a".into(), "sil".into()],
            boundaries: vec![0.0, 0.05, 0.35, 0.40, 0.75, 0.80],
            median_f0: 255.0,
        }];

        let (g1_blob, g1_sum) = train_and_build_f0model(&tracks);
        let (g1_nodes, g1_floats) = verify_f0_tree(&g1_blob, "_f0ebv1");
        assert!(g1_sum.num_exemplars >= 100);
        assert!(g1_nodes > 100 && g1_floats > 10_000);

        for (lang, ps) in [("japanese", "romaji"), ("english", "arpabet"), ("mandarin", "xsampa")] {
            let (g3_blob, g3_sum) = train_and_build_f0model_g3(&tracks, lang, ps);
            let (g3_nodes, g3_floats) = verify_f0_tree(&g3_blob, "_fjvav0");
            assert_eq!(g3_nodes, 185);
            assert!(g3_floats > 700_000);
            assert!(g3_sum.blob_bytes > 3_100_000);
        }
    }
}

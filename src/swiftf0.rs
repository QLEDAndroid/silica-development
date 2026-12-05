use crate::dsp::{HOP_SEC, SAMPLE_RATE};
use ort::session::Session;
use ort::value::Tensor;
use std::sync::{Mutex, OnceLock};

static SWIFTF0_ONNX_BYTES: &[u8] = include_bytes!("../models/f0_estimator.onnx");
static SWIFTF0_SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

fn get_session() -> Result<&'static Mutex<Session>, String> {
    let res = SWIFTF0_SESSION.get_or_init(|| {
        let sess = Session::builder()
            .map_err(|e| format!("ORT builder error: {e}"))?
            .commit_from_memory(SWIFTF0_ONNX_BYTES)
            .map_err(|e| format!("ORT load embedded SwiftF0 error: {e}"))?;
        Ok(Mutex::new(sess))
    });
    match res {
        Ok(m) => Ok(m),
        Err(e) => Err(e.clone()),
    }
}

fn resample_44k_to_16k(x: &[f32]) -> Vec<f32> {
    if x.len() < 4 {
        return vec![0.0f32; 256];
    }
    let ratio = SAMPLE_RATE as f64 / 16000.0;
    let out_len = ((x.len() as f64) / ratio).round().max(256.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(x.len().saturating_sub(2));
        let frac = (pos - idx as f64) as f32;
        out.push(x[idx] * (1.0 - frac) + x[idx + 1] * frac);
    }
    out
}

pub fn estimate_f0_swiftf0(
    x: &[f32],
    n_frames: usize,
    v_mask: &[bool],
    f0_min: f64,
    f0_max: f64,
) -> Result<Vec<f32>, String> {
    let audio_16k = resample_44k_to_16k(x);
    let n_in = audio_16k.len();
    let input_tensor = Tensor::from_array(([1usize, n_in], audio_16k))
        .map_err(|e| format!("SwiftF0 tensor error: {e}"))?;

    let sess_mtx = get_session()?;
    let mut sess = sess_mtx
        .lock()
        .map_err(|_| "SwiftF0 session mutex poisoned".to_string())?;
    let outputs = sess
        .run(ort::inputs![input_tensor])
        .map_err(|e| format!("SwiftF0 inference error: {e}"))?;

    let (_p_shape, pitch_hz) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("SwiftF0 pitch extract error: {e}"))?;
    let (_c_shape, conf) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("SwiftF0 conf extract error: {e}"))?;

    let m_frames = pitch_hz.len().min(conf.len());
    if m_frames == 0 {
        return Err("SwiftF0 returned 0 frames".into());
    }

    // Exact SwiftF0 frame alignment with linear interpolation (no 16ms stair-step!)
    // Returns 0.0 on unvoiced/low-confidence frames so dsp.rs cleanly gates v_mask before filling fallback F0!
    let mut out_f0 = vec![0.0f32; n_frames];
    for fi in 0..n_frames {
        if !v_mask[fi] {
            continue;
        }
        let t_sec = fi as f64 * HOP_SEC;
        let idx_f = ((t_sec * 16000.0 - 127.5) / 256.0).clamp(0.0, (m_frames - 1) as f64);
        let k0 = idx_f.floor() as usize;
        let k1 = (k0 + 1).min(m_frames - 1);
        let frac = (idx_f - k0 as f64) as f32;
        let c0 = conf[k0];
        let c1 = conf[k1];
        let hz0 = pitch_hz[k0];
        let hz1 = pitch_hz[k1];
        let ok0 = c0 >= 0.85 && hz0 >= f0_min as f32 && hz0 <= f0_max as f32;
        let ok1 = c1 >= 0.85 && hz1 >= f0_min as f32 && hz1 <= f0_max as f32;
        if ok0 && ok1 {
            out_f0[fi] = hz0 * (1.0 - frac) + hz1 * frac;
        } else if ok0 {
            out_f0[fi] = hz0;
        } else if ok1 {
            out_f0[fi] = hz1;
        }
    }
    Ok(out_f0)
}

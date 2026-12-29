use std::ffi::c_void;
use std::os::raw::{c_float, c_int};

#[link(name = "silica_llsm", kind = "static")]
extern "C" {
    fn silica_free(ptr: *mut c_void);

    fn silica_pyin(
        x: *const c_float,
        nx: c_int,
        fs: c_float,
        nhop: c_int,
        fmin: c_float,
        fmax: c_float,
        bias: c_float,
        out_f0: *mut *mut c_float,
        out_nfrm: *mut c_int,
    ) -> c_int;

    fn silica_llsm_analyze(
        x: *const c_float,
        nx: c_int,
        fs: c_float,
        f0: *const c_float,
        nfrm: c_int,
        thop: c_float,
        rel_winsize: c_float,
        maxnhar: c_int,
        maxnhar_e: c_int,
        npsd: c_int,
        lip_radius: c_float,
        nchannel: c_int,
        chanfreq: *const c_float,
        nfft_l1: c_int,
        f0_refine: c_int,
        out_res: *mut *mut c_float,
    ) -> *mut c_void;

    fn silica_llsm_chunk_free(chunk: *mut c_void);
    fn silica_llsm_chunk_nfrm(chunk: *mut c_void) -> c_int;

    fn silica_llsm_frame_get(
        chunk: *mut c_void,
        idx: c_int,
        out_f0: *mut c_float,
        out_rd: *mut c_float,
        out_nhar: *mut c_int,
        out_vsphse: *mut c_float,
        max_vsphse: c_int,
        out_nvsphse: *mut c_int,
        out_vtmagn: *mut c_float,
        max_vtmagn: c_int,
        out_nvtmagn: *mut c_int,
        out_psd: *mut c_float,
        max_psd: c_int,
        out_npsd: *mut c_int,
        out_edc: *mut c_float,
        max_edc: c_int,
        out_nedc: *mut c_int,
        out_eenv_ampl: *mut c_float,
        out_eenv_phse: *mut c_float,
        max_ch: c_int,
        max_nhar_e: c_int,
        out_nhar_e: *mut c_int,
    ) -> c_int;

    fn silica_llsm_encode_all(
        chunk: *mut c_void,
        order_spec: c_int,
        order_bap: c_int,
        out_buf: *mut c_float,
        max_frames: c_int,
    ) -> c_int;

    fn silica_llsm_chunk_new(
        nfrm: c_int,
        thop: c_float,
        fnyq: c_float,
        maxnhar: c_int,
        maxnhar_e: c_int,
        npsd: c_int,
        nspec: c_int,
        lip_radius: c_float,
        nchannel: c_int,
        chanfreq: *const c_float,
    ) -> *mut c_void;

    fn silica_llsm_chunk_set(
        chunk: *mut c_void,
        idx: c_int,
        f0: c_float,
        rd: c_float,
        vtmagn: *const c_float,
        nspec: c_int,
        vsphse: *const c_float,
        nhar: c_int,
        psd: *const c_float,
        npsd: c_int,
        edc: *const c_float,
        nchannel: c_int,
        eenv_ampl: *const c_float,
        eenv_phse: *const c_float,
        nhar_e: c_int,
    ) -> c_int;

    fn silica_llsm_synthesize(
        chunk: *mut c_void,
        fs: c_float,
        out_y: *mut *mut c_float,
        out_ny: *mut c_int,
    ) -> c_int;
}

/// Safe RAII wrapper around an opaque `llsm_chunk*`.
pub struct LlsmChunk {
    ptr: *mut c_void,
}

impl Drop for LlsmChunk {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { silica_llsm_chunk_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Extracted Layer-1 LLSM frame data.
#[derive(Clone, Debug)]
pub struct LlsmFrameData {
    pub f0: f32,
    pub rd: f32,
    pub nhar: usize,
    pub vsphse: Vec<f32>,
    pub vtmagn: Vec<f32>,
    pub psd: Vec<f32>,
    pub edc: Vec<f32>,
    pub eenv_ampl: Vec<f32>,
    pub eenv_phse: Vec<f32>,
    pub nchannel: usize,
    pub nhar_e: usize,
}

/// Run libpyin F0 estimation on mono audio `x`.
pub fn pyin_f0(
    x: &[f32],
    fs: f32,
    nhop: usize,
    fmin: f32,
    fmax: f32,
    bias: f32,
) -> Result<Vec<f32>, String> {
    if x.is_empty() || fs <= 0.0 || nhop == 0 {
        return Err("pyin_f0: invalid input".to_string());
    }
    let mut out_f0: *mut c_float = std::ptr::null_mut();
    let mut out_nfrm: c_int = 0;
    let rc = unsafe {
        silica_pyin(
            x.as_ptr(),
            x.len() as c_int,
            fs,
            nhop as c_int,
            fmin,
            fmax,
            bias,
            &mut out_f0,
            &mut out_nfrm,
        )
    };
    if rc != 0 || out_f0.is_null() || out_nfrm <= 0 {
        if !out_f0.is_null() {
            unsafe { silica_free(out_f0 as *mut c_void) };
        }
        return Err("silica_pyin failed".to_string());
    }
    let f0 = unsafe { std::slice::from_raw_parts(out_f0, out_nfrm as usize).to_vec() };
    unsafe { silica_free(out_f0 as *mut c_void) };
    Ok(f0)
}

/// Analyze waveform into a Layer-1 RPS-synced `LlsmChunk`, also returning the residual waveform.
#[allow(clippy::too_many_arguments)]
pub fn llsm_analyze_chunk(
    x: &[f32],
    fs: f32,
    f0: &[f32],
    thop: f32,
    rel_winsize: f32,
    maxnhar: usize,
    maxnhar_e: usize,
    npsd: usize,
    lip_radius: f32,
    chanfreq: &[f32],
    nfft_l1: usize,
    f0_refine: bool,
) -> Result<(LlsmChunk, Vec<f32>), String> {
    if x.is_empty() || f0.is_empty() || chanfreq.is_empty() {
        return Err("llsm_analyze_chunk: empty input".to_string());
    }
    let mut out_res: *mut c_float = std::ptr::null_mut();
    let ptr = unsafe {
        silica_llsm_analyze(
            x.as_ptr(),
            x.len() as c_int,
            fs,
            f0.as_ptr(),
            f0.len() as c_int,
            thop,
            rel_winsize,
            maxnhar as c_int,
            maxnhar_e as c_int,
            npsd as c_int,
            lip_radius,
            chanfreq.len() as c_int,
            chanfreq.as_ptr(),
            nfft_l1 as c_int,
            if f0_refine { 1 } else { 0 },
            &mut out_res,
        )
    };
    if ptr.is_null() {
        if !out_res.is_null() {
            unsafe { silica_free(out_res as *mut c_void) };
        }
        return Err("silica_llsm_analyze failed".to_string());
    }
    let res = if !out_res.is_null() {
        let v = unsafe { std::slice::from_raw_parts(out_res, x.len()).to_vec() };
        unsafe { silica_free(out_res as *mut c_void) };
        v
    } else {
        vec![0.0f32; x.len()]
    };
    Ok((LlsmChunk { ptr }, res))
}

impl LlsmChunk {
    pub fn nfrm(&self) -> usize {
        if self.ptr.is_null() {
            return 0;
        }
        unsafe { silica_llsm_chunk_nfrm(self.ptr) }.max(0) as usize
    }

    pub fn get_frame(
        &self,
        idx: usize,
        max_vsphse: usize,
        max_vtmagn: usize,
        max_psd: usize,
        max_ch: usize,
        max_nhar_e: usize,
    ) -> Result<LlsmFrameData, String> {
        let mut f0 = 0.0f32;
        let mut rd = 1.0f32;
        let mut nhar: c_int = 0;
        let mut nvsphse: c_int = 0;
        let mut nvtmagn: c_int = 0;
        let mut npsd: c_int = 0;
        let mut nedc: c_int = 0;
        let mut nhar_e: c_int = 0;

        let mut vsphse = vec![0.0f32; max_vsphse];
        let mut vtmagn = vec![0.0f32; max_vtmagn];
        let mut psd = vec![0.0f32; max_psd];
        let mut edc = vec![0.0f32; max_ch];
        let mut eenv_ampl = vec![0.0f32; max_ch * max_nhar_e];
        let mut eenv_phse = vec![0.0f32; max_ch * max_nhar_e];

        let rc = unsafe {
            silica_llsm_frame_get(
                self.ptr,
                idx as c_int,
                &mut f0,
                &mut rd,
                &mut nhar,
                vsphse.as_mut_ptr(),
                max_vsphse as c_int,
                &mut nvsphse,
                vtmagn.as_mut_ptr(),
                max_vtmagn as c_int,
                &mut nvtmagn,
                psd.as_mut_ptr(),
                max_psd as c_int,
                &mut npsd,
                edc.as_mut_ptr(),
                max_ch as c_int,
                &mut nedc,
                eenv_ampl.as_mut_ptr(),
                eenv_phse.as_mut_ptr(),
                max_ch as c_int,
                max_nhar_e as c_int,
                &mut nhar_e,
            )
        };
        if rc != 0 {
            return Err(format!("silica_llsm_frame_get failed at frame {idx}"));
        }
        vsphse.truncate((nvsphse.max(0) as usize).min(max_vsphse));
        vtmagn.truncate((nvtmagn.max(0) as usize).min(max_vtmagn));
        psd.truncate((npsd.max(0) as usize).min(max_psd));
        let nch = (nedc.max(0) as usize).min(max_ch);
        edc.truncate(nch);

        Ok(LlsmFrameData {
            f0,
            rd,
            nhar: nhar.max(0) as usize,
            vsphse,
            vtmagn,
            psd,
            edc,
            eenv_ampl,
            eenv_phse,
            nchannel: nch,
            nhar_e: nhar_e.max(0) as usize,
        })
    }

    /// Encode all frames with `llsm_coder_encode(order_spec, order_bap)`.
    /// Returns flattened buffer of length `nfrm * (order_spec + order_bap + 3)`.
    pub fn encode_all(&self, order_spec: usize, order_bap: usize) -> Result<Vec<f32>, String> {
        let nfrm = self.nfrm();
        if nfrm == 0 {
            return Ok(Vec::new());
        }
        let dim = order_spec + order_bap + 3;
        let mut out = vec![0.0f32; nfrm * dim];
        let encoded = unsafe {
            silica_llsm_encode_all(
                self.ptr,
                order_spec as c_int,
                order_bap as c_int,
                out.as_mut_ptr(),
                nfrm as c_int,
            )
        };
        if encoded < 0 {
            return Err("silica_llsm_encode_all failed".to_string());
        }
        out.truncate((encoded as usize) * dim);
        Ok(out)
    }

    /// Allocate a new Layer-1 `LlsmChunk` for synthesis.
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_synth(
        nfrm: usize,
        thop: f32,
        fnyq: f32,
        maxnhar: usize,
        maxnhar_e: usize,
        npsd: usize,
        nspec: usize,
        lip_radius: f32,
        chanfreq: &[f32],
    ) -> Result<Self, String> {
        let ptr = unsafe {
            silica_llsm_chunk_new(
                nfrm as c_int,
                thop,
                fnyq,
                maxnhar as c_int,
                maxnhar_e as c_int,
                npsd as c_int,
                nspec as c_int,
                lip_radius,
                chanfreq.len() as c_int,
                chanfreq.as_ptr(),
            )
        };
        if ptr.is_null() {
            return Err("silica_llsm_chunk_new failed".to_string());
        }
        Ok(Self { ptr })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_frame(
        &mut self,
        idx: usize,
        f0: f32,
        rd: f32,
        vtmagn: &[f32],
        vsphse: &[f32],
        psd: &[f32],
        edc: &[f32],
        eenv_ampl: &[f32],
        eenv_phse: &[f32],
        nhar_e: usize,
    ) -> Result<(), String> {
        let rc = unsafe {
            silica_llsm_chunk_set(
                self.ptr,
                idx as c_int,
                f0,
                rd,
                vtmagn.as_ptr(),
                vtmagn.len() as c_int,
                if vsphse.is_empty() {
                    std::ptr::null()
                } else {
                    vsphse.as_ptr()
                },
                vsphse.len() as c_int,
                psd.as_ptr(),
                psd.len() as c_int,
                edc.as_ptr(),
                edc.len() as c_int,
                if eenv_ampl.is_empty() {
                    std::ptr::null()
                } else {
                    eenv_ampl.as_ptr()
                },
                if eenv_phse.is_empty() {
                    std::ptr::null()
                } else {
                    eenv_phse.as_ptr()
                },
                nhar_e as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("silica_llsm_chunk_set failed at frame {idx}"));
        }
        Ok(())
    }

    pub fn synthesize(&mut self, fs: f32) -> Result<Vec<f32>, String> {
        let mut out_y: *mut c_float = std::ptr::null_mut();
        let mut out_ny: c_int = 0;
        let rc = unsafe { silica_llsm_synthesize(self.ptr, fs, &mut out_y, &mut out_ny) };
        if rc != 0 || out_y.is_null() || out_ny <= 0 {
            if !out_y.is_null() {
                unsafe { silica_free(out_y as *mut c_void) };
            }
            return Err("silica_llsm_synthesize failed".to_string());
        }
        let y = unsafe { std::slice::from_raw_parts(out_y, out_ny as usize).to_vec() };
        unsafe { silica_free(out_y as *mut c_void) };
        Ok(y)
    }
}

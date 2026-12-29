#include <stdlib.h>
#include <string.h>

#include "llsm.h"
#include "pyin.h"

void silica_free(void* ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}

int silica_pyin(
    const float* x,
    int nx,
    float fs,
    int nhop,
    float fmin,
    float fmax,
    float bias,
    float** out_f0,
    int* out_nfrm
) {
    if (x == NULL || nx <= 0 || fs <= 0.0f || nhop <= 0 || out_f0 == NULL || out_nfrm == NULL) {
        return -1;
    }
    pyin_config param = pyin_init(nhop);
    if (fs > 32000.0f && param.nf < 2048) {
        param.nf = 2048;
        param.w = 600;
    }
    if (fmin > 0.0f) {
        param.fmin = fmin;
    }
    if (fmax > param.fmin) {
        param.fmax = fmax;
    }
    if (bias > 0.0f) {
        param.bias = bias;
    }
    param.trange = pyin_trange(param.nq, param.fmin, param.fmax);

    int nfrm = 0;
    FP_TYPE* f0 = pyin_analyze(param, (FP_TYPE*)x, nx, (FP_TYPE)fs, &nfrm);
    if (f0 == NULL || nfrm <= 0) {
        if (f0 != NULL) free(f0);
        *out_f0 = NULL;
        *out_nfrm = 0;
        return -1;
    }
    *out_f0 = (float*)f0;
    *out_nfrm = nfrm;
    return 0;
}

void* silica_llsm_analyze(
    const float* x,
    int nx,
    float fs,
    const float* f0,
    int nfrm,
    float thop,
    float rel_winsize,
    int maxnhar,
    int maxnhar_e,
    int npsd,
    float lip_radius,
    int nchannel,
    const float* chanfreq,
    int nfft_l1,
    int f0_refine,
    float** out_res
) {
    if (x == NULL || nx <= 0 || f0 == NULL || nfrm <= 0 || nchannel <= 0 || chanfreq == NULL) {
        return NULL;
    }
    llsm_aoptions* opt = llsm_create_aoptions();
    if (opt == NULL) {
        return NULL;
    }
    opt->thop = (FP_TYPE)thop;
    opt->rel_winsize = (FP_TYPE)rel_winsize;
    opt->maxnhar = maxnhar;
    opt->maxnhar_e = maxnhar_e;
    opt->npsd = npsd;
    opt->lip_radius = (FP_TYPE)lip_radius;
    opt->f0_refine = f0_refine;
    opt->nchannel = nchannel;
    if (opt->chanfreq != NULL) {
        free(opt->chanfreq);
    }
    opt->chanfreq = (FP_TYPE*)malloc((size_t)nchannel * sizeof(FP_TYPE));
    if (opt->chanfreq == NULL) {
        llsm_delete_aoptions(opt);
        return NULL;
    }
    for (int i = 0; i < nchannel; i++) {
        opt->chanfreq[i] = (FP_TYPE)chanfreq[i];
    }

    FP_TYPE* x_ap = NULL;
    llsm_chunk* chunk = llsm_analyze(
        opt,
        (FP_TYPE*)x,
        nx,
        (FP_TYPE)fs,
        (FP_TYPE*)f0,
        nfrm,
        out_res != NULL ? &x_ap : NULL
    );
    llsm_delete_aoptions(opt);

    if (chunk == NULL) {
        if (x_ap != NULL) free(x_ap);
        return NULL;
    }

    llsm_chunk_tolayer1(chunk, nfft_l1);
    llsm_chunk_phasesync_rps(chunk, 0);

    if (out_res != NULL) {
        *out_res = (float*)x_ap;
    }
    return (void*)chunk;
}

void silica_llsm_chunk_free(void* chunk) {
    if (chunk != NULL) {
        llsm_delete_chunk((llsm_chunk*)chunk);
    }
}

int silica_llsm_chunk_nfrm(void* chunk) {
    if (chunk == NULL) return 0;
    llsm_chunk* c = (llsm_chunk*)chunk;
    int* nfrm = (int*)llsm_container_get(c->conf, LLSM_CONF_NFRM);
    return nfrm != NULL ? *nfrm : 0;
}

int silica_llsm_frame_get(
    void* chunk,
    int idx,
    float* out_f0,
    float* out_rd,
    int* out_nhar,
    float* out_vsphse,
    int max_vsphse,
    int* out_nvsphse,
    float* out_vtmagn,
    int max_vtmagn,
    int* out_nvtmagn,
    float* out_psd,
    int max_psd,
    int* out_npsd,
    float* out_edc,
    int max_edc,
    int* out_nedc,
    float* out_eenv_ampl,
    float* out_eenv_phse,
    int max_ch,
    int max_nhar_e,
    int* out_nhar_e
) {
    if (chunk == NULL || idx < 0) return -1;
    llsm_chunk* c = (llsm_chunk*)chunk;
    int nfrm = silica_llsm_chunk_nfrm(chunk);
    if (idx >= nfrm || c->frames == NULL || c->frames[idx] == NULL) return -1;

    llsm_container* frm = c->frames[idx];

    FP_TYPE* f0 = (FP_TYPE*)llsm_container_get(frm, LLSM_FRAME_F0);
    if (out_f0) *out_f0 = f0 != NULL ? (float)(*f0) : 0.0f;

    FP_TYPE* rd = (FP_TYPE*)llsm_container_get(frm, LLSM_FRAME_RD);
    if (out_rd) *out_rd = rd != NULL ? (float)(*rd) : 1.0f;

    llsm_hmframe* hm = (llsm_hmframe*)llsm_container_get(frm, LLSM_FRAME_HM);
    if (out_nhar) *out_nhar = hm != NULL ? hm->nhar : 0;

    FP_TYPE* vsphse = (FP_TYPE*)llsm_container_get(frm, LLSM_FRAME_VSPHSE);
    int nvs = vsphse != NULL ? llsm_fparray_length(vsphse) : 0;
    if (out_nvsphse) *out_nvsphse = nvs;
    if (out_vsphse && vsphse != NULL && max_vsphse > 0) {
        int n = nvs < max_vsphse ? nvs : max_vsphse;
        for (int i = 0; i < n; i++) out_vsphse[i] = (float)vsphse[i];
    }

    FP_TYPE* vtmagn = (FP_TYPE*)llsm_container_get(frm, LLSM_FRAME_VTMAGN);
    int nvt = vtmagn != NULL ? llsm_fparray_length(vtmagn) : 0;
    if (out_nvtmagn) *out_nvtmagn = nvt;
    if (out_vtmagn && vtmagn != NULL && max_vtmagn > 0) {
        int n = nvt < max_vtmagn ? nvt : max_vtmagn;
        for (int i = 0; i < n; i++) out_vtmagn[i] = (float)vtmagn[i];
    }

    llsm_nmframe* nm = (llsm_nmframe*)llsm_container_get(frm, LLSM_FRAME_NM);
    if (nm != NULL) {
        if (out_npsd) *out_npsd = nm->npsd;
        if (out_psd && nm->psd != NULL && max_psd > 0) {
            int n = nm->npsd < max_psd ? nm->npsd : max_psd;
            for (int i = 0; i < n; i++) out_psd[i] = (float)nm->psd[i];
        }
        if (out_nedc) *out_nedc = nm->nchannel;
        if (out_edc && nm->edc != NULL && max_edc > 0) {
            int n = nm->nchannel < max_edc ? nm->nchannel : max_edc;
            for (int i = 0; i < n; i++) out_edc[i] = (float)nm->edc[i];
        }
        int nhe = 0;
        if (nm->eenv != NULL && nm->nchannel > 0 && nm->eenv[0] != NULL) {
            nhe = nm->eenv[0]->nhar;
        }
        if (out_nhar_e) *out_nhar_e = nhe;
        if (out_eenv_ampl && out_eenv_phse && nm->eenv != NULL && max_ch > 0 && max_nhar_e > 0) {
            int ch_n = nm->nchannel < max_ch ? nm->nchannel : max_ch;
            for (int ch = 0; ch < ch_n; ch++) {
                llsm_hmframe* e = nm->eenv[ch];
                int k_n = (e != NULL && e->nhar < max_nhar_e) ? e->nhar : (e != NULL ? max_nhar_e : 0);
                for (int k = 0; k < max_nhar_e; k++) {
                    if (e != NULL && k < k_n) {
                        out_eenv_ampl[ch * max_nhar_e + k] = (float)e->ampl[k];
                        out_eenv_phse[ch * max_nhar_e + k] = (float)e->phse[k];
                    } else {
                        out_eenv_ampl[ch * max_nhar_e + k] = 0.0f;
                        out_eenv_phse[ch * max_nhar_e + k] = 0.0f;
                    }
                }
            }
        }
    } else {
        if (out_npsd) *out_npsd = 0;
        if (out_nedc) *out_nedc = 0;
        if (out_nhar_e) *out_nhar_e = 0;
    }

    return 0;
}

int silica_llsm_encode_all(
    void* chunk,
    int order_spec,
    int order_bap,
    float* out_buf,
    int max_frames
) {
    if (chunk == NULL || out_buf == NULL || max_frames <= 0 || order_spec <= 0 || order_bap <= 0) {
        return -1;
    }
    llsm_chunk* c = (llsm_chunk*)chunk;
    int nfrm = silica_llsm_chunk_nfrm(chunk);
    int n = nfrm < max_frames ? nfrm : max_frames;
    int dim = order_spec + order_bap + 3;

    llsm_coder* coder = llsm_create_coder(c->conf, order_spec, order_bap);
    if (coder == NULL) return -1;

    for (int i = 0; i < n; i++) {
        FP_TYPE* enc = llsm_coder_encode(coder, c->frames[i]);
        if (enc != NULL) {
            for (int d = 0; d < dim; d++) {
                out_buf[i * dim + d] = (float)enc[d];
            }
            free(enc);
        } else {
            memset(out_buf + i * dim, 0, (size_t)dim * sizeof(float));
        }
    }

    llsm_delete_coder(coder);
    return n;
}

void* silica_llsm_chunk_new(
    int nfrm,
    float thop,
    float fnyq,
    int maxnhar,
    int maxnhar_e,
    int npsd,
    int nspec,
    float lip_radius,
    int nchannel,
    const float* chanfreq
) {
    if (nfrm <= 0 || nchannel <= 0 || chanfreq == NULL) return NULL;

    llsm_container* conf = llsm_create_container(12);
    if (conf == NULL) return NULL;

    llsm_container_attach(conf, LLSM_CONF_NFRM, llsm_create_int(nfrm), llsm_delete_int, llsm_copy_int);
    llsm_container_attach(conf, LLSM_CONF_THOP, llsm_create_fp((FP_TYPE)thop), llsm_delete_fp, llsm_copy_fp);
    llsm_container_attach(conf, LLSM_CONF_MAXNHAR, llsm_create_int(maxnhar), llsm_delete_int, llsm_copy_int);
    llsm_container_attach(conf, LLSM_CONF_MAXNHAR_E, llsm_create_int(maxnhar_e), llsm_delete_int, llsm_copy_int);
    llsm_container_attach(conf, LLSM_CONF_NPSD, llsm_create_int(npsd), llsm_delete_int, llsm_copy_int);
    llsm_container_attach(conf, LLSM_CONF_FNYQ, llsm_create_fp((FP_TYPE)fnyq), llsm_delete_fp, llsm_copy_fp);
    llsm_container_attach(conf, LLSM_CONF_NCHANNEL, llsm_create_int(nchannel), llsm_delete_int, llsm_copy_int);

    FP_TYPE* cf = llsm_create_fparray(nchannel);
    for (int i = 0; i < nchannel; i++) {
        cf[i] = (FP_TYPE)chanfreq[i];
    }
    llsm_container_attach(conf, LLSM_CONF_CHANFREQ, cf, llsm_delete_fparray, llsm_copy_fparray);
    llsm_container_attach(conf, LLSM_CONF_NSPEC, llsm_create_int(nspec), llsm_delete_int, llsm_copy_int);
    llsm_container_attach(conf, LLSM_CONF_LIPRADIUS, llsm_create_fp((FP_TYPE)lip_radius), llsm_delete_fp, llsm_copy_fp);

    llsm_chunk* chunk = llsm_create_chunk(conf, 1);
    llsm_delete_container(conf);
    return (void*)chunk;
}

int silica_llsm_chunk_set(
    void* chunk,
    int idx,
    float f0,
    float rd,
    const float* vtmagn,
    int nspec,
    const float* vsphse,
    int nhar,
    const float* psd,
    int npsd,
    const float* edc,
    int nchannel,
    const float* eenv_ampl,
    const float* eenv_phse,
    int nhar_e
) {
    if (chunk == NULL || idx < 0) return -1;
    llsm_chunk* c = (llsm_chunk*)chunk;
    int nfrm = silica_llsm_chunk_nfrm(chunk);
    if (idx >= nfrm || c->frames == NULL || c->frames[idx] == NULL) return -1;

    llsm_container* frm = c->frames[idx];
    llsm_container_attach(frm, LLSM_FRAME_F0, llsm_create_fp((FP_TYPE)f0), llsm_delete_fp, llsm_copy_fp);
    llsm_container_attach(frm, LLSM_FRAME_RD, llsm_create_fp((FP_TYPE)rd), llsm_delete_fp, llsm_copy_fp);

    if (vtmagn != NULL && nspec > 0) {
        FP_TYPE* vt = llsm_create_fparray(nspec);
        for (int i = 0; i < nspec; i++) vt[i] = (FP_TYPE)vtmagn[i];
        llsm_container_attach(frm, LLSM_FRAME_VTMAGN, vt, llsm_delete_fparray, llsm_copy_fparray);
    }

    if (vsphse != NULL && nhar > 0) {
        FP_TYPE* vp = llsm_create_fparray(nhar);
        for (int i = 0; i < nhar; i++) vp[i] = (FP_TYPE)vsphse[i];
        llsm_container_attach(frm, LLSM_FRAME_VSPHSE, vp, llsm_delete_fparray, llsm_copy_fparray);
    }

    llsm_nmframe* nm = llsm_create_nmframe(nchannel, nhar_e, npsd);
    if (nm != NULL) {
        if (psd != NULL) {
            for (int i = 0; i < npsd; i++) nm->psd[i] = (FP_TYPE)psd[i];
        }
        if (edc != NULL) {
            for (int ch = 0; ch < nchannel; ch++) nm->edc[ch] = (FP_TYPE)edc[ch];
        }
        if (eenv_ampl != NULL && eenv_phse != NULL && nhar_e > 0) {
            for (int ch = 0; ch < nchannel; ch++) {
                if (nm->eenv[ch] != NULL) {
                    for (int k = 0; k < nhar_e; k++) {
                        nm->eenv[ch]->ampl[k] = (FP_TYPE)eenv_ampl[ch * nhar_e + k];
                        nm->eenv[ch]->phse[k] = (FP_TYPE)eenv_phse[ch * nhar_e + k];
                    }
                }
            }
        }
        llsm_container_attach(frm, LLSM_FRAME_NM, nm, llsm_delete_nmframe, llsm_copy_nmframe);
    }

    return 0;
}

int silica_llsm_synthesize(
    void* chunk,
    float fs,
    float** out_y,
    int* out_ny
) {
    if (chunk == NULL || fs <= 0.0f || out_y == NULL || out_ny == NULL) return -1;
    llsm_chunk* c = (llsm_chunk*)chunk;
    llsm_chunk_tolayer0(c);
    llsm_chunk_phasepropagate(c, 1);

    llsm_soptions* sopt = llsm_create_soptions((FP_TYPE)fs);
    if (sopt == NULL) return -1;
    llsm_output* out = llsm_synthesize(sopt, c);
    llsm_delete_soptions(sopt);

    if (out == NULL || out->y == NULL || out->ny <= 0) {
        if (out != NULL) llsm_delete_output(out);
        *out_y = NULL;
        *out_ny = 0;
        return -1;
    }

    *out_y = (float*)out->y;
    *out_ny = out->ny;
    out->y = NULL;
    llsm_delete_output(out);
    return 0;
}

#!/usr/bin/env python3
"""
Silica OpenV5 Reclist Port Addon v1.5.0
=======================================
Mass-renders V2-V5 (.ddi/.ddb) voicebanks across Silica Creator's built-in
default reclists (Japanese, English, Mandarin, Spanish, Korean) using headless
`openv5_render --positions`, slices sample-accurate 44.1 kHz WAV + canonical
R2 STD `.lab` takes, and compiles directly to `.nofs` (+ optional `.sfpk`).
"""
from __future__ import annotations

import argparse
import array
import concurrent.futures
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

SAMPLE_RATE = 44100
_NOTE_SEMI = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}
_WIN_FLAGS = {"creationflags": 0x08000000} if os.name == "nt" else {}

# =============================================================================
# 1. Universal V-SAMPA <-> R2 STD Phoneme Tables (All 5 V2-V5 Languages)
# =============================================================================

_VSAMPA_TO_R2: Dict[str, Dict[str, str]] = {
    "japanese": {
        "a": "a", "i": "i", "M": "u", "e": "e", "o": "o", "N\\": "N", "N": "N", "m\\": "N", "J\\": "N",
        "k": "k", "k'": "ky", "g": "g", "g'": "gy", "N'": "gy", "s": "s", "S": "sh", "z": "z", "dz": "z",
        "Z": "j", "dZ": "j", "t": "t", "t'": "ty", "ts": "ts", "tS": "ch", "d": "d", "d'": "dy", "n": "n",
        "J": "ny", "h": "h", "h\\": "h", "C": "hy", "p\\": "f", "p\\'": "f", "b": "b", "b'": "by",
        "p": "p", "p'": "py", "m": "m", "m'": "my", "j": "y", "4": "r", "4'": "ry", "w": "w", "v": "v",
    },
    "english": {
        "A:": "aa", "A": "aa", "Q": "aa", "{": "ae", "V": "ah", "O:": "ao", "aU": "aw", "@": "ax", "aI": "ay",
        "e": "eh", "@r": "er", "3:": "er", "eI": "ey", "I": "ih", "i:": "iy", "@U": "ow", "OI": "oy",
        "U": "uh", "u:": "uw", "I@": "ih", "e@": "eh", "U@": "uh", "O@": "ao", "Q@": "aa",
        "b": "b", "bh": "b", "tS": "ch", "d": "d", "dh": "d", "4": "dx", "D": "dh", "f": "f", "g": "g", "gh": "g",
        "h": "hh", "dZ": "jh", "k": "k", "kh": "k", "l": "l", "l0": "l", "m": "m", "n": "n", "N": "ng",
        "p": "p", "ph": "p", "r": "r", "R": "r", "hv": "hh", "s": "s", "S": "sh", "t": "t", "th": "t", "T": "th", "v": "v",
        "w": "w", "j": "y", "z": "z", "Z": "zh",
    },
    "mandarin": {
        "p": "p", "p_h": "ph", "t": "t", "t_h": "th", "k": "k", "k_h": "kh", "m": "m", "n": "n", "l": "l",
        "f": "f", "s": "s", "x": "x", "ts": "ts", "ts_h": "tsh", "ts`": "ts`", "ts`_h": "ts`h",
        "s`": "s`", "z`": "z`", "ts\\": "ts\\", "ts\\_h": "ts\\h", "s\\": "s\\", "E": "e",
    },
    "spanish": {
        "a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "I": "I", "U": "U",
        "b": "b", "B": "B", "tS": "ch", "d": "d", "D": "D", "f": "f", "g": "g", "G": "g",
        "x": "x", "k": "k", "l": "l", "L": "ll", "m": "m", "n": "n", "J": "J", "p": "p",
        "4": "r", "r": "rr", "s": "s", "T": "s", "t": "t", "j": "y", "jj": "y",
    },
    "korean": {
        "a": "6", "6": "6", "e": "e_o", "E": "e_o", "i": "i", "o": "o", "u": "u", "V": "V", "7": "V",
        "M": "M", "M_": "M_", "4": "4", "l": "l", "m": "m", "n": "n", "N": "N", "w": "w", "j": "j",
        "p": "p", "p_h": "p", "p_t": "p_t", "b": "b", "t": "t", "t_h": "t", "t_t": "t_t", "d": "d",
        "k": "k", "k_h": "k", "k_t": "k_t", "g": "g", "s": "s", "s_t": "s_t", "h": "h",
        "tS": "ts\\h", "tS_h": "ts\\h", "tS_t": "ts\\_h", "dZ": "dz\\",
    },
}

# Token -> V-SAMPA greedy tables for Silica's default English, Spanish, and Korean reclists
_EN_TOK_MAP = sorted([
    ("oww", "aU"),
    ("ch", "tS"), ("sh", "S"), ("th", "T"), ("dh", "D"), ("zh", "Z"), ("jh", "dZ"), ("ng", "N"), ("dx", "__DX__"),
    ("aa", "Q"), ("ah", "Q"), ("ee", "i:"), ("uu", "u:"), ("eh", "e"), ("oh", "@U"), ("ih", "I"), ("uh", "V"),
    ("ax", "@"), ("ae", "{"), ("ai", "aI"), ("ay", "eI"), ("aw", "O:"), ("oy", "OI"), ("ey", "eI"),
    ("er", "@r"), ("oo", "U"),
    ("b", "b"), ("d", "d"), ("f", "f"), ("g", "g"), ("h", "h"), ("j", "dZ"), ("k", "k"), ("l", "l"),
    ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"), ("s", "s"), ("t", "t"), ("v", "v"), ("w", "w"),
    ("y", "j"), ("z", "z"), ("a", "V"), ("e", "e"), ("i", "I"), ("o", "O:"), ("u", "V"),
], key=lambda kv: -len(kv[0]))

_ES_TOK_MAP = sorted([
    ("ch", "tS"), ("rr", "r"), ("ll", "L"), ("ny", "J"), ("ñ", "J"), ("sh", "tS"),
    ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "u"),
    ("b", "b"), ("d", "d"), ("f", "f"), ("g", "g"), ("j", "x"), ("x", "x"), ("k", "k"), ("c", "k"),
    ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"), ("r", "4"), ("s", "s"), ("t", "t"), ("v", "b"),
    ("w", "u"), ("y", "j"), ("z", "s"),
], key=lambda kv: -len(kv[0]))

_KO_TOK_MAP = sorted([
    ("yeo", "j V"), ("wae", "w e"), ("weo", "w V"), ("yae", "j e"), ("eui", "M i"), ("ui", "M i"),
    ("ya", "j a"), ("ye", "j e"), ("yo", "j o"), ("yu", "j u"), ("wa", "w a"), ("we", "w e"),
    ("wo", "w V"), ("wi", "w i"), ("eo", "V"), ("eu", "M"), ("ae", "e"), ("oe", "w e"),
    ("kk", "k_t"), ("tt", "t_t"), ("pp", "p_t"), ("ss", "s_t"), ("jj", "tS_t"), ("ch", "tS_h"),
    ("ng", "N"), ("kh", "k_h"), ("th", "t_h"), ("ph", "p_h"),
    ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "u"),
    ("g", "g"), ("k", "k"), ("n", "n"), ("d", "d"), ("t", "t"), ("r", "4"), ("l", "l"),
    ("m", "m"), ("b", "b"), ("p", "p"), ("s", "s"), ("j", "dZ"), ("h", "h"), ("w", "w"), ("y", "j"),
], key=lambda kv: -len(kv[0]))


_EN_VOWELS = {"@", "V", "e", "I", "i:", "{", "O:", "Q", "U", "u:", "@r", "eI", "aI", "OI", "@U", "aU", "I@", "e@", "U@", "O@", "Q@"}
_ES_VOWELS = {"a", "e", "i", "o", "u", "I", "U"}
_KO_VOWELS = {"a", "e", "i", "o", "u", "V", "M", "6", "7", "E", "M_"}

# Exact Japanese romaji -> V-SAMPA onset+vowel map (handles si/ti/tu/di/du/hu/tyi/dyi/kwa/gwa/va/N cleanly)
_JP_ROMAJI_VSAMPA: Dict[str, str] = {
    "a": "a", "i": "i", "u": "M", "e": "e", "o": "o", "n": "N\\",
    "ka": "k a", "ki": "k' i", "ku": "k M", "ke": "k e", "ko": "k o",
    "kya": "k' a", "kyu": "k' M", "kye": "k' e", "kyo": "k' o",
    "kwa": "k w a", "kwi": "k w i", "kwe": "k w e", "kwo": "k w o",
    "ga": "g a", "gi": "g' i", "gu": "g M", "ge": "g e", "go": "g o",
    "gya": "g' a", "gyu": "g' M", "gye": "g' e", "gyo": "g' o",
    "gwa": "g w a", "gwi": "g w i", "gwe": "g w e", "gwo": "g w o",
    "sa": "s a", "si": "s i", "shi": "S i", "su": "s M", "se": "s e", "so": "s o",
    "sha": "S a", "shu": "S M", "she": "S e", "sho": "S o",
    "za": "dz a", "zi": "dz i", "ji": "dZ i", "zu": "dz M", "ze": "dz e", "zo": "dz o",
    "ja": "dZ a", "ju": "dZ M", "je": "dZ e", "jo": "dZ o",
    "ta": "t a", "ti": "t' i", "chi": "tS i", "tu": "t M", "tsu": "ts M", "te": "t e", "to": "t o",
    "tya": "t' a", "tyi": "t' i", "tyu": "t' M", "tye": "t' e", "tyo": "t' o",
    "cha": "tS a", "chu": "tS M", "che": "tS e", "cho": "tS o",
    "tsa": "ts a", "tsi": "ts i", "tse": "ts e", "tso": "ts o",
    "da": "d a", "di": "d' i", "du": "d M", "de": "d e", "do": "d o",
    "dya": "d' a", "dyi": "d' i", "dyu": "d' M", "dye": "d' e", "dyo": "d' o",
    "na": "n a", "ni": "J i", "nu": "n M", "ne": "n e", "no": "n o",
    "nya": "J a", "nyu": "J M", "nye": "J e", "nyo": "J o",
    "ha": "h a", "hi": "C i", "hu": "p\\ M", "fu": "p\\ M", "he": "h e", "ho": "h o",
    "hya": "C a", "hyu": "C M", "hye": "C e", "hyo": "C o",
    "fa": "p\\ a", "fi": "p\\' i", "fe": "p\\ e", "fo": "p\\ o",
    "ba": "b a", "bi": "b' i", "bu": "b M", "be": "b e", "bo": "b o",
    "bya": "b' a", "byu": "b' M", "bye": "b' e", "byo": "b' o",
    "pa": "p a", "pi": "p' i", "pu": "p M", "pe": "p e", "po": "p o",
    "pya": "p' a", "pyu": "p' M", "pye": "p' e", "pyo": "p' o",
    "ma": "m a", "mi": "m' i", "mu": "m M", "me": "m e", "mo": "m o",
    "mya": "m' a", "myu": "m' M", "mye": "m' e", "myo": "m' o",
    "ya": "j a", "yu": "j M", "ye": "j e", "yo": "j o",
    "ra": "4 a", "ri": "4' i", "ru": "4 M", "re": "4 e", "ro": "4 o",
    "rya": "4' a", "ryu": "4' M", "rye": "4' e", "ryo": "4' o",
    "wa": "w a", "wi": "w i", "we": "w e", "wo": "w o",
    "va": "v a", "vi": "v i", "vu": "v M", "ve": "v e", "vo": "v o",
}

_ZH_SYL_RE = re.compile(
    r"(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(?:iang|uang|iong|ang|eng|ing|ong|ian|uan|iao|uai|ai|ei|ao|ou|an|en|in|un|er|ia|ie|ua|uo|ue|iu|ui|yu|[aoeiu])"
)
_ZH_VCV_RE = re.compile(
    r"^([aoeiu])((?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])(?:iang|uang|iong|ang|eng|ing|ong|ian|uan|iao|uai|ai|ei|ao|ou|an|en|in|un|er|ia|ie|ua|uo|ue|iu|ui|yu|[aoeiu]))$"
)


def _split_vsampa_syllables(phs: List[str], vowel_set: Set[str]) -> List[List[str]]:
    """Split a multi-vowel VCV phoneme sequence (e.g. Spanish `a p i` or Korean `a p e`)
    into 1-syllable-per-note chunks (`['a']`, `['p', 'i']`) for OpenV5."""
    v_idx = [i for i, p in enumerate(phs) if p in vowel_set]
    if len(v_idx) <= 1:
        return [phs]
    chunks: List[List[str]] = []
    start = 0
    for k in range(len(v_idx) - 1):
        v1, v2 = v_idx[k], v_idx[k + 1]
        # Attach onset consonant(s) before v2 to the second syllable (max-onset principle)
        cut = v1 + 1 if (v2 - v1 <= 2) else (v2 - 1)
        chunks.append(phs[start:cut])
        start = cut
    chunks.append(phs[start:])
    return [c for c in chunks if c]


def _jp_tok_to_notes(tok: str, bank_phones: Set[str]) -> List[Dict[str, str]]:
    """Convert Japanese reclist token (including 2-mora `aN`/`kaN`/`raN` & foreign `va`/`ti`/`tu`)
    into 1-mora-per-note explicit V-SAMPA notes validated against `bank_phones`."""
    tl = tok.lower()
    # Split trailing moraic N (e.g. `aN`, `kaN`, `saN`, `maN`, `naN`, `raN`, `waN`) into 2 notes
    morae = [tl[:-1], "n"] if (len(tl) >= 2 and tok.endswith("N")) else [tl]
    out: List[Dict[str, str]] = []
    for m in morae:
        vs = _JP_ROMAJI_VSAMPA.get(m)
        if not vs:
            out.append({"lyric": m})
            continue
        parts: List[str] = []
        for ph in vs.split():
            if not bank_phones or ph in bank_phones:
                parts.append(ph)
            elif ph == "v" and "b" in bank_phones:
                parts.append("b")
            elif ph == "p\\'" and "p\\" in bank_phones:
                parts.append("p\\")
            elif ph == "N\\" and "N" in bank_phones:
                parts.append("N")
            elif ph == "dz" and "z" in bank_phones:
                parts.append("z")
            elif ph == "dZ" and "Z" in bank_phones:
                parts.append("Z")
            else:
                parts.append(ph)
        out.append({"phonemes": " ".join(parts)})
    return out
_EN_ONSET_ALLOPHONES = {"p": "ph", "t": "th", "k": "kh", "b": "bh", "d": "dh", "g": "gh", "l": "l0"}


def _english_supplement_lines() -> List[str]:
    """Compact programmatic English CV/VC/CC/coda-isolation lines filling diphthongs, schwa,
    r-colored vowels, alveolar flap `dx`, and clean silence-separated coda releases (`|` = 250ms gap)
    so stops never coarticulate into the next vowel (zero `-chu`/`-to` tail artifacts)."""
    out: List[str] = [
        # 1. Isolated vowels (guarantees clean sil -> V and V -> sil for all 16 R2 vowels)
        "ah|ae|uh|aw|oww|ax|ai|eh",
        "er|ay|ih|ee|oh|oy|oo|uu",
        # 2. Missing CV with ae / ey / ay / er / ax across all 22 core consonants
        "bae_bay_bai_ber_bax", "pae_pay_pai_per_pax", "dae_day_dai_der_dax", "tae_tay_tai_ter_tax",
        "gae_gay_gai_ger_gax", "kae_kay_kai_ker_kax", "fae_fay_fai_fer_fax", "vae_vay_vai_ver_vax",
        "thae_thay_thai_ther_thax", "dhae_dhay_dhai_dher_dhax", "sae_say_sai_ser_sax", "zae_zay_zai_zer_zax",
        "shae_shay_shai_sher_shax", "zhae_zhay_zhai_zher_zhax", "chae_chay_chai_cher_chax", "jhae_jhay_jhai_jher_jhax",
        "hae_hay_hai_her_hax", "mae_may_mai_mer_max", "nae_nay_nai_ner_nax", "lae_lay_lai_ler_lax",
        "rae_ray_rai_rer_rax", "wae_way_wai_wer_wax", "yae_yay_yai_yer_yax",
        # 3. Extra oo / oww / oy / aw / ih CV transitions (including dhaw, thoww, zoww, etc.)
        "boo_boww_boy_baw_bih", "poo_poww_poy_paw_pih", "doo_doww_doy_daw_dih", "too_toww_toy_taw_tih",
        "goo_goww_goy_gaw_gih", "koo_koww_koy_kaw_kih", "foo_foww_foy_faw_fih", "voo_voww_voy_vaw_vih",
        "thoo_thoww_thoy_thaw_thih", "dhoo_dhoww_dhoy_dhaw_dhih", "soo_soww_soy_saw_sih", "zoo_zoww_zoy_zaw_zih",
        "shoo_showw_shoy_shaw_shih", "zhoo_zhoww_zhoy_zhaw_zhih", "choo_choww_choy_chaw_chih", "jhoo_jhoww_jhoy_jhaw_jhih",
        "hoo_howw_hoy_haw_hih", "moo_moww_moy_maw_mih", "noo_noww_noy_naw_nih", "loo_loww_loy_law_lih",
        "roo_roww_roy_raw_rih", "woo_woww_woy_waw_wih", "yoo_yoww_yoy_yaw_yih",
        # 4. Isolated coda releases (`|` inserts 250ms silence between words -> pure V -> C -> sil!)
        "aht|iht|eht|aet|ayt|ert|axt|uut",
        "ahd|ihd|ehd|aed|ayd|erd|axd|uud",
        "ahk|ihk|ehk|aek|ayk|erk|axk|uuk",
        "ahp|ihp|ehp|aep|ayp|erp|axp|uup",
        "ahb|ihb|ehb|aeb|ahg|ihg|ehg|aeg",
        "ahf|ihf|ehf|aef|ahv|ihv|ehv|aev",
        "ahth|ihth|aeth|ahdh|ihdh|aedh",
        "ahs|ihs|ehs|aes|ahz|ihz|awz|erz",
        "ahsh|ihsh|ahzh|ihzh|ahch|ihch|ahjh|ihjh",
        "ahm|ihm|ehm|aem|aym|erm|axm|uhm",
        "ahn|ihn|ehn|aen|ayn|ern|axn|uhn",
        "ahng|ihng|ehng|aeng|ahl|ihl|ail|axl|erl|aar|ihr|ehr",
        "aark|aart|aard|aarm|aarn",
        # 5. Alveolar flap `dx` (shot/but/land/water) + full vowel CV/VC coverage
        "shaadx|buhdx|laendx|ahdx|ihdx|ehdx|aedx",
        "dxah_dxax_dxih_dxeh_dxay_dxai_dxee_dxuu",
        "dxer_dxoh_dxaw_dxuh_dxae_dxoo_dxoy_dxoww",
        "uhdx_axdx_erdx_ohdx_awdx_eedx_uudx_aidx",
        # 6. Full `ah` (token `uh`) and `ax` (schwa) VC coverage (two highest-frequency English vowels!)
        "uht_uhk_uhp_uhd_uhg_uhb_uhs_uhz",
        "uhf_uhv_uhth_uhdh_uhsh_uhzh_uhch_uhjh",
        "uhm_uhn_uhng_uhl_uhr_uhw_uhy_uhh",
        "axt_axk_axp_axd_axg_axb_axs_axz",
        "axf_axv_axth_axdh_axsh_axzh_axch_axjh",
        "axm_axn_axng_axl_axr_axw_axy_axh",
        # 7. Missing VC transitions on er/ow/ey/ay/uw/iy/ao (comfort/rather/no/place/miles/forever)
        "erb_erd_ert_erk_erp_erz_ers_erm_ern_erw",
        "ohp_ohk_oht_ohd_ohm_ohn_ohs_ohz_ohl_ohv",
        "ays_ayk_ayt_ayd_aym_ayn_ayv_ayz_ayl_ayb",
        "aid_ait_aim_ain_ail_aiz_aiv_ais_aib_aik",
        # 8. Complete `tr`, `dr`, `ng` vowel coverage
        "trah_tree_truu_trae_tray_trih_treh_troh",
        "truh_trax_trai_traw_trer_troo_troy_troww",
        "drah_dree_druu_drae_dray_drih_dreh_droh",
        "druh_drax_drai_draw_drer_droo_droy_droww",
        "ahng_ihng_ehng_aeng_uhng_axng_awng_ohng",
        "ngah_ngih_ngeh_ngae_nguh_ngax_ngee_nguu",
        # 9. High-frequency English CC legato transitions (cross-word & cluster smoothness)
        "ahmf_ihmf_uhmf_ehmf_ahmp_ahmz_ahmd_ahmt_ahms_ahmw",
        "ailz_aylz_ohlz_uhlz_ahld_ahlt_ahlk_ahlp_ahlf_ahlv_ahlm_ahln_ahlw_ahly",
        "ahzf_ihzf_ahzl_ahzy_ahzm_ahzw_ahzs_ahzd_ahkb_ihkb",
        "ahns_ahnd_ahnt_ahnk_ahnz_ahnw_ahny_ahnl_ahnm_ahnf_ahnv_ahndh",
        "ahrb_ahrd_ahrt_ahrk_ahrp_ahrf_ahrv_ahrm_ahrn_ahrl_ahrw_ahry_ahrs_ahrz",
        "ahts_ahtw_ahty_ahtm_ahtn_ahtl_ahds_ahdw_ahdy_ahdm_ahdn_ahdl_ahdb",
        "ahks_ahkt_ahkw_ahkl_ahkr_ahps_ahpt_ahpl_ahpr_ahst_ahsk_ahsp",
        "ahsm_ahsn_ahsl_ahsw_ahsf_ahft_ahfs_ahfl_ahfr_ahfm_ahfn",
        "ahvd_ahvz_ahvm_ahvn_ahvl_ahvy_ahvt_ihvt_ahdhm_ahdhz_ahdhw_ahths_ahthr",
        "ahngk_ahngz_ahngd_ahngs_ahngw_ahngl_ahngm_ahsht_ahshm_ahshw",
        # 10. High-frequency English VV legato transitions (smooth vowel-to-vowel glides)
        "ai_ae_ai_ax_ee_ax_uu_ax_ay_ax_oh_ax_er_ax_aw_ax",
        "ee_ah_ee_ih_ee_eh_ee_ae_ee_uu_ee_oh_ee_er_ee_uh",
        "uu_ah_uu_ih_uu_eh_uu_ae_uu_ee_uu_oh_uu_er_uu_uh",
        "oh_ah_oh_ih_oh_eh_oh_ae_oh_ee_oh_uu_oh_er_oh_uh",
        "ay_ah_ay_ih_ay_eh_ay_ee_ay_uu_ai_ah_ai_ih_ai_ee",
        "er_ah_er_ih_er_eh_er_ae_er_ee_er_uu_er_oh_er_uh",
        "krah_kree_kruu_krae_kray",
        "prah_pree_pruu_brah_bree_frah_free_grah_gree",
        "plah_plee_klah_klee_flah_flee_slah_slee_stah_skah_spah",
    ]
    return out


def _greedy_vsampa(tok: str, table: List[Tuple[str, str]], bank_phones: Set[str], language: str = "") -> Tuple[Optional[str], List[Optional[str]]]:
    """Parse token into (vsampa_string, per_phone_r2_overrides).
    Per-phone override is None unless a synthetic allophone like English `dx` was requested."""
    out: List[str] = []
    overrides: List[Optional[str]] = []
    i = 0
    t = tok.lower()
    while i < len(t):
        for k, v in table:
            if t.startswith(k, i):
                for part in v.split():
                    if part == "__DX__":
                        vs_dx = "4" if ("4" in bank_phones) else "d"
                        out.append(vs_dx)
                        overrides.append("dx")
                    elif not bank_phones or part in bank_phones:
                        out.append(part)
                        overrides.append(None)
                    elif part.rstrip("_ht:") in bank_phones:
                        out.append(part.rstrip("_ht:"))
                        overrides.append(None)
                    else:
                        out.append(part)
                        overrides.append(None)
                i += len(k)
                break
        else:
            i += 1
    if language == "english" and out:
        # Promote syllable-initial stops/liquids before vowels to aspirated OpenV5 onset allophones
        # (never promote synthetic `dx` flap tokens to aspirated `dh`!)
        for idx in range(len(out) - 1):
            if overrides[idx] is None and out[idx] in _EN_ONSET_ALLOPHONES and out[idx + 1] in _EN_VOWELS:
                allo = _EN_ONSET_ALLOPHONES[out[idx]]
                if not bank_phones or allo in bank_phones:
                    out[idx] = allo
    return (" ".join(out), overrides) if out else (None, [])


def map_vsampa_to_r2(vs_ph: str, language: str) -> str:
    if vs_ph in ("Sil", "sil", "pau", "*in", "*out") or (vs_ph == "R" and language != "english"):
        return "sil"
    if vs_ph in ("Asp", "br", "br1", "br2", "br3", "br4", "br5", "*br01", "*br02"):
        return "br"
    if vs_ph == "?":
        return "cl"
    return _VSAMPA_TO_R2.get(language, {}).get(vs_ph, vs_ph)


_MIDI_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name_to_midi(name: str) -> int:
    m = re.fullmatch(r"\s*([A-Ga-g])([#bB]?)(-?\d+)\s*", name)
    if not m:
        return 60
    return max(24, min(96, (int(m.group(3)) + 1) * 12 + _NOTE_SEMI.get((m.group(1) + m.group(2)).upper(), 0)))


def midi_to_note_name(midi: int) -> str:
    return f"{_MIDI_NAMES[midi % 12]}{(midi // 12) - 1}"


def detect_ddi_native_pitches(ddi_path: Path, max_pitches: int = 6) -> List[Tuple[str, int]]:
    """Read native recorded STAp/ARTp pitch tiers directly from a V2-V5 .ddi file.
    Uses combined STAp+ARTp density to identify each voicebank's main pitch tiers, then locks
    each tier's exact target pitch to its stationary vowel (STAp) median so OpenV5 hits
    ratio=1.0 (preserving full raw .ddb inter-harmonic spectrum without comb-filter voids).
    """
    raw = ddi_path.read_bytes()
    all_buckets: Dict[int, List[float]] = {}
    sta_buckets: Dict[int, List[float]] = {}
    for tag in (b"STAp", b"ARTp"):
        pos = 0
        while True:
            idx = raw.find(tag, pos)
            if idx < 0 or idx + 34 > len(raw):
                break
            pos = idx + 4
            named, stubs = struct.unpack_from("<II", raw, idx + 8)
            if named > 1 or stubs > 1:
                continue
            pitch_cents = struct.unpack_from("<f", raw, idx + 26)[0]
            if not math.isfinite(pitch_cents) or not (-3600.0 <= pitch_cents <= 3600.0):
                continue
            abs_cents = 6900.0 + pitch_cents
            midi = int(round(abs_cents / 100.0))
            if 33 <= midi <= 96:
                all_buckets.setdefault(midi, []).append(abs_cents)
                if tag == b"STAp":
                    sta_buckets.setdefault(midi, []).append(abs_cents)
    if not all_buckets:
        return [("A3", 5700), ("D4", 6200)]
    peaks: List[Tuple[int, int, int]] = []
    for midi, vals in sorted(all_buckets.items(), key=lambda kv: -len(kv[1])):
        if any(abs(midi - pm) <= 2 for pm, _, _ in peaks):
            continue
        cluster_cnt = sum(len(vs) for m, vs in all_buckets.items() if abs(m - midi) <= 1)
        # Lock exact target pitch to stationary vowels (STAp) in this MIDI bin when available
        exact_sta = sorted(sta_buckets.get(midi, []))
        if len(exact_sta) >= 3:
            med_cents = int(round(exact_sta[len(exact_sta) // 2]))
        else:
            exact_all = sorted(vals)
            med_cents = int(round(exact_all[len(exact_all) // 2]))
        peaks.append((midi, cluster_cnt, med_cents))
    if not peaks:
        return [("A3", 5700), ("D4", 6200)]
    top_cnt = max(cnt for _, cnt, _ in peaks)
    kept = [(m, mc) for m, cnt, mc in peaks if cnt >= max(3, int(top_cnt * 0.12))][:max_pitches]
    return [(midi_to_note_name(m), mc) for m, mc in sorted(kept, key=lambda x: x[0])]


# =============================================================================
# 2. Path Discovery & Bank Inspection
# =============================================================================

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def find_openv5_binary(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"OpenV5 binary not found: {p}")
    addon_dir = Path(__file__).resolve().parent
    names = ("openv5_render.exe", "openv5_render") if os.name == "nt" else ("openv5_render", "openv5_render.exe")
    for d in (addon_dir / "bin", addon_dir, _repo_root() / "tools" / "openv5" / "build", _repo_root()):
        for nm in names:
            if (d / nm).is_file():
                return d / nm
    for nm in names:
        if found := shutil.which(nm):
            return Path(found)
    raise FileNotFoundError("openv5_render binary not found. Place it in addons/silica-openv5-port/bin/ or pass --openv5-bin.")


def inspect_bank(openv5_bin: Path, ddi_path: Path) -> Tuple[str, str, Set[str]]:
    proc = subprocess.run([str(openv5_bin), str(ddi_path), "--list"], capture_output=True, text=True, encoding="utf-8", errors="replace", **_WIN_FLAGS)
    if proc.returncode != 0:
        rc_hex = f"0x{proc.returncode & 0xFFFFFFFF:08X}"
        hint = " (Windows STATUS_DLL_NOT_FOUND: rebuild openv5_render.exe statically)" if (proc.returncode & 0xFFFFFFFF) == 0xC0000135 else ""
        detail = (proc.stderr.strip() or proc.stdout.strip() or "(no output)")
        raise RuntimeError(f"openv5_render --list failed (code {proc.returncode} / {rc_hex}){hint}: {detail}")
    out = proc.stdout
    lines = out.splitlines()
    gen = lines[1].split(",")[0].strip() if len(lines) >= 2 else "V2-V5"
    phones: Set[str] = set()
    in_ph = False
    for ln in lines:
        if ln.strip().lower() == "phonemes:":
            in_ph = True
            continue
        if in_ph:
            if not ln.strip() or ln.strip().startswith("effect library"):
                break
            phones.update(ln.split())
    # Detect language from --list header or phoneme inventory (supports JP, EN, ZH, ES, KO)
    m = re.search(r"lyric language:\s*([A-Za-z]+)", out, re.IGNORECASE)
    lv = m.group(1).lower() if m else ""
    if "english" in lv:
        lang = "english"
    elif "mandarin" in lv or "chinese" in lv:
        lang = "mandarin"
    elif "korean" in lv or ({"p_t", "t_t", "k_t"} & phones):
        lang = "korean"
    elif "spanish" in lv or ({"B", "D", "L"} & phones) or ("rr" in phones and "J" in phones):
        lang = "spanish"
    elif "japanese" in lv:
        lang = "japanese"
    else:
        lang = "japanese"
    return gen, lang, phones


# =============================================================================
# 3. Default Reclist -> Flat-Pitch Batched OpenV5 Score
# =============================================================================

def _split_reclist_line_to_notes(line: str, language: str, bank_phones: Set[str]) -> List[Tuple[Dict[str, str], List[Optional[str]], bool]]:
    """Split a reclist line into [(note_spec, r2_overrides, gap_after), ...].
    When tokens are separated by `|`, sets `gap_after=True` so OpenV5 inserts a clean
    silence gap between words (preventing coda-stop coarticulation into the next word)."""
    groups = [g.strip() for g in line.strip().split("|") if g.strip()]
    notes: List[Tuple[Dict[str, str], List[Optional[str]], bool]] = []
    for gi, grp in enumerate(groups):
        toks = [t.strip() for t in re.split(r"[\s_]+", grp) if t.strip()]
        grp_start = len(notes)
        for tok in toks:
            tl = tok.lower()
            if tl == "br" and (len(toks) == 1 or language != "english"):
                br_ph = next((b for b in ("br1", "br2", "br3", "Asp") if b in bank_phones), None)
                if br_ph:
                    if notes:
                        sp_p, ovr_p, _ = notes[-1]
                        notes[-1] = (sp_p, ovr_p, True)
                    notes.append(({"phonemes": br_ph}, [None], True))
                continue
            if tl in ("sil", "pau", "r", "-", "cl", "br", "q"):
                continue
            if language == "japanese":
                for sp in _jp_tok_to_notes(tok, bank_phones):
                    notes.append((sp, [], False))
            elif language == "mandarin":
                # Prefer V+CV split first so `abo`->`a,bo`, `ane`->`a,ne`, `eni`->`e,ni`
                m_vcv = _ZH_VCV_RE.match(tl)
                if m_vcv:
                    parts = [m_vcv.group(1), m_vcv.group(2)]
                else:
                    parts = _ZH_SYL_RE.findall(tl) if len(tl) >= 2 else [tl]
                for p in (parts or [tl]):
                    notes.append(({"lyric": p}, [], False))
            elif language == "english":
                vs, ovr = _greedy_vsampa(tok, _EN_TOK_MAP, bank_phones, "english")
                if vs:
                    notes.append(({"phonemes": vs}, ovr, False))
            elif language == "spanish":
                vs, ovr = _greedy_vsampa(tok, _ES_TOK_MAP, bank_phones)
                if vs:
                    for syl in _split_vsampa_syllables(vs.split(), _ES_VOWELS):
                        notes.append(({"phonemes": " ".join(syl)}, [None] * len(syl), False))
            elif language == "korean":
                vs, ovr = _greedy_vsampa(tok, _KO_TOK_MAP, bank_phones)
                if vs:
                    for syl in _split_vsampa_syllables(vs.split(), _KO_VOWELS):
                        notes.append(({"phonemes": " ".join(syl)}, [None] * len(syl), False))
        # Mark silence gap after this group if more `|`-separated groups follow
        if gi + 1 < len(groups) and len(notes) > grp_start:
            sp_last, ovr_last, _ = notes[-1]
            notes[-1] = (sp_last, ovr_last, True)
    # Auto-isolate built-in English VC/VCC coda lines (e.g. aht_iht_uuth_ehth, ahkt_ehpt_ihft_uhks)
    # where every note starts with a vowel and ends with a consonant -> prevents `t -> uw` ("-chu") bleed!
    _vc_vowels = {"english": _EN_VOWELS, "spanish": _ES_VOWELS, "korean": _KO_VOWELS}.get(language)
    if _vc_vowels is not None and len(groups) == 1 and len(notes) >= 2:
        all_vc = True
        for sp, _, _ in notes:
            phs = sp.get("phonemes", "").split()
            if len(phs) < 2 or phs[0] not in _vc_vowels or phs[-1] in _vc_vowels:
                all_vc = False
                break
        if all_vc:
            notes = [(sp, ovr, (i + 1 < len(notes))) for i, (sp, ovr, _) in enumerate(notes)]
    return notes


def build_batch_score(
    lines: Sequence[Tuple[int, str]],
    language: str,
    midi: int,
    bank_phones: Set[str],
    target_cents: Optional[int] = None,
    note_ticks: int = 480,
    coda_gap_ticks: int = 240,
    gap_ticks: int = 960,
) -> Tuple[Dict[str, object], List[Tuple[int, str, int, int, Dict[int, List[Optional[str]]]]]]:
    notes: List[Dict[str, object]] = []
    meta: List[Tuple[int, str, int, int, Dict[int, List[Optional[str]]]]] = []
    tick = 480  # 500 ms pre-roll so Note 0 never clips pre-attack consonants on V2-V5 banks
    for idx, raw in lines:
        specs = _split_reclist_line_to_notes(raw, language, bank_phones)
        if not specs:
            continue
        n0 = len(notes)
        note_overrides: Dict[int, List[Optional[str]]] = {}
        for sp, ovr, gap_after in specs:
            ni = len(notes)
            notes.append({"startTick": tick, "durationTick": note_ticks, "pitch": midi, "velocity": 64, "opening": 127, **sp})
            if any(x is not None for x in ovr):
                note_overrides[ni] = ovr
            tick += note_ticks + (coda_gap_ticks if gap_after else 0)
        meta.append((idx, raw, n0, len(notes), note_overrides))
        tick += gap_ticks
    cents = target_cents if target_cents is not None else (midi * 100)
    score: Dict[str, object] = {
        "tempoBpm": 120.0,
        "notes": notes,
        "pitchCurves": [{"ticks": [0, max(480, tick)], "cents": [cents, cents]}],
        "controllers": [
            # Exact neutral pass-through in OpenV5 Synthesizer:
            # Brightness=64 -> bri=1.0, cle=0.0 (zero EPR tilt distortion or 10 kHz clearness boost)
            {"name": "Dynamics", "events": [{"tick": 0, "value": 127}]},
            {"name": "Brightness", "events": [{"tick": 0, "value": 64}]},
            {"name": "Clearness", "events": [{"tick": 0, "value": 0}]},
            {"name": "Gender", "events": [{"tick": 0, "value": 64}]},
        ],
    }
    return score, meta


# =============================================================================
# 4. Float32 WAV + `--positions` Slicer -> WAV + HTK `.lab`
# =============================================================================

def _read_wav_f32(path: Path) -> Tuple[List[float], int]:
    raw = path.read_bytes()
    pos, fmt_tag, ch, sr, bits, data = 12, 1, 1, SAMPLE_RATE, 16, b""
    while pos + 8 <= len(raw):
        cid, csz = raw[pos : pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        chunk = raw[pos + 8 : pos + 8 + csz]
        pos += 8 + csz + (csz & 1)
        if cid == b"fmt " and len(chunk) >= 16:
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
        elif cid == b"data":
            data = chunk
            break
    if fmt_tag == 3 and bits == 32:
        a = array.array("f")
        a.frombytes(data[: (len(data) // 4) * 4])
        return (list(a[::ch]) if ch > 1 else list(a)), sr
    a = array.array("h")
    a.frombytes(data[: (len(data) // 2) * 2])
    return [v / 32768.0 for v in (a[::ch] if ch > 1 else a)], sr


def _clean_silence_regions(clip: List[float], lab: Sequence[Tuple[float, float, str]], sr: int) -> List[float]:
    """Zero out OpenV5 pre-attack/post-release transient bleed inside `sil` segments
    using smooth 8 ms cosine tapers while preserving 10 ms guard around real speech."""
    n = len(clip)
    out = list(clip)
    guard = int(round(0.010 * sr))
    fade = int(round(0.008 * sr))
    for i, (a, b, ph) in enumerate(lab):
        if ph != "sil":
            continue
        s0 = max(0, int(round(a * sr)))
        s1 = min(n, int(round(b * sr)))
        # Keep small guard next to adjacent speech so plosive closures/releases stay intact
        z0 = s0 if i == 0 else min(s1, s0 + guard)
        z1 = s1 if i == len(lab) - 1 else max(z0, s1 - guard)
        if z1 <= z0:
            continue
        # Fade out into silence (if preceded by speech)
        if i > 0:
            f0 = max(s0, z0 - fade)
            flen = z0 - f0
            for k in range(flen):
                w = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / float(flen + 1)))
                out[f0 + k] *= w
        # Hard-zero interior silence
        for k in range(z0, z1):
            out[k] = 0.0
        # Fade in out of silence (if followed by speech)
        if i < len(lab) - 1:
            f1 = min(s1, z1 + fade)
            flen = f1 - z1
            for k in range(flen):
                w = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / float(flen + 1)))
                out[z1 + k] *= w
    return out


def _write_wav_i16(path: Path, samples: Sequence[float], sr: int, target_peak: float = 0.707) -> None:
    peak = max((abs(v) for v in samples), default=0.0)
    # Normalize quiet OpenV5 float32 output up to target_peak (-3 dBFS for speech, -18 dBFS for standalone breath)
    # before 16-bit quantization so quiet consonants preserve full bit depth without over-boosting standalone `br`.
    scale = (target_peak / peak) if peak > 1e-4 else 1.0
    pcm = array.array("h", (max(-32767, min(32767, int(round(v * scale * 32767.0)))) for v in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def slice_batch(
    batch_wav: Path,
    pos_json: Path,
    meta: Sequence[Tuple[int, str, int, int, Dict[int, List[Optional[str]]]]],
    language: str,
    out_dir: Path,
) -> int:
    samples, sr = _read_wav_f32(batch_wav)
    by_note = {int(x["note"]): x for x in json.loads(pos_json.read_text(encoding="utf-8"))}
    total_dur, written, pad = len(samples) / float(sr), 0, 0.18

    for line_idx, raw_line, n0, n1, note_overrides in meta:
        segs: List[Tuple[float, float, str]] = []
        _merge_tr = language == "english" and (raw_line.startswith("trah_tree_truu_trae_tray") or raw_line.startswith("truh_trax_"))
        _merge_dr = language == "english" and (raw_line.startswith("drah_dree_druu_drae_dray") or raw_line.startswith("druh_drax_"))
        for ni in range(n0, n1):
            it = by_note.get(ni)
            if not it:
                continue
            phs, bnds = it.get("phonemes", []), it.get("bounds", [])
            ovr = note_overrides.get(ni, [])
            note_segs: List[Tuple[float, float, str]] = []
            for pi, vp in enumerate(phs):
                if pi + 1 < len(bnds) and bnds[pi + 1] > bnds[pi] + 1e-4:
                    r2_ph = ovr[pi] if (pi < len(ovr) and ovr[pi]) else map_vsampa_to_r2(str(vp), language)
                    note_segs.append((float(bnds[pi]), float(bnds[pi + 1]), r2_ph))
            # Merge t+r -> `tr` and d+r -> `dr` on dedicated English affricate supplement lines
            if (_merge_tr or _merge_dr) and len(note_segs) >= 2:
                m_segs: List[Tuple[float, float, str]] = []
                k = 0
                while k < len(note_segs):
                    if _merge_tr and k + 1 < len(note_segs) and note_segs[k][2] == "t" and note_segs[k + 1][2] == "r":
                        m_segs.append((note_segs[k][0], note_segs[k + 1][1], "tr"))
                        k += 2
                    elif _merge_dr and k + 1 < len(note_segs) and note_segs[k][2] == "d" and note_segs[k + 1][2] == "r":
                        m_segs.append((note_segs[k][0], note_segs[k + 1][1], "dr"))
                        k += 2
                    else:
                        m_segs.append(note_segs[k])
                        k += 1
                note_segs = m_segs
            segs.extend(note_segs)
        if not segs:
            continue

        t_start, t_end = max(0.0, segs[0][0] - pad), min(total_dur, segs[-1][1] + pad)
        s0, s1 = int(round(t_start * sr)), min(len(samples), int(round(t_end * sr)))
        if s1 - s0 < int(0.05 * sr):
            continue
        clip = samples[s0:s1]
        dur = len(clip) / float(sr)

        lab: List[Tuple[float, float, str]] = []
        cur = 0.0
        for a, b, ph in segs:
            ra, rb = max(cur, a - t_start), min(dur, b - t_start)
            if rb <= ra + 1e-4:
                continue
            if ra > cur + 0.005:
                lab.append((cur, ra, "sil"))
            elif lab:
                ra = cur
            lab.append((ra, rb, ph))
            cur = rb
        if dur > cur + 0.005:
            lab.append((cur, dur, "sil"))
        elif lab:
            lab[-1] = (lab[-1][0], dur, lab[-1][2])

        merged: List[Tuple[float, float, str]] = []
        for a, b, p in lab:
            if merged and merged[-1][2] == "sil" and p == "sil":
                merged[-1] = (merged[-1][0], b, "sil")
            else:
                merged.append((a, b, p))

        clip = _clean_silence_regions(clip, merged, sr)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "", raw_line.replace("|", "_"))[:48].strip("_") or f"take_{line_idx:03d}"
        fname = f"{line_idx:03d}_{stem}"
        _is_breath_only = all(p in ("sil", "br", "cl") for _, _, p in merged)
        _write_wav_i16(out_dir / f"{fname}.wav", clip, sr, target_peak=(0.22 if _is_breath_only else 0.707))
        (out_dir / f"{fname}.lab").write_text(
            "\n".join(f"{int(round(a * 1e7))} {int(round(b * 1e7))} {p}" for a, b, p in merged if b > a) + "\n",
            encoding="utf-8",
        )
        written += 1
    return written


# =============================================================================
# 5. End-to-End Runner (Render -> Project -> Silica R2 Compile)
# =============================================================================

def run_port(args: argparse.Namespace) -> int:
    ddi = Path(args.ddi).resolve()
    if ddi.is_dir():
        hits = sorted(ddi.glob("*.ddi"))
        if hits:
            ddi = hits[0]
    if not ddi.is_file():
        print(f"[Error] .ddi not found: {ddi}", flush=True)
        return 1

    ov5 = find_openv5_binary(args.openv5_bin)
    gen, det_lang, bank_phones = inspect_bank(ov5, ddi)
    lang = args.language.strip().lower() if args.language.strip().lower() in _VSAMPA_TO_R2 else det_lang
    print(f"[VOCA2SYNTHV] {ddi.stem} ({gen}) | language={lang} | bank_phones={len(bank_phones)}", flush=True)

    if args.reclist:
        rec_path = Path(args.reclist)
    else:
        roots = [_repo_root(), _repo_root().parent, Path.cwd(), Path.cwd().parent]
        rec_path = next((r / "reclists" / lang / "reclist.txt" for r in roots if (r / "reclists" / lang / "reclist.txt").is_file()), _repo_root() / "reclists" / lang / "reclist.txt")
    if not rec_path.is_file():
        print(f"[Error] Default reclist not found: {rec_path}", flush=True)
        return 1
    raw_lines = [ln.strip() for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lang == "english" and not args.reclist:
        raw_lines.extend(_english_supplement_lines())
    if not args.reclist and lang != "korean" and any(b in bank_phones for b in ("br1", "br2", "br3", "Asp")) and not any(ln.strip().lower() == "br" for ln in raw_lines):
        raw_lines.append("br")
    lines = [(i, ln) for i, ln in enumerate(raw_lines, 1)]

    if args.pitches.strip():
        pitch_specs = [(p.strip().upper(), note_name_to_midi(p.strip().upper()) * 100) for p in args.pitches.split(",") if p.strip()]
    else:
        pitch_specs = detect_ddi_native_pitches(ddi)
    print(f"[VOCA2SYNTHV] Target pitches: {', '.join(f'{n} ({c/100:.2f})' for n, c in pitch_specs)}", flush=True)
    voice_name = (args.name or ddi.stem).strip()
    out_nofs = Path(args.output).resolve()
    out_nofs.parent.mkdir(parents=True, exist_ok=True)
    proj_dir = Path(args.project_dir).resolve() if args.project_dir else (out_nofs.parent / f"{out_nofs.stem}_project")
    workers = int(args.workers) if int(args.workers) > 0 else max(1, min(8, os.cpu_count() or 4))

    def _resolve_ddi(raw_path: str) -> Optional[Path]:
        p = Path(raw_path).resolve()
        if p.is_file() and p.suffix.lower() == ".ddi":
            return p
        if p.is_dir():
            hits = sorted(p.glob("*.ddi"))
            return hits[0] if hits else None
        return None

    def _render_bank_group(tmp: Path, bank_ddi: Path, b_phones: Set[str], group_name: str, midi: int, target_cents: Optional[int] = None) -> int:
        safe_g = re.sub(r"[^A-Za-z0-9_-]+", "_", group_name).strip("._") or "Main"
        g_dir = proj_dir / "wav" / safe_g
        g_dir.mkdir(parents=True, exist_ok=True)
        batches = [lines[i : i + args.batch_size] for i in range(0, len(lines), args.batch_size)]
        print(f"[VOCA2SYNTHV] Rendering {group_name} ({midi_to_note_name(midi)}, {len(lines)} lines in {len(batches)} batches)...", flush=True)

        def _job(bi: int, chunk: Sequence[Tuple[int, str]]) -> int:
            sc, meta = build_batch_score(chunk, lang, midi, b_phones, target_cents=target_cents)
            if not sc["notes"]:
                return 0
            sc_p, wav_p, pos_p = tmp / f"{safe_g}_{bi}.json", tmp / f"{safe_g}_{bi}.wav", tmp / f"{safe_g}_{bi}_pos.json"
            sc_p.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run([str(ov5), str(bank_ddi), str(sc_p), str(wav_p), "--positions", str(pos_p)], capture_output=True, text=True, encoding="utf-8", errors="replace", **_WIN_FLAGS)
            if proc.returncode != 0 or not wav_p.is_file() or not pos_p.is_file():
                detail = (proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}")
                raise RuntimeError(f"Batch {bi} failed: {detail}")
            return slice_batch(wav_p, pos_p, meta, lang, g_dir)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            return sum(f.result() for f in [ex.submit(_job, i, ch) for i, ch in enumerate(batches)])

    # Wipe stale wav/ takes from any previous run on the same project folder so old lines never leak into .nofs
    wav_root = proj_dir / "wav"
    if wav_root.is_dir():
        shutil.rmtree(wav_root, ignore_errors=True)

    sub_libs: List[Dict[str, object]] = []
    total = 0
    with tempfile.TemporaryDirectory(prefix="silica_ov5_") as td:
        tmp = Path(td)
        for pitch, p_cents in pitch_specs:
            total += _render_bank_group(tmp, ddi, bank_phones, pitch, note_name_to_midi(pitch), target_cents=p_cents)
            sub_libs.append({"name": pitch, "is_vocal_mode": False})
        for spec in (args.voice_color or []):
            if "=" not in spec:
                continue
            cname, cpath = [s.strip() for s in spec.split("=", 1)]
            cddi = _resolve_ddi(cpath)
            if not cname or not cddi:
                print(f"[VOCA2SYNTHV] Skipping invalid voice color '{spec}' (no .ddi found).", flush=True)
                continue
            safe_cname = re.sub(r"[^A-Za-z0-9-]+", "", cname) or "Color"
            _, _, c_phones = inspect_bank(ov5, cddi)
            c_pitches = detect_ddi_native_pitches(cddi)
            for c_note, c_cents in c_pitches:
                gname = f"{safe_cname}_{c_note}" if len(c_pitches) > 1 else safe_cname
                total += _render_bank_group(tmp, cddi, c_phones, gname, note_name_to_midi(c_note), target_cents=c_cents)
                sub_libs.append({"name": gname, "is_vocal_mode": True})

    if total == 0:
        print("[Error] Rendered 0 takes.", flush=True)
        return 1

    phoneset = {"japanese": "romaji", "english": "arpabet"}.get(lang, "xsampa")
    sldb = proj_dir / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', voice_name) or 'voice'}.sldb"
    sldb.write_text(json.dumps({
        "name": voice_name, "version": args.version or "100", "vendor": args.vendor or "Silica Creator",
        "language": lang, "phoneset": phoneset, "profile_png": args.profile or "", "background_png": args.background or "",
        "sub_libraries": sub_libs, "rules": [],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[VOCA2SYNTHV] Rendered {total} takes -> {sldb}", flush=True)
    if args.project_only:
        return 0

    search_roots = [_repo_root(), _repo_root().parent, Path.cwd(), Path.cwd().parent]
    builder = next((r / rel for r in search_roots for rel in ("addons/silica-importers/silica_r2_builder.py", "python/silica_r2_builder.py") if (r / rel).is_file()), None)
    if not builder:
        print("[Error] silica_r2_builder.py not found.", flush=True)
        return 1
    cmd = [
        sys.executable, str(builder), "build",
        "--project", str(proj_dir),
        "--output", str(out_nofs),
        "--name", voice_name,
        "--version", args.version or "100",
        "--vendor", args.vendor or "Silica Creator",
        "--pitch", "keep",
    ]
    if args.profile and Path(args.profile).is_file():
        cmd += ["--profile", args.profile]
    if args.background and Path(args.background).is_file():
        cmd += ["--background", args.background]
    if args.store_llsm:
        cmd.append("--store-llsm")
    if args.export_sfpk:
        cmd.append("--export-sfpk")
    print(f"[VOCA2SYNTHV] Compiling R2 STD voicebank via {builder.name}...", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(builder.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_WIN_FLAGS,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    rc = proc.wait()
    if rc != 0:
        print(f"[Error] silica_r2_builder.py failed with exit code {rc}.", flush=True)
        return rc
    if not out_nofs.is_file():
        print(f"[Error] Expected output .nofs was not created: {out_nofs}", flush=True)
        return 1

    print(f"[VOCA2SYNTHV] Done -> {out_nofs}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="silica_openv5_port.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    for sub_name in ("vocaloid", "port"):
        sp = sub.add_parser(sub_name)
        sp.add_argument("--ddi", required=True)
        sp.add_argument("--output", required=True)
        sp.add_argument("--name", default="")
        sp.add_argument("--vendor", default="Silica Creator")
        sp.add_argument("--profile", default="")
        sp.add_argument("--background", default="")
        sp.add_argument("--language", default="")
        sp.add_argument("--version", default="100")
        sp.add_argument("--export-sfpk", action="store_true")
        sp.add_argument("--store-llsm", action="store_true")
        sp.add_argument("--voice-color", action="append", default=[])
        sp.add_argument("--pitches", default="")
        sp.add_argument("--reclist", default="")
        sp.add_argument("--batch-size", type=int, default=16)
        sp.add_argument("--workers", type=int, default=0)
        sp.add_argument("--openv5-bin", default="")
        sp.add_argument("--project-dir", default="")
        sp.add_argument("--project-only", "--export-project-only", dest="project_only", action="store_true")
    return run_port(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhoneDef {
    pub name: String,
    pub category: String,
    pub voiced: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhoneTable {
    pub language: String,
    pub phoneset: String,
    pub phones: Vec<PhoneDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubLibraryDef {
    pub name: String,
    #[serde(default)]
    pub pitch: Option<String>,
    #[serde(default)]
    pub is_default: bool,
    #[serde(default)]
    pub is_vocal_mode: bool,
    #[serde(default)]
    pub alias: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubstitutionRule {
    pub weight: f64,
    pub target: [String; 5],
    pub source: [String; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S5dbManifest {
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub vendor: Option<String>,
    pub language: String,
    pub phoneset: String,
    #[serde(default)]
    pub profile_png: Option<String>,
    #[serde(default)]
    pub background_png: Option<String>,
    #[serde(default)]
    pub phone_table: Option<PhoneTable>,
    #[serde(default)]
    pub sub_libraries: Vec<SubLibraryDef>,
    #[serde(default)]
    pub rules: Vec<SubstitutionRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleJson {
    pub filename: String,
    pub phonemes: Vec<String>,
    pub boundaries: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealthStatus {
    Ok,
    Warning(String),
}

#[derive(Debug, Clone)]
pub struct AnnotatedSample {
    pub sample_id: String,
    pub group: String,
    pub wav_path: PathBuf,
    pub ann_path: PathBuf,
    pub is_lab: bool,
    pub phonemes: Vec<String>,
    pub boundaries: Vec<f64>,
    pub dirty: bool,
    pub health: HealthStatus,
}

#[derive(Debug, Clone)]
pub struct VoiceProject {
    pub root_dir: PathBuf,
    pub name: String,
    pub version: String,
    pub vendor: String,
    pub profile_png: String,
    pub background_png: String,
    pub language: String,
    pub phoneset: String,
    pub voiced_map: HashMap<String, bool>,
    pub groups_order: Vec<String>,
    pub samples_by_group: BTreeMap<String, Vec<AnnotatedSample>>,
    pub vocal_mode_groups: HashSet<String>,
    pub group_aliases: HashMap<String, String>,
    pub rules: Vec<SubstitutionRule>,
}

pub fn is_group_vocal_mode(group_name: &str, explicit_vc: &HashSet<String>) -> bool {
    let g_up = group_name.trim().to_ascii_uppercase();
    if explicit_vc.iter().any(|v| v.trim().eq_ignore_ascii_case(&g_up)) {
        return true;
    }
    if let Some((pref, _)) = group_name.split_once('_') {
        let p_up = pref.trim().to_ascii_uppercase();
        if explicit_vc.iter().any(|v| v.trim().eq_ignore_ascii_case(&p_up)) {
            return true;
        }
        if !p_up.is_empty()
            && !matches!(
                p_up.as_str(),
                "N" | "NORMAL" | "MAIN" | "BASE" | "DEFAULT" | "STD"
            )
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Default, Clone)]
pub struct SanitizeReport {
    pub typos_fixed: usize,
    pub phones_canonicalized: usize,
    pub skipped_unaligned: usize,
    pub skipped_bad_cons: usize,
    pub skipped_oov: usize,
}

pub fn jp_romaji_ude_41() -> [&'static str; 41] {
    [
        "a", "i", "u", "e", "o", "N", "b", "by", "ch", "cl", "d", "dy", "f", "g", "gw", "gy",
        "h", "hy", "j", "k", "kw", "ky", "m", "my", "n", "ny", "p", "py", "r", "ry", "s", "sh",
        "sil", "t", "ts", "ty", "v", "w", "y", "z", "pau",
    ]
}

pub fn default_jp_voiced_map() -> HashMap<String, bool> {
    let mut m = HashMap::new();
    for p in [
        "a", "i", "u", "e", "o", "N", "b", "by", "d", "dy", "g", "gw", "gy", "j", "m", "my", "n",
        "ny", "r", "ry", "v", "w", "y", "z",
    ] {
        m.insert(p.to_string(), true);
    }
    for p in [
        "br", "ch", "cl", "f", "h", "hy", "k", "kw", "ky", "p", "py", "s", "sh", "t", "ts", "ty", "sil",
        "pau",
    ] {
        m.insert(p.to_string(), false);
    }
    m
}

pub fn en_arpabet_ude_47() -> [&'static str; 47] {
    [
        "aa", "ae", "ah", "ao", "aw", "ax", "ay", "b", "br", "ch", "cl", "d", "dh", "dr", "dx",
        "eh", "er", "ey", "f", "g", "hh", "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow", "oy",
        "p", "pau", "q", "r", "s", "sh", "sil", "t", "th", "tr", "uh", "uw", "v", "w", "y", "z",
    ]
}

pub fn zh_xsampa_ude_57() -> [&'static str; 57] {
    [
        "a", "A", "AU", "aI", "an", "aN", "e", "eI", "en", "eN", "@", "@`", "i", "i\\", "ia",
        "iA", "iAU", "ie", "iE", "in", "iN", "io", "iOU", "iU", "o", "OU", "u", "ua", "uA",
        "uaI", "uan", "uaN", "ue", "ueI", "u@n", "uo", "y", "yE", "yn", "p", "ph", "m", "f",
        "t", "th", "n", "l", "k", "kh", "x", "ts", "tsh", "s", "ts`", "tsh`", "s`", "sil",
    ]
}

pub fn yue_xsampa_ude() -> Vec<&'static str> {
    vec!["a", "&", "A", "Q", "{", "6", "E", "9", "3", "V", "O", "8", "e", "2", "@", "7", "o", "I", "U", "i", "y", "1", "}", "M", "u", "3`", "i`", "N=", "m=", "au", "ai", "ei", "ou", "@u", "oi", "ia", "ie", "iu", ":i", ":u", "m", ":m", "F", "n", ":n", "J", "N", "N\\", ":N", "p", "ph", ":p_}", "b", "t", "th", ":t_}", "d", "k", "kh", ":k_}", "g", "?", "p\\", "B", "f", "v", "T", "D", "s", "z", "S", "Z", "s`", "z`", "C", "r\\`", "j", "M\\", "x", "R", "h", "r", "rr", "4", "l", "l\\", "L", "w", "H", "s\\", "tsh", "ts", "tSh", "tS", "ts\\h", "ts\\", "kw", "kwh", "tSw", "dZw", "l\\'", "k'", "p'", "d'", "t'", "n'", "h'", "m'", "g'", "b'", "r'", "pau", "sil", "cl", "br"]
}

pub fn es_xsampa_ude() -> Vec<&'static str> {
    vec!["a.", "&.", "A.", "Q.", "{.", "6.", "E.", "9.", "3.", "V.", "O.", "8.", "e.", "2.", "@.", "7.", "o.", "I.", "U.", "i.", "y.", "1.", "}.", "M.", "u.", "3`.", "i`.", "N=.", "m=.", "au.", "ai.", "ei.", "ou.", "@u.", "oi.", "ia.", "ie.", "iu.", ":i.", ":u.", "m.", ":m.", "F.", "n.", ":n.", "J.", "N.", "N\\.", ":N.", "p.", "ph.", ":p.", "b.", "t.", "th.", ":t.", "d.", "k.", "kh.", ":k.", "g.", "?.", "p\\.", "B.", "f.", "v.", "T.", "D.", "s.", "z.", "S.", "Z.", "s`.", "z`.", "C.", "r\\`.", "j.", "M\\.", "x.", "R.", "h.", "r.", "rr.", "4.", "l.", "l\\.", "L.", "w.", "H.", "s\\.", "ts.", "dz.", "tS.", "dZ.", "ts\\.", "dz\\.", "kw.", "kwh.", "tSw.", "dZw.", "l\\'.", "k'.", "p'.", "d'.", "t'.", "n'.", "h'.", "m'.", "g'.", "b'.", "r'.", "a", "e", "i", "o", "u", "U", "I", "y", "ll", "b", "B", "d", "D", "g", "k", "p", "t", "l", "rr", "r", "m", "n", "N", "J", "f", "s", "C", "sh", "ch", "x", "pau", "sil", "cl", "br"]
}

pub fn ko_xsampa_ude() -> Vec<&'static str> {
    vec!["4", "6", "b", "d", "dz\\", "e_o", "g", "h", "i", "j", "ts\\h", "k", "k_t", "l", "M", "M_", "m", "n", "N", "o", "p", "p_t", "s", "s_t", "t", "t_t", "ts\\_h", "u", "V", "w", "pau", "sil", "cl"]
}

pub fn fr_xsampa_ude() -> Vec<&'static str> {
    vec![
        "a", "e", "E", "@", "i", "o", "O", "9", "2", "u", "y", "E_~", "A_~", "O_~",
        "j", "H", "w", "b", "d", "f", "g", "k", "l", "m", "n", "J", "N", "p", "R",
        "s", "S", "t", "v", "z", "Z", "dZ", "pau", "sil", "cl", "br",
    ]
}

pub fn de_xsampa_ude() -> Vec<&'static str> {
    vec![
        "a", "2", "6", "9", "@", "e", "E", "i", "I", "o", "O", "u", "U", "y", "Y",
        "b", "d", "g", "k", "p", "t", "l", "m", "n", "N", "C", "j", "f", "h", "R",
        "pf", "s", "S", "tS", "ts", "v", "x", "Z", "z", "Oy", "aU", "ai", ":6",
        "pau", "sil", "cl", "br",
    ]
}

pub fn pt_xsampa_ude() -> Vec<&'static str> {
    vec![
        "a", "6", "E", "{", "e", "i", "O", "o", "u", "6~", "e~", "i~", "o~", "u~",
        "p", "b", "t", "d", "k", "g", "kw", "gw", "f", "v", "s", "z", "S", "Z",
        "m", "n", "N", "J", "l", "L", "4", "R", "r\\", "rr", "X", "w", "j",
        "w~", "j~", "tS", "dZ", "pau", "sil", "cl", "br",
    ]
}

pub fn default_rules_for_language(language: &str) -> Vec<SubstitutionRule> {
    match language.to_lowercase().as_str() {
        "english" => vec![SubstitutionRule {
            weight: 1.0,
            target: ["*".into(), "/iy/".into(), "/y/".into(), "/uw/".into(), "*".into()],
            source: ["*".into(), "~".into(), "=".into(), "=".into(), "*".into()],
        }],
        _ => Vec::new(),
    }
}

pub fn ude_phones_for_language(language: &str) -> Vec<&'static str> {
    match language.to_lowercase().as_str() {
        "english" => en_arpabet_ude_47().to_vec(),
        "mandarin" => zh_xsampa_ude_57().to_vec(),
        "cantonese" => yue_xsampa_ude(),
        "spanish" => es_xsampa_ude(),
        "korean" => ko_xsampa_ude(),
        "french" => fr_xsampa_ude(),
        "german" => de_xsampa_ude(),
        "portuguese" => pt_xsampa_ude(),
        _ => jp_romaji_ude_41().to_vec(),
    }
}

pub fn is_vowel(ph: &str) -> bool {
    matches!(
        ph,
        "a" | "i" | "u" | "e" | "o" | "N"
            | "aa" | "ae" | "ah" | "ao" | "aw" | "ax" | "ay" | "eh" | "er" | "ey" | "ih" | "iy" | "ow" | "oy" | "uh" | "uw"
            | "A" | "AU" | "aI" | "an" | "aN" | "eI" | "en" | "eN" | "@" | "@`" | "i\\" | "ia" | "iA" | "iAU"
            | "ie" | "iE" | "in" | "iN" | "io" | "iOU" | "iU" | "OU" | "ua" | "uA" | "uaI" | "uan" | "uaN"
            | "ue" | "ueI" | "u@n" | "uo" | "y" | "yE" | "yn"
            | "E" | "O" | "9" | "2" | "E_~" | "A_~" | "O_~"
            | "6" | "I" | "U" | "Y" | "Oy" | "aU" | "ai"
            | "{" | "6~" | "e~" | "i~" | "o~" | "u~"
    )
}

pub fn is_pure_vowel(ph: &str) -> bool {
    matches!(ph, "a" | "i" | "u" | "e" | "o")
}

pub fn is_silence(ph: &str) -> bool {
    matches!(ph, "sil" | "pau" | "sp" | "R" | "-")
}

pub fn is_phone_voiced(ph: &str, voiced_map: &HashMap<String, bool>) -> bool {
    if let Some(&v) = voiced_map.get(ph) {
        return v;
    }
    if is_silence(ph) || matches!(ph, "cl" | "br" | "q" | "?") {
        return false;
    }
    !matches!(
        ph,
        "p" | "t" | "k" | "ch" | "ts" | "tr" | "py" | "ty" | "ky" | "kw" | "kwh"
            | "ph" | "th" | "kh" | "tsh" | "ts\\" | "ts\\h" | "ts\\_h" | "ts`" | "tsh`" | "ts`h"
            | "s" | "sh" | "f" | "fy" | "h" | "hh" | "hy" | "x" | "X" | "s\\" | "s`" | "C" | "S" | "T"
            | "pf" | "tS" | "tSh" | "tSw" | "p_t" | "t_t" | "k_t" | "s_t"
            | ":p_}" | ":t_}" | ":k_}" | "p\\" | "k'" | "p'" | "t'" | "h'"
            | "p." | "ph." | ":p." | "t." | "th." | ":t." | "k." | "kh." | ":k." | "?."
            | "p\\." | "f." | "T." | "s." | "S." | "s`." | "C." | "x." | "h." | "s\\."
            | "ts." | "tS." | "ts\\." | "kw." | "kwh." | "tSw." | "k'." | "p'." | "t'." | "h'."
    )
}

pub fn evaluate_sample_health(phonemes: &[String], boundaries: &[f64]) -> HealthStatus {
    if boundaries.len() != phonemes.len() + 1 || phonemes.is_empty() {
        return HealthStatus::Warning("Invalid boundary count".to_string());
    }
    let mut ns_durs = Vec::new();
    let mut cons_durs = Vec::new();
    let mut has_vowel = false;
    for (i, ph) in phonemes.iter().enumerate() {
        let dt = boundaries[i + 1] - boundaries[i];
        if dt <= 0.001 {
            return HealthStatus::Warning(format!("Zero/negative span on '{ph}'"));
        }
        if !is_silence(ph) {
            ns_durs.push(dt);
            if is_vowel(ph) {
                has_vowel = true;
            } else {
                cons_durs.push(dt);
                let nxt = phonemes.get(i + 1).map(|s| s.as_str()).unwrap_or("sil");
                if ph == "n" && !is_pure_vowel(nxt) && phonemes.iter().all(|p| jp_romaji_ude_41().contains(&p.as_str())) {
                    return HealthStatus::Warning("Typo: 'n' before non-vowel (should be 'N')".to_string());
                }
                if is_pure_vowel(nxt) && dt > 0.300 {
                    return HealthStatus::Warning(format!("Long onset '{ph}' ({:.0} ms)", dt * 1000.0));
                }
            }
        }
    }
    if ns_durs.len() >= 4 {
        let min_d = ns_durs.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_d = ns_durs.iter().cloned().fold(0.0_f64, f64::max);
        let max_c = cons_durs.iter().cloned().fold(0.0_f64, f64::max);
        if (max_d - min_d) < 0.005 && max_c > 0.220 {
            return HealthStatus::Warning("Unaligned equal-grid placeholder".to_string());
        }
    }
    if !has_vowel && cons_durs.iter().any(|&d| d > 0.400) {
        return HealthStatus::Warning("Sustained consonant-only noise take".to_string());
    }
    HealthStatus::Ok
}

fn parse_lab_file(path: &Path) -> Result<(Vec<String>, Vec<f64>), String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut phs = Vec::new();
    let mut bnds = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(t0) = parts[0].parse::<f64>() else { continue };
        let Ok(t1) = parts[1].parse::<f64>() else { continue };
        let scale = if t1 > 1000.0 { 1e-7 } else { 1.0 };
        if bnds.is_empty() {
            bnds.push(t0 * scale);
        }
        bnds.push(t1 * scale);
        phs.push(parts[2].to_string());
    }
    if phs.is_empty() || bnds.len() != phs.len() + 1 {
        return Err(format!("Empty or malformed .lab file: {}", path.display()));
    }
    Ok((phs, bnds))
}

pub fn load_project(dir: &Path) -> Result<VoiceProject, String> {
    if !dir.is_dir() {
        return Err(format!("Project folder not found: {}", dir.display()));
    }

    let mut name = dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "Silica_Voice".to_string());
    let mut language = "japanese".to_string();
    let mut phoneset = "romaji".to_string();
    let mut voiced_map = default_jp_voiced_map();

    // Check for Silica .sldb or SVDBCreator .s5db manifest (prefer .sldb if both exist)
    let mut s5db_path: Option<PathBuf> = None;
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("sldb") {
                s5db_path = Some(p);
                break;
            } else if ext.eq_ignore_ascii_case("s5db") && s5db_path.is_none() {
                s5db_path = Some(p);
            }
        }
    }

    let mut manifest_version: Option<String> = None;
    let mut manifest_vendor: Option<String> = None;
    let mut manifest_profile: Option<String> = None;
    let mut manifest_bg: Option<String> = None;
    let mut vocal_mode_groups: HashSet<String> = HashSet::new();
    let mut group_aliases: HashMap<String, String> = HashMap::new();
    let mut manifest_rules: Vec<SubstitutionRule> = Vec::new();
    if let Some(mp) = s5db_path {
        let raw = fs::read_to_string(&mp).map_err(|e| format!("Failed to read project manifest: {e}"))?;
        if let Ok(man) = serde_json::from_str::<S5dbManifest>(&raw) {
            name = man.name;
            language = man.language;
            phoneset = man.phoneset;
            if let Some(v) = man.version {
                if !v.trim().is_empty() {
                    manifest_version = Some(v);
                }
            }
            if let Some(v) = man.vendor {
                if !v.trim().is_empty() {
                    manifest_vendor = Some(v);
                }
            }
            if let Some(v) = man.profile_png {
                if !v.trim().is_empty() {
                    manifest_profile = Some(v);
                }
            }
            if let Some(v) = man.background_png {
                if !v.trim().is_empty() {
                    manifest_bg = Some(v);
                }
            }
            if let Some(pt) = man.phone_table {
                for pd in pt.phones {
                    voiced_map.insert(pd.name, pd.voiced);
                }
            }
            if !man.rules.is_empty() {
                manifest_rules = man.rules;
            }
            for sl in man.sub_libraries {
                let sname = sl.name.trim().to_string();
                if sname.is_empty() {
                    continue;
                }
                if sl.is_vocal_mode {
                    vocal_mode_groups.insert(sname.clone());
                }
                if let Some(al) = sl.alias {
                    let al_t = al.trim().to_string();
                    if !al_t.is_empty() {
                        group_aliases.insert(sname, al_t);
                    }
                }
            }
        }
    }

    let wav_root = if dir.join("wav").is_dir() {
        dir.join("wav")
    } else {
        dir.to_path_buf()
    };

    let mut samples_by_group: BTreeMap<String, Vec<AnnotatedSample>> = BTreeMap::new();
    let mut subdirs: Vec<PathBuf> = fs::read_dir(&wav_root)
        .map_err(|e| e.to_string())?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    let scan_dirs: Vec<(String, PathBuf)> = if subdirs.is_empty() {
        vec![("Main".to_string(), wav_root.clone())]
    } else {
        subdirs
            .into_iter()
            .map(|p| {
                let g = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "Main".to_string());
                (g, p)
            })
            .collect()
    };

    for (gname, gdir) in scan_dirs {
        let mut wavs: Vec<PathBuf> = fs::read_dir(&gdir)
            .map_err(|e| e.to_string())?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
            })
            .collect();
        wavs.sort();

        for wp in wavs {
            let jp = wp.with_extension("json");
            let lp = wp.with_extension("lab");
            let sample_id = wp
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "sample".to_string());
            let (ann_path, is_lab, phs, bnds, is_dirty) = if jp.is_file() {
                let raw = match fs::read_to_string(&jp) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                let Ok(sj) = serde_json::from_str::<SampleJson>(&raw) else { continue };
                (jp, false, sj.phonemes, sj.boundaries, false)
            } else if lp.is_file() {
                let Ok((phs, bnds)) = parse_lab_file(&lp) else { continue };
                (lp, true, phs, bnds, false)
            } else {
                // Unlabelled .wav folder support: auto-draft phonemes from filename + snap via Neural Boundary Refiner!
                let dur = wav_duration_sec(&wp);
                let d_phs = draft_phonemes_from_stem(&sample_id);
                let d_bnds = crate::boundary_refiner::refine_drafted_wav_boundaries(&wp, &d_phs, dur);
                (lp, true, d_phs, d_bnds, true)
            };
            let health = evaluate_sample_health(&phs, &bnds);
            samples_by_group.entry(gname.clone()).or_default().push(AnnotatedSample {
                sample_id,
                group: gname.clone(),
                wav_path: wp,
                ann_path,
                is_lab,
                phonemes: phs,
                boundaries: bnds,
                dirty: is_dirty,
                health,
            });
        }
    }

    let groups_order: Vec<String> = samples_by_group.keys().cloned().collect();
    if groups_order.is_empty() {
        return Err("No annotated .wav + .json/.lab samples found in folder.".to_string());
    }
    for g in &groups_order {
        if is_group_vocal_mode(g, &vocal_mode_groups) {
            vocal_mode_groups.insert(g.clone());
        }
    }

    Ok(VoiceProject {
        root_dir: dir.to_path_buf(),
        name,
        version: manifest_version.unwrap_or_else(|| "100".to_string()),
        vendor: manifest_vendor.unwrap_or_else(|| "Silica Creator".to_string()),
        profile_png: manifest_profile.unwrap_or_default(),
        background_png: manifest_bg.unwrap_or_default(),
        language,
        phoneset,
        voiced_map,
        groups_order,
        samples_by_group,
        vocal_mode_groups,
        group_aliases,
        rules: manifest_rules,
    })
}

pub fn save_sample_annotation(sample: &mut AnnotatedSample) -> Result<(), String> {
    if sample.is_lab {
        let mut lines = Vec::with_capacity(sample.phonemes.len());
        for (i, ph) in sample.phonemes.iter().enumerate() {
            let t0 = (sample.boundaries[i] * 1e7).round() as i64;
            let t1 = (sample.boundaries[i + 1] * 1e7).round() as i64;
            lines.push(format!("{t0} {t1} {ph}"));
        }
        fs::write(&sample.ann_path, lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    } else {
        let sj = SampleJson {
            filename: sample
                .wav_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default(),
            phonemes: sample.phonemes.clone(),
            boundaries: sample.boundaries.clone(),
        };
        let txt = serde_json::to_string_pretty(&sj).map_err(|e| e.to_string())?;
        fs::write(&sample.ann_path, txt).map_err(|e| e.to_string())?;
    }
    sample.dirty = false;
    sample.health = evaluate_sample_health(&sample.phonemes, &sample.boundaries);
    Ok(())
}

pub fn sanitize_project_for_build(project: &VoiceProject) -> (VoiceProject, SanitizeReport) {
    let is_jp = project.language == "japanese" && project.phoneset == "romaji";
    let valid_41: HashSet<&str> = jp_romaji_ude_41().into_iter().filter(|&p| p != "pau").collect();
    let mut rep = SanitizeReport::default();
    let mut new_map: BTreeMap<String, Vec<AnnotatedSample>> = BTreeMap::new();
    let mut new_order = Vec::new();

    for g in &project.groups_order {
        let Some(smps) = project.samples_by_group.get(g) else { continue };
        let mut kept = Vec::new();
        for smp in smps {
            let mut phs = smp.phonemes.clone();
            let mut bnds = smp.boundaries.clone();
            if bnds.len() != phs.len() + 1 || phs.is_empty() {
                continue;
            }
            // Universal silence/breath canonicalization across all languages
            for ph in &mut phs {
                let mapped_univ = match ph.as_str() {
                    "pau" | "sp" | "SP" | "R" | "-" | "Sil" => Some("sil"),
                    "AP" | "br1" | "br2" | "br3" | "br4" | "br5" => Some("br"),
                    _ => None,
                };
                if let Some(m) = mapped_univ {
                    *ph = m.to_string();
                    rep.phones_canonicalized += 1;
                } else if ph.starts_with("br") && ph.len() > 2 && ph[2..].chars().all(|c| c.is_ascii_digit()) {
                    *ph = "br".to_string();
                    rep.phones_canonicalized += 1;
                }
            }
            if is_jp {
                let mut oov = false;
                for ph in &mut phs {
                    let mapped = match ph.as_str() {
                        "fy" => Some("f"),
                        "vy" => Some("v"),
                        "dz" => Some("z"),
                        "dj" | "zy" => Some("j"),
                        "sy" => Some("sh"),
                        "cy" => Some("ch"),
                        "tu" => Some("ts"),
                        _ => None,
                    };
                    if let Some(m) = mapped {
                        *ph = m.to_string();
                        rep.phones_canonicalized += 1;
                    } else if ph != "br" && !valid_41.contains(ph.as_str()) {
                        oov = true;
                        break;
                    }
                }
                if oov {
                    rep.skipped_oov += 1;
                    continue;
                }
                for i in 0..phs.len() {
                    if project.language.eq_ignore_ascii_case("japanese") && phs[i] == "n" {
                        let nxt = phs.get(i + 1).map(|s| s.as_str()).unwrap_or("sil");
                        let dt = bnds.get(i + 1).copied().unwrap_or(0.0) - bnds.get(i).copied().unwrap_or(0.0);
                        if !is_pure_vowel(nxt) && dt >= 0.090 {
                            phs[i] = "N".to_string();
                            rep.typos_fixed += 1;
                        }
                    }
                }
            }
            // Merge adjacent sil across all languages
            let mut m_phs = vec![phs[0].clone()];
            let mut m_bnds = vec![bnds[0]];
            for i in 1..phs.len() {
                if phs[i] == "sil" && m_phs.last().map(|s| s.as_str()) == Some("sil") {
                    continue;
                }
                m_phs.push(phs[i].clone());
                m_bnds.push(bnds[i]);
            }
            if let Some(&last_b) = bnds.last() {
                m_bnds.push(last_b);
            }
            phs = m_phs;
            bnds = m_bnds;

            let ns_idx: Vec<usize> = phs.iter().enumerate().filter(|(_, p)| p.as_str() != "sil").map(|(i, _)| i).collect();
            if ns_idx.is_empty() {
                continue;
            }
            if is_jp {
                let ns_durs: Vec<f64> = ns_idx.iter().map(|&i| bnds[i + 1] - bnds[i]).collect();
                let cons_durs: Vec<f64> = ns_idx
                    .iter()
                    .filter(|&&i| !is_vowel(&phs[i]))
                    .map(|&i| bnds[i + 1] - bnds[i])
                    .collect();
                if ns_durs.len() >= 4 {
                    let mn = ns_durs.iter().cloned().fold(f64::INFINITY, f64::min);
                    let mx = ns_durs.iter().cloned().fold(0.0_f64, f64::max);
                    let mc = cons_durs.iter().cloned().fold(0.0_f64, f64::max);
                    if (mx - mn) < 0.005 && mc > 0.220 {
                        rep.skipped_unaligned += 1;
                        continue;
                    }
                }
                let has_v = ns_idx.iter().any(|&i| is_vowel(&phs[i]));
                let bad_c = ns_idx.iter().any(|&i| {
                    if is_vowel(&phs[i]) || matches!(phs[i].as_str(), "br" | "cl") {
                        return false;
                    }
                    let dt = bnds[i + 1] - bnds[i];
                    let nxt = phs.get(i + 1).map(|s| s.as_str()).unwrap_or("sil");
                    (is_pure_vowel(nxt) && dt > 0.300) || (!has_v && dt > 0.400)
                });
                if bad_c {
                    rep.skipped_bad_cons += 1;
                    continue;
                }
            }
            let mut s2 = smp.clone();
            s2.phonemes = phs;
            s2.boundaries = bnds;
            s2.health = HealthStatus::Ok;
            kept.push(s2);
        }
        if !kept.is_empty() {
            new_order.push(g.clone());
            new_map.insert(g.clone(), kept);
        }
    }

    let mut out = project.clone();
    out.groups_order = new_order;
    out.samples_by_group = new_map;
    (out, rep)
}


pub fn create_new_project(dir: &Path, name: &str, language_label: &str) -> Result<VoiceProject, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Failed to create project folder: {e}"))?;
    let low_l = language_label.to_lowercase();
    let (language, phoneset) = if low_l.contains("english") {
        ("english".to_string(), "arpabet".to_string())
    } else if low_l.contains("mandarin") {
        ("mandarin".to_string(), "xsampa".to_string())
    } else if low_l.contains("cantonese") {
        ("cantonese".to_string(), "xsampa".to_string())
    } else if low_l.contains("spanish") {
        ("spanish".to_string(), "xsampa".to_string())
    } else if low_l.contains("korean") {
        ("korean".to_string(), "xsampa".to_string())
    } else if low_l.contains("french") {
        ("french".to_string(), "xsampa".to_string())
    } else if low_l.contains("german") {
        ("german".to_string(), "xsampa".to_string())
    } else if low_l.contains("portuguese") {
        ("portuguese".to_string(), "xsampa".to_string())
    } else {
        ("japanese".to_string(), "romaji".to_string())
    };
    let default_group = "C4".to_string();
    std::fs::create_dir_all(dir.join(&default_group))
        .map_err(|e| format!("Failed to create default pitch group folder: {e}"))?;

    let _ = fs::create_dir_all(dir.join("wav").join(&default_group));
    let safe_stem: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let trimmed_stem = safe_stem.trim_matches('_');
    let sldb_name = if trimmed_stem.is_empty() {
        "project.sldb".to_string()
    } else if is_windows_reserved_name(trimmed_stem) {
        format!("_{trimmed_stem}.sldb")
    } else {
        format!("{trimmed_stem}.sldb")
    };
    let meta = serde_json::json!({
        "format": "silica-sldb-v1",
        "name": name,
        "version": "100",
        "vendor": "Silica Creator",
        "language": language,
        "phoneset": phoneset,
        "profile_png": "",
        "background_png": "",
        "sub_libraries": [
            {
                "name": default_group,
                "pitch": default_group,
                "is_default": true,
                "is_vocal_mode": false
            }
        ]
    });
    std::fs::write(
        dir.join(&sldb_name),
        serde_json::to_string_pretty(&meta).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write {sldb_name}: {e}"))?;

    let mut samples_by_group = BTreeMap::new();
    samples_by_group.insert(default_group.clone(), Vec::new());

    Ok(VoiceProject {
        root_dir: dir.to_path_buf(),
        name: name.to_string(),
        version: "100".to_string(),
        vendor: "Silica Creator".to_string(),
        profile_png: String::new(),
        background_png: String::new(),
        language,
        phoneset,
        voiced_map: default_jp_voiced_map(),
        groups_order: vec![default_group],
        samples_by_group,
        vocal_mode_groups: HashSet::new(),
        group_aliases: HashMap::new(),
        rules: Vec::new(),
    })
}

fn is_windows_reserved_name(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or(name);
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    )
}

pub fn validate_group_dirname(name: &str) -> Result<String, String> {
    let t = name.trim();
    if t.is_empty() || t == "." || t == ".." || t.contains("..") {
        return Err(format!("Invalid group name '{name}'."));
    }
    if t.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')) {
        return Err(format!("Group name '{name}' contains disallowed path characters."));
    }
    if t.ends_with('.') || is_windows_reserved_name(t) {
        return Err(format!("Group name '{name}' is reserved or invalid on Windows."));
    }
    Ok(t.to_string())
}

pub fn save_project_manifest(project: &VoiceProject) -> Result<(), String> {
    let mut target: Option<PathBuf> = None;
    if let Ok(entries) = fs::read_dir(&project.root_dir) {
        for e in entries.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext.eq_ignore_ascii_case("sldb") {
                target = Some(p);
                break;
            } else if ext.eq_ignore_ascii_case("s5db") && target.is_none() {
                target = Some(p);
            }
        }
    }
    let out_path = target.unwrap_or_else(|| {
        let safe = project
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect::<String>();
        let trimmed = safe.trim_matches('_');
        let stem = if trimmed.is_empty() {
            "SilicaVoice".to_string()
        } else if is_windows_reserved_name(trimmed) {
            format!("_{trimmed}")
        } else {
            trimmed.to_string()
        };
        project.root_dir.join(format!("{stem}.sldb"))
    });

    let base_groups: Vec<&String> = project
        .groups_order
        .iter()
        .filter(|g| !project.vocal_mode_groups.contains(*g))
        .collect();
    let default_name = base_groups
        .get(base_groups.len() / 2)
        .copied()
        .or_else(|| project.groups_order.first())
        .cloned()
        .unwrap_or_default();

    let sub_libs: Vec<serde_json::Value> = project
        .groups_order
        .iter()
        .map(|g| {
            serde_json::json!({
                "name": g,
                "pitch": g,
                "is_default": (g == &default_name),
                "is_vocal_mode": project.vocal_mode_groups.contains(g),
                "alias": project.group_aliases.get(g).cloned().unwrap_or_default(),
            })
        })
        .collect();

    let phones_json: Vec<serde_json::Value> = project
        .voiced_map
        .iter()
        .map(|(k, &v)| {
            let cat = if matches!(k.as_str(), "sil" | "pau" | "sp" | "cl" | "br") {
                "silence"
            } else if matches!(k.as_str(), "a" | "e" | "i" | "o" | "u" | "N") {
                "vowel"
            } else {
                "consonant"
            };
            serde_json::json!({"name": k, "category": cat, "voiced": v})
        })
        .collect();

    let meta = serde_json::json!({
        "format": "silica-sldb-v1",
        "name": project.name,
        "version": project.version,
        "vendor": project.vendor,
        "language": project.language,
        "phoneset": project.phoneset,
        "profile_png": project.profile_png,
        "background_png": project.background_png,
        "phone_table": {
            "language": project.language,
            "phoneset": project.phoneset,
            "phones": phones_json,
        },
        "sub_libraries": sub_libs,
        "rules": project.rules,
    });
    fs::write(&out_path, serde_json::to_string_pretty(&meta).unwrap_or_default())
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))
}

pub fn rename_project_group(
    project: &mut VoiceProject,
    old_name: &str,
    new_name: &str,
) -> Result<(), String> {
    let old_t = validate_group_dirname(old_name)?;
    let new_t = validate_group_dirname(new_name)?;
    if old_t == new_t {
        return Ok(());
    }
    let old_t = old_t.as_str();
    let new_t = new_t.as_str();
    if project.groups_order.iter().any(|g| g == new_t) {
        return Err(format!("Group '{new_t}' already exists."));
    }
    let wav_root = if project.root_dir.join("wav").is_dir() {
        project.root_dir.join("wav")
    } else {
        project.root_dir.clone()
    };
    let old_dir = wav_root.join(old_t);
    let new_dir = wav_root.join(new_t);
    if old_dir.is_dir() {
        fs::rename(&old_dir, &new_dir)
            .map_err(|e| format!("Failed to rename folder '{}' -> '{}': {e}", old_t, new_t))?;
    }
    for g in &mut project.groups_order {
        if g == old_t {
            *g = new_t.to_string();
        }
    }
    if let Some(mut smps) = project.samples_by_group.remove(old_t) {
        for s in &mut smps {
            s.group = new_t.to_string();
            if let Some(fnm) = s.wav_path.file_name() {
                s.wav_path = new_dir.join(fnm);
            }
            if let Some(fnm) = s.ann_path.file_name() {
                s.ann_path = new_dir.join(fnm);
            }
        }
        project.samples_by_group.insert(new_t.to_string(), smps);
    }
    if project.vocal_mode_groups.remove(old_t) {
        project.vocal_mode_groups.insert(new_t.to_string());
    }
    if let Some(al) = project.group_aliases.remove(old_t) {
        project.group_aliases.insert(new_t.to_string(), al);
    }
    save_project_manifest(project)
}

pub fn draft_phonemes_from_stem(stem: &str) -> Vec<String> {
    // Strip trailing _0 / _12 take index
    let clean = stem.rsplit_once('_').and_then(|(head, tail)| {
        if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
            Some(head)
        } else {
            None
        }
    }).unwrap_or(stem);

    let raw_tokens: Vec<&str> = clean
        .split(|c: char| c == '-' || c == '_' || c == ' ')
        .filter(|s| !s.is_empty())
        .collect();

    let mut phones: Vec<String> = Vec::new();
    let cv_prefixes = ["ky", "gy", "sh", "ch", "ts", "ty", "dy", "ny", "hy", "by", "py", "my", "ry", "kw", "gw"];
    for tok in raw_tokens {
        let low = tok.to_lowercase();
        if matches!(low.as_str(), "sil" | "pau" | "cl" | "br" | "a" | "i" | "u" | "e" | "o") {
            phones.push(low);
            continue;
        }
        if tok == "N" || low == "nn" {
            phones.push("N".to_string());
            continue;
        }
        // Try splitting Japanese CV syllable like "bi" -> ["b", "i"], "shi" -> ["sh", "i"]
        let mut matched = false;
        for pre in cv_prefixes {
            if let Some(rest) = low.strip_prefix(pre) {
                if matches!(rest, "a" | "i" | "u" | "e" | "o") {
                    phones.push(pre.to_string());
                    phones.push(rest.to_string());
                    matched = true;
                    break;
                }
            }
        }
        if !matched && low.is_ascii() && low.len() == 2 {
            let mut chars = low.chars();
            if let (Some(c0), Some(c1)) = (chars.next(), chars.next()) {
                if "kstnhmyrwgzdbpfjv".contains(c0) && "aiueo".contains(c1) {
                    phones.push(c0.to_string());
                    phones.push(c1.to_string());
                    matched = true;
                }
            }
        }
        if !matched {
            phones.push(low);
        }
    }

    if phones.is_empty() {
        return vec!["sil".into(), "a".into(), "sil".into()];
    }
    if phones.first().map(|s| s.as_str()) != Some("sil") {
        phones.insert(0, "sil".into());
    }
    if phones.last().map(|s| s.as_str()) != Some("sil") {
        phones.push("sil".into());
    }
    phones
}

pub fn draft_sample_from_filename(sample: &mut AnnotatedSample, duration_sec: f64) {
    let dur = duration_sec.max(0.20);
    let phones = draft_phonemes_from_stem(&sample.sample_id);
    let bounds = crate::boundary_refiner::refine_drafted_wav_boundaries(&sample.wav_path, &phones, dur);
    sample.phonemes = phones;
    sample.boundaries = bounds;
    sample.dirty = true;
    sample.health = evaluate_sample_health(&sample.phonemes, &sample.boundaries);
}

pub fn wav_duration_sec(path: &Path) -> f64 {
    if let Ok(reader) = hound::WavReader::open(path) {
        let spec = reader.spec();
        let ch = spec.channels.max(1) as f64;
        let sr = spec.sample_rate.max(1) as f64;
        (reader.len() as f64 / ch) / sr
    } else {
        1.5
    }
}

pub fn import_wavs_into_group(
    proj: &mut VoiceProject,
    group: &str,
    wavs: &[PathBuf],
) -> Result<usize, String> {
    let safe_group = validate_group_dirname(group)?;
    let wav_root = if proj.root_dir.join("wav").is_dir() {
        proj.root_dir.join("wav")
    } else {
        proj.root_dir.clone()
    };
    let g_dir = wav_root.join(&safe_group);
    std::fs::create_dir_all(&g_dir).map_err(|e| format!("Failed to create group folder: {e}"))?;
    let list = proj.samples_by_group.entry(group.to_string()).or_default();
    let mut added = 0usize;
    for src in wavs {
        let Some(fname) = src.file_name() else { continue };
        let dst = g_dir.join(fname);
        if src != &dst {
            std::fs::copy(src, &dst).map_err(|e| format!("Failed to copy {}: {e}", src.display()))?;
        }
        let stem = dst
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "take".into());
        if list.iter().any(|s| s.sample_id == stem) {
            continue;
        }
        let ann_path = dst.with_extension("lab");
        let dur = wav_duration_sec(&dst);
        let mut smp = AnnotatedSample {
            sample_id: stem,
            group: group.to_string(),
            wav_path: dst,
            ann_path,
            is_lab: true,
            phonemes: Vec::new(),
            boundaries: Vec::new(),
            dirty: true,
            health: HealthStatus::Ok,
        };
        draft_sample_from_filename(&mut smp, dur);
        let _ = save_sample_annotation(&mut smp);
        list.push(smp);
        added += 1;
    }
    list.sort_by(|a, b| a.sample_id.cmp(&b.sample_id));
    Ok(added)
}

#[derive(Debug, Clone)]
pub struct CoverageReport {
    pub covered: usize,
    pub total: usize,
    pub missing: Vec<String>,
}

pub fn compute_coverage(proj: &VoiceProject, group: &str) -> CoverageReport {
    let inv = ude_phones_for_language(&proj.language);
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(smps) = proj.samples_by_group.get(group) {
        for s in smps {
            for p in &s.phonemes {
                seen.insert(p.clone());
            }
        }
    }
    let mut missing = Vec::new();
    let mut covered = 0usize;
    let mut total = 0usize;
    for p in inv {
        if matches!(p, "sil" | "pau" | "cl" | "br") {
            continue;
        }
        total += 1;
        if seen.contains(p) {
            covered += 1;
        } else {
            missing.push(p.to_string());
        }
    }
    CoverageReport { covered, total, missing }
}

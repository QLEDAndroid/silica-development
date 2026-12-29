fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/silica_llsm.c");

    let mut build = cc::Build::new();
    build
        .warnings(false)
        .define("FP_TYPE", "float")
        .include("native/vendor")
        .include("native/vendor/libllsm2")
        .include("native/vendor/ciglet")
        .include("native/vendor/libpyin")
        .include("native/vendor/libgvps")
        .file("native/silica_llsm.c")
        // libllsm2 (omit llsmrt.c and omit -DUSE_PTHREAD so Windows MSVC compiles cleanly)
        .file("native/vendor/libllsm2/container.c")
        .file("native/vendor/libllsm2/frame.c")
        .file("native/vendor/libllsm2/dsputils.c")
        .file("native/vendor/libllsm2/llsmutils.c")
        .file("native/vendor/libllsm2/layer0.c")
        .file("native/vendor/libllsm2/layer1.c")
        .file("native/vendor/libllsm2/coder.c")
        // ciglet
        .file("native/vendor/ciglet/ciglet.c")
        .file("native/vendor/ciglet/external/fftsg_h.c")
        .file("native/vendor/ciglet/external/fast_median.c")
        .file("native/vendor/ciglet/external/wavfile.c")
        // libpyin
        .file("native/vendor/libpyin/math-funcs.c")
        .file("native/vendor/libpyin/yin.c")
        .file("native/vendor/libpyin/pyin.c")
        // libgvps
        .file("native/vendor/libgvps/gvps_sampled.c")
        .file("native/vendor/libgvps/gvps_obsrv.c")
        .file("native/vendor/libgvps/gvps_full.c")
        .file("native/vendor/libgvps/gvps_variable.c");

    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        build.define("_USE_MATH_DEFINES", None);
        build.include("native/msvc_compat");
    } else {
        println!("cargo:rustc-link-lib=m");
    }

    build.compile("silica_llsm");
    println!("cargo:rustc-link-lib=static=silica_llsm");
}

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=img/decode.c");
    println!("cargo:rerun-if-changed=img/vendor/stb_image.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("ds41_img_decode.o");
    let lib_path = out_dir.join("libds41_img.a");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .args(["-O2", "-std=c11", "-fPIC", "-w", "-c", "img/decode.c", "-o"])
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to run C compiler '{cc}': {e}"));
    assert!(status.success(), "C compiler failed building img/decode.c");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to run archiver '{ar}': {e}"));
    assert!(ar_status.success(), "ar failed building libds41_img.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ds41_img");
}

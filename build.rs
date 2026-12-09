use std::{env, error::Error, path::PathBuf, process::Command};
    
fn main() -> Result<(), Box<dyn Error>>{
    println!("cargo:rerun-if-changed=shaders/");

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR not set")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR not set")?);
    let source = manifest_dir.join("shaders").join("shader.slang");
    let output = out_dir.join("shader.spv");

    let output = Command::new("slangc")
        .arg(&source)
        .args(["-O3", "-target", "spirv", "-profile", "spirv_1_6", "-fvk-use-entrypoint-name"])
        .arg("-o")
        .arg(&output)
        .output()
        ?;

     if !output.status.success() {                   // spv编译失败在这里返回
        return Err(format!(
            "slangc failed with {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        )
        .into());
    }
    Ok(())
}

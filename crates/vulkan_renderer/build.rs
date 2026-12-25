mod reflection;
use std::{env, error::Error, path::PathBuf, process::Command};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=shaders/");

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is not set")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is not set")?);
    let shader_source = manifest_dir.join("shaders").join("shader.slang");
    let spirv_path = out_dir.join("shader.spv");
    let reflection_path = out_dir.join("reflection.json");

    let compiler_output = Command::new("slangc")
        .arg(&shader_source)
        .arg("-reflection-json")
        .arg(&reflection_path)
        .args(["-O3", "-target", "spirv", "-profile", "spirv_1_6", "-fvk-use-entrypoint-name"])
        .arg("-o")
        .arg(&spirv_path)
        .output()?;

    if !compiler_output.status.success() {
        // spv编译失败在这里返回
        return Err(format!(
            "slangc failed with {}\nstdout:\n{}\nstderr:\n{}",
            compiler_output.status,
            String::from_utf8_lossy(&compiler_output.stdout),
            String::from_utf8_lossy(&compiler_output.stderr),
        )
        .into());
    }
    reflection::generate(&reflection_path, &out_dir.join("shader_layout.rs"))?;
    Ok(())
}

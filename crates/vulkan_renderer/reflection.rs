//! 构建脚本只生成断言，布局由目标平台的 rustc 校验。
use serde_json::Value;
use std::{collections::BTreeSet, error::Error, fmt::Write, fs, path::Path};

fn ident(value: &Value) -> &str {
    let name = value.as_str().expect("Missing Slang identifier");
    assert!(
        name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'),
        "Invalid Slang identifier: {name}"
    );
    name
}

pub fn generate(input: &Path, output: &Path) -> Result<(), Box<dyn Error>> {
    let reflection: Value = serde_json::from_slice(&fs::read(input)?)?;
    let mut bindings = BTreeSet::new();
    let mut code = String::from("const _: () = {\nuse communication::object::*;\n");
    for param in reflection["parameters"].as_array().ok_or("Missing Slang parameters")? {
        let slot = &param["binding"];
        if slot["space"] != 1 {
            continue;
        }
        let binding = slot["index"].as_u64().ok_or("Missing Set 1 binding")?;
        assert!(bindings.insert(binding), "Duplicate Set 1 binding {binding}");
        let resource = &param["type"];
        let object = &resource["resultType"];
        assert!(
            resource["baseShape"] == "structuredBuffer" && object["kind"] == "struct",
            "Expected StructuredBuffer of objects at Set 1 binding {binding}"
        );
        let name = ident(&object["name"]);
        // 结构体总大小包含尾部填充，不能用最后一个字段的末尾代替。
        let stride = object["sizes"]
            .as_array()
            .and_then(|sizes| sizes.iter().find(|size| size["kind"] == "uniform"))
            .and_then(|size| size["value"].as_u64())
            .ok_or_else(|| format!("Missing Slang stride for {name}"))?;
        writeln!(
            code,
            "assert!(ObjectType::{name}.binding() == {binding}, \"{name}: expected binding {binding}\");"
        )?;
        writeln!(
            code,
            "assert!(ObjectType::{name}.stride() == {stride}, \"{name}: expected stride {stride}\");"
        )?;
        for field in object["fields"].as_array().ok_or("Missing Slang fields")? {
            let member = ident(&field["name"]);
            let offset = field["binding"]["offset"]
                .as_u64()
                .ok_or_else(|| format!("Missing offset for {name}.{member}"))?;
            writeln!(
                code,
                "assert!(std::mem::offset_of!({name}, {member}) == {offset}, \"{name}.{member}: expected offset {offset}\");"
            )?;
        }
    }
    writeln!(
        code,
        "assert!(<ObjectType as strum::EnumCount>::COUNT == {}, \"Set 1 object count mismatch\");\n}};",
        bindings.len()
    )?;
    fs::write(output, code)?;
    Ok(())
}

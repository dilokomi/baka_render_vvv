// Pipeline 需要 u32 切片，Shader Object 直接使用同一块内存的字节视图。
#[repr(C, align(4))]
struct Aligned<const N: usize>([u8; N]);

const SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.spv"));

static CODE: Aligned<{ SOURCE.len() }> = {
    let mut bytes = [0; SOURCE.len()];
    bytes.copy_from_slice(SOURCE);
    // slangc 输出小端字节序，Vulkan 使用目标平台的原生字序。
    if cfg!(target_endian = "big") {
        let mut i = 0;
        while i < bytes.len() {
            bytes.swap(i, i + 3);
            bytes.swap(i + 1, i + 2);
            i += 4;
        }
    }
    Aligned(bytes)
};

pub(super) fn bytes() -> &'static [u8] {
    &CODE.0
}

pub(super) fn words() -> &'static [u32] {
    bytemuck::cast_slice(bytes())
}

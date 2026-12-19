use ash::vk;
use bytemuck::{Pod, Zeroable};

/// 用于存储着色器对象二进制数据的 16 字节对齐块.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Aligned16([u8; 16]);

pub(super) struct ShaderBinary {
    data: Vec<Aligned16>,
    size: usize,
}

impl ShaderBinary {
    // redb 返回的切片地址不保证对齐,只有未对齐时才需要副本.
    pub(super) fn copy_if_unaligned(bytes: &[u8]) -> Option<Self> {
        (!bytes.as_ptr().cast::<Aligned16>().is_aligned()).then(|| Self {
            data: bytemuck::pod_collect_to_vec(bytes),
            size: bytes.len(),
        })
    }

    /// 返回有效字节,不包含最后一个对齐块末尾的填充.
    pub(super) fn as_slice(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.data)[..self.size]
    }

    /// 导出着色器对象的二进制数据.
    ///
    /// # Safety
    ///
    /// `shader` 必须属于 `loader` 对应的设备,并在导出期间保持有效.
    pub(super) unsafe fn export(loader: &ash::ext::shader_object::Device, shader: vk::ShaderEXT) -> Result<Self, vk::Result> {
        let get_binary = loader.fp().get_shader_binary_data_ext;
        let device = loader.device();
        let mut size = 0;
        unsafe {
            get_binary(device, shader, &mut size, std::ptr::null_mut()).result()?;
        }
        let mut data = vec![Aligned16::zeroed(); size.div_ceil(size_of::<Aligned16>())];
        unsafe {
            get_binary(device, shader, &mut size, data.as_mut_ptr().cast()).result()?;
        }
        Ok(Self { data, size })
    }
}

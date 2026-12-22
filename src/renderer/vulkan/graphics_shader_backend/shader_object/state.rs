use super::super::{ColorFormatsId, VertexInputId};
use super::ShaderStore;
use crate::renderer::vulkan::Vertex;
use ash::vk;

impl ShaderStore {
    /// 设置着色器对象专用的动态状态.viewport,scissor,拓扑,剔除和正面方向由渲染器统一设置.
    pub(super) fn set_dynamic_state(&self, cmd: vk::CommandBuffer, input: VertexInputId, formats: ColorFormatsId) {
        let loader = &self.loader;
        unsafe {
            match input {
                VertexInputId::Mesh => {
                    let bindings = Vertex::BINDINGS.map(|b| {
                        vk::VertexInputBindingDescription2EXT::default()
                            .binding(b.binding)
                            .stride(b.stride)
                            .input_rate(b.input_rate)
                            .divisor(1)
                    });
                    let attributes = Vertex::ATTRIBUTES.map(|a| {
                        vk::VertexInputAttributeDescription2EXT::default()
                            .location(a.location)
                            .binding(a.binding)
                            .format(a.format)
                            .offset(a.offset)
                    });
                    loader.cmd_set_vertex_input(cmd, &bindings, &attributes);
                }
            }
            loader.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
            loader.cmd_set_rasterization_samples(cmd, vk::SampleCountFlags::TYPE_1);
            loader.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
            loader.cmd_set_alpha_to_coverage_enable(cmd, false);
            self.device.cmd_set_depth_test_enable(cmd, false);
            self.device.cmd_set_depth_bias_enable(cmd, false);
            self.device.cmd_set_stencil_test_enable(cmd, false);

            // 格式由动态渲染的 ImageView 确定,混合和写入掩码按附件设置.
            for i in 0..formats.formats().len() as u32 {
                loader.cmd_set_color_blend_enable(cmd, i, &[vk::FALSE]);
                loader.cmd_set_color_write_mask(cmd, i, &[vk::ColorComponentFlags::RGBA]);
            }
        }
    }
}

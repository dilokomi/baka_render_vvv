use super::super::{FragmentOutputId, VertexInputId};
use super::ShaderStore;

use ash::vk;

impl ShaderStore {
    /// 设置着色器对象专用的动态状态.viewport,scissor,拓扑,剔除和正面方向由渲染器统一设置.
    pub(super) fn set_dynamic_state(&self, cmd: vk::CommandBuffer, input: VertexInputId, fragment_output_id: FragmentOutputId) {
        let loader = &self.loader;
        unsafe {
            let input = input.input();
            loader.cmd_set_vertex_input(cmd, &input.dynamic_bindings, &input.dynamic_attributes);
            loader.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
            loader.cmd_set_rasterization_samples(cmd, vk::SampleCountFlags::TYPE_1);
            loader.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
            loader.cmd_set_alpha_to_coverage_enable(cmd, false);
            self.device.cmd_set_depth_test_enable(cmd, false);
            self.device.cmd_set_depth_bias_enable(cmd, false);
            self.device.cmd_set_stencil_test_enable(cmd, false);

            let count = fragment_output_id.count();
            loader.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE; 2][..count]);
            loader.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::RGBA; 2][..count]);
        }
    }
}

use ash::vk;
use std::ffi::CStr;

use super::FragmentOutputId;

const VERTEX_INPUT_STATES: [vk::DynamicState; 2] = [
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
];

const PRE_RASTERIZATION_STATES: [vk::DynamicState; 5] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
];

pub(super) fn dynamic_states() -> vk::PipelineDynamicStateCreateInfo<'static> {
    const COUNT: usize = VERTEX_INPUT_STATES.len() + PRE_RASTERIZATION_STATES.len();
    // 在编译期合并两个数组
    const STATES: [vk::DynamicState; COUNT] = {
        let mut states = [vk::DynamicState::from_raw(0); COUNT];
        let (input, rasterization) = states.split_at_mut(VERTEX_INPUT_STATES.len());
        input.copy_from_slice(&VERTEX_INPUT_STATES);
        rasterization.copy_from_slice(&PRE_RASTERIZATION_STATES);
        states
    };
    vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&STATES)
}

pub(super) fn vertex_input_dynamic_states() -> vk::PipelineDynamicStateCreateInfo<'static> {
    vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&VERTEX_INPUT_STATES)
}

pub(super) fn pre_rasterization_dynamic_states() -> vk::PipelineDynamicStateCreateInfo<'static> {
    vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&PRE_RASTERIZATION_STATES)
}

pub(super) fn shader_stage(
    module: vk::ShaderModule,
    stage: vk::ShaderStageFlags,
    name: &CStr,
) -> vk::PipelineShaderStageCreateInfo<'_> {
    vk::PipelineShaderStageCreateInfo::default()
        .stage(stage)
        .module(module)
        .name(name)
}

pub(super) fn input_assembly() -> vk::PipelineInputAssemblyStateCreateInfo<'static> {
    // 动态拓扑仍需指定初始拓扑类别.
    vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST)
}

pub(super) fn rasterization() -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
}

pub(super) fn multisample() -> vk::PipelineMultisampleStateCreateInfo<'static> {
    //TODO 多重采样
    vk::PipelineMultisampleStateCreateInfo::default()
        .sample_shading_enable(false)
        .rasterization_samples(vk::SampleCountFlags::TYPE_1)
}

pub(super) fn color_blend(fragment_output_id: FragmentOutputId) -> vk::PipelineColorBlendStateCreateInfo<'static> {
    const STATES: [vk::PipelineColorBlendAttachmentState; 2] = [vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::FALSE,
        src_color_blend_factor: vk::BlendFactor::ONE,
        dst_color_blend_factor: vk::BlendFactor::ZERO,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ZERO,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    }; 2];
    vk::PipelineColorBlendStateCreateInfo::default().attachments(&STATES[..fragment_output_id.count()])
}

use ash::vk;
use communication::mesh::{VertexFlags, VertexLayout};
use std::sync::OnceLock;
use strum::EnumCount;

#[derive(Default)]
pub(super) struct VertexInput {
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub dynamic_bindings: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
    pub dynamic_attributes: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
}

impl VertexInput {
    // Position 固定占一个绑定，每个可选属性再占一个。
    pub(super) const MAX_BINDINGS: usize = 1 + VertexFlags::all().bits().count_ones() as usize;

    // 两种后端和 MeshPool 共用同一份紧密排列的 binding。
    pub(super) fn for_layout(layout: VertexLayout) -> &'static VertexInput {
        static INPUTS: [OnceLock<VertexInput>; VertexLayout::COUNT] = [const { OnceLock::new() }; VertexLayout::COUNT];
        INPUTS[layout as usize].get_or_init(|| {
            let mut bindings = Vec::new();
            let mut attributes = Vec::new();
            let mut add = |location, format, stride| {
                let binding = bindings.len() as u32;
                bindings.push(vk::VertexInputBindingDescription {
                    binding,
                    stride,
                    input_rate: vk::VertexInputRate::VERTEX,
                });
                attributes.push(vk::VertexInputAttributeDescription {
                    binding,
                    location,
                    format,
                    offset: 0,
                });
            };
            add(0, vk::Format::R32G32_SFLOAT, size_of::<glam::Vec2>() as u32);
            for flag in layout.flags().iter() {
                let location = flag.bits().trailing_zeros() + 1;
                match flag {
                    VertexFlags::Color => add(location, vk::Format::R32G32B32A32_SFLOAT, size_of::<glam::Vec4>() as u32),
                    VertexFlags::Uv => add(location, vk::Format::R32G32_SFLOAT, size_of::<glam::Vec2>() as u32),
                    _ => unreachable!(),
                }
            }
            let dynamic_bindings = bindings
                .iter()
                .map(|b| {
                    vk::VertexInputBindingDescription2EXT::default()
                        .binding(b.binding)
                        .stride(b.stride)
                        .input_rate(b.input_rate)
                        .divisor(1)
                })
                .collect();
            let dynamic_attributes = attributes
                .iter()
                .map(|a| {
                    vk::VertexInputAttributeDescription2EXT::default()
                        .location(a.location)
                        .binding(a.binding)
                        .format(a.format)
                        .offset(0)
                })
                .collect();
            VertexInput {
                bindings,
                attributes,
                dynamic_bindings,
                dynamic_attributes,
            }
        })
    }
}

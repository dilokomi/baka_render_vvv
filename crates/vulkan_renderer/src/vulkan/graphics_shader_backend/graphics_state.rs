use crate::vulkan::vertex_input::VertexInput;
use ash::vk;
use communication::{
    graphics::{FragmentShader, PostProcessStateId, SceneStateId, VertexShader},
    mesh::VertexLayout,
};
use std::sync::LazyLock;
use strum::{EnumCount, IntoEnumIterator, VariantArray};
use strum_macros::{EnumCount, EnumIter, VariantArray};

#[derive(Clone, Copy)]
pub(super) struct VertexInputId(Option<VertexLayout>);

impl VertexInputId {
    pub(super) const COUNT: usize = VertexLayout::COUNT + 1;

    pub(super) fn iter() -> impl Iterator<Item = Self> {
        VertexLayout::iter().map(Some).chain(std::iter::once(None)).map(Self)
    }

    pub(super) fn index(self) -> usize {
        self.0.map_or(Self::COUNT - 1, |layout| layout as usize)
    }

    pub(super) fn input(self) -> &'static VertexInput {
        static EMPTY: LazyLock<VertexInput> = LazyLock::new(Default::default);
        match self.0 {
            Some(layout) => VertexInput::for_layout(layout),
            None => &EMPTY,
        }
    }

    pub(super) fn state(self) -> vk::PipelineVertexInputStateCreateInfo<'static> {
        let input = self.input();
        vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&input.bindings)
            .vertex_attribute_descriptions(&input.attributes)
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter, VariantArray)]
pub(in crate::vulkan) enum ColorFormatsId {
    Rgba16Float,
    Bgra8Srgb,
    Rgba8Srgb,
    Bgra8Unorm,
    Rgba8Unorm,
}

impl ColorFormatsId {
    pub(in crate::vulkan) fn from_swapchain_format(format: vk::Format) -> Self {
        match format {
            vk::Format::R16G16B16A16_SFLOAT => Self::Rgba16Float,
            vk::Format::B8G8R8A8_SRGB => Self::Bgra8Srgb,
            vk::Format::R8G8B8A8_SRGB => Self::Rgba8Srgb,
            vk::Format::B8G8R8A8_UNORM => Self::Bgra8Unorm,
            vk::Format::R8G8B8A8_UNORM => Self::Rgba8Unorm,
            _ => unreachable!("Unsupported swapchain format: {format:?}"),
        }
    }

    fn format(self) -> vk::Format {
        match self {
            Self::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            Self::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
            Self::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
            Self::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            Self::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        }
    }
}

// 数组下标是附件索引，值是片元输出位置。输入附件索引始终保持默认映射。
#[derive(Clone, Copy)]
pub(super) enum FragmentOutputId {
    HdrScene,
    SdrScene(ColorFormatsId),
    SdrPostProcess(ColorFormatsId),
}

impl FragmentOutputId {
    const fn scene(format: ColorFormatsId) -> Self {
        match format {
            ColorFormatsId::Rgba16Float => Self::HdrScene,
            _ => Self::SdrScene(format),
        }
    }

    pub(super) fn count(self) -> usize {
        self.locations().len()
    }

    // 管线预编译时使用键中的交换链格式。scRGB 只使用第一个槽位。
    pub(super) fn formats(self) -> [vk::Format; 2] {
        let sdr_format = match self {
            Self::HdrScene => vk::Format::UNDEFINED,
            Self::SdrScene(f) | Self::SdrPostProcess(f) => f.format(),
        };
        [ColorFormatsId::Rgba16Float.format(), sdr_format]
    }

    fn locations(self) -> &'static [u32] {
        match self {
            Self::HdrScene => &[0],
            Self::SdrScene(_) => &[0, vk::ATTACHMENT_UNUSED],
            Self::SdrPostProcess(_) => &[vk::ATTACHMENT_UNUSED, 0],
        }
    }

    pub(super) fn location_info(self) -> vk::RenderingAttachmentLocationInfoKHR<'static> {
        vk::RenderingAttachmentLocationInfoKHR::default().color_attachment_locations(self.locations())
    }

    // scRGB 直接绘制，每种 SDR 格式各有场景和输出两组输出映射。
    pub(super) const COUNT: usize = 1 + 2 * (ColorFormatsId::COUNT - 1);

    pub(super) fn all() -> impl Iterator<Item = Self> {
        std::iter::once(Self::HdrScene).chain(
            ColorFormatsId::iter()
                .skip(1)
                .flat_map(|f| [Self::SdrScene(f), Self::SdrPostProcess(f)]),
        )
    }

    pub(super) const COUNT_WITH_UNUSED_ATTACHMENTS: usize = ColorFormatsId::COUNT;

    pub(super) fn all_with_unused_attachments() -> impl Iterator<Item = Self> {
        std::iter::once(Self::HdrScene).chain(ColorFormatsId::iter().skip(1).map(Self::SdrPostProcess))
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::HdrScene => 0,
            Self::SdrPostProcess(f) => f as usize,
            Self::SdrScene(f) => ColorFormatsId::COUNT - 1 + f as usize,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::vulkan) enum GraphicsStateKey {
    Scene(SceneStateId, ColorFormatsId),
    PostProcess(PostProcessStateId, ColorFormatsId),
}

impl GraphicsStateKey {
    pub(super) fn input_id(self) -> VertexInputId {
        match self {
            Self::Scene(scene, _) => VertexInputId(Some(scene.layout())),
            Self::PostProcess(..) => VertexInputId(None),
        }
    }

    pub(super) fn vertex(self) -> VertexShader {
        match self {
            Self::Scene(scene, _) => scene.vertex(),
            Self::PostProcess(post_process, _) => post_process.vertex(),
        }
    }

    pub(super) fn fragment(self) -> FragmentShader {
        match self {
            Self::Scene(scene, _) => scene.fragment(),
            Self::PostProcess(post_process, _) => post_process.fragment(),
        }
    }

    const fn fragment_output(self) -> Option<FragmentOutputId> {
        use PostProcessStateId::{OutputSrgb, OutputUnorm};
        match self {
            Self::Scene(_, format) => Some(FragmentOutputId::scene(format)),
            Self::PostProcess(state @ (OutputSrgb | OutputUnorm), format) => match Self::sdr_post_process(format) {
                Some(Self::PostProcess(expected, _)) if expected as usize == state as usize => {
                    Some(FragmentOutputId::SdrPostProcess(format))
                }
                _ => None,
            },
        }
    }

    pub(super) fn fragment_output_id(self) -> FragmentOutputId {
        self.fragment_output()
            .expect("Unsupported graphics state and color format combination")
    }

    pub(in crate::vulkan) fn location_info(self) -> vk::RenderingAttachmentLocationInfoKHR<'static> {
        self.fragment_output_id().location_info()
    }

    pub(in crate::vulkan) fn scene_location_info(format: ColorFormatsId) -> vk::RenderingAttachmentLocationInfoKHR<'static> {
        FragmentOutputId::scene(format).location_info()
    }

    pub(in crate::vulkan) const fn sdr_post_process(format: ColorFormatsId) -> Option<Self> {
        let post_process = match format {
            ColorFormatsId::Rgba16Float => return None,
            ColorFormatsId::Bgra8Srgb | ColorFormatsId::Rgba8Srgb => PostProcessStateId::OutputSrgb,
            ColorFormatsId::Bgra8Unorm | ColorFormatsId::Rgba8Unorm => PostProcessStateId::OutputUnorm,
        };
        Some(Self::PostProcess(post_process, format))
    }

    const SCENE_PIPELINE_COUNT: usize = SceneStateId::COUNT * ColorFormatsId::COUNT;

    // 场景管线按格式和材质直接索引，后处理仅为支持的格式组合分配槽位。
    const POST_PROCESS_SLOTS: PostProcessSlots = {
        let mut indices = [[usize::MAX; PostProcessStateId::COUNT]; ColorFormatsId::COUNT];
        let mut count = 0;
        let mut format = 0;
        while format < ColorFormatsId::COUNT {
            let mut post_process = 0;
            while post_process < PostProcessStateId::COUNT {
                let key = Self::PostProcess(PostProcessStateId::VARIANTS[post_process], ColorFormatsId::VARIANTS[format]);
                if key.fragment_output().is_some() {
                    indices[format][post_process] = count;
                    count += 1;
                }
                post_process += 1;
            }
            format += 1;
        }
        PostProcessSlots { indices, count }
    };

    pub(super) const COUNT: usize = Self::SCENE_PIPELINE_COUNT + Self::POST_PROCESS_SLOTS.count;

    pub(super) const COUNT_WITH_UNUSED_ATTACHMENTS: usize = SceneStateId::COUNT + Self::POST_PROCESS_SLOTS.count;

    fn post_processes(format: ColorFormatsId) -> impl Iterator<Item = Self> {
        PostProcessStateId::iter()
            .map(move |state| Self::PostProcess(state, format))
            .filter(|key| key.fragment_output().is_some())
    }

    pub(super) fn all() -> impl Iterator<Item = Self> {
        ColorFormatsId::iter().flat_map(|format| {
            SceneStateId::iter()
                .map(move |scene| Self::Scene(scene, format))
                .chain(Self::post_processes(format))
        })
    }

    pub(super) fn all_with_unused_attachments() -> impl Iterator<Item = Self> {
        SceneStateId::iter()
            .map(|scene| Self::Scene(scene, ColorFormatsId::Rgba16Float))
            .chain(ColorFormatsId::iter().flat_map(Self::post_processes))
    }

    pub(super) fn pipeline_index(self, unused_attachments: bool) -> usize {
        match self {
            Self::Scene(scene, format) => {
                if unused_attachments {
                    scene as usize
                } else {
                    format as usize * SceneStateId::COUNT + scene as usize
                }
            }
            Self::PostProcess(state, format) => {
                let index = Self::POST_PROCESS_SLOTS.indices[format as usize][state as usize];
                assert_ne!(index, usize::MAX, "Unsupported post-process and color format combination");
                let offset = if unused_attachments {
                    SceneStateId::COUNT
                } else {
                    Self::SCENE_PIPELINE_COUNT
                };
                offset + index
            }
        }
    }

    // 同一槽位的创建参数必须一致，即使 SDR 绘制先于预热到达。
    // 仅用于管线创建，录制命令时仍按实际附件数量设置位置映射。
    pub(super) fn creation_key(self, unused_attachments: bool) -> Self {
        match self {
            Self::Scene(scene, _) if unused_attachments => Self::Scene(scene, ColorFormatsId::Rgba16Float),
            _ => self,
        }
    }
}

struct PostProcessSlots {
    indices: [[usize; PostProcessStateId::COUNT]; ColorFormatsId::COUNT],
    count: usize,
}

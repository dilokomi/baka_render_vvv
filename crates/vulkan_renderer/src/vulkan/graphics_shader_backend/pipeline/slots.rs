use super::{ColorFormatsId, FragmentOutputId, GraphicsStateKey};
use communication::graphics::{PostProcessStateId, SceneStateId};
use strum::{EnumCount, IntoEnumIterator, VariantArray};

// scRGB 直接绘制，每种 SDR 格式各有场景和输出两组输出映射。
impl FragmentOutputId {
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

struct PostProcessSlots {
    indices: [[usize; PostProcessStateId::COUNT]; ColorFormatsId::COUNT],
    count: usize,
}

impl GraphicsStateKey {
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

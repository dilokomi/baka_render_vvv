macro_rules! vertex_layouts {
    (@vertices [$color:ty, $uv:ty]) => { Vertices<$color, $uv> };
    (@vertices [$color:ty, $uv:ty] Color $($rest:ident)*) => {
        vertex_layouts!(@vertices [Vec<Vec4>, $uv] $($rest)*)
    };
    (@vertices [$color:ty, $uv:ty] Uv $($rest:ident)*) => {
        vertex_layouts!(@vertices [$color, Vec<Vec2>] $($rest)*)
    };
    (@stream $v:ident Color) => { bytemuck::cast_slice($v.colors()) };
    (@stream $v:ident Uv) => { bytemuck::cast_slice($v.uvs()) };
    // 顶点绑定始终按 Position、Color、Uv 排列。
    (@streams $v:ident [Uv, Color]) => { vertex_layouts!(@streams $v [Color, Uv]) };
    (@streams $v:ident [$($attr:ident),*]) => {
        [bytemuck::cast_slice($v.positions()), $(vertex_layouts!(@stream $v $attr)),*].into_iter()
    };
    ($($entry:ident => [$($attr:ident),*]),+ $(,)?) => {
        pub(crate) mod layouts {
            use super::super::mesh::{VertexData, VertexFlags, Vertices};
            use glam::{Vec2, Vec4};
            use strum_macros::{EnumCount, EnumIter, VariantArray};

            #[repr(usize)]
            #[derive(Clone, Copy, Debug, PartialEq, Eq, EnumCount, EnumIter, VariantArray)]
            pub enum VertexLayout { $($entry),+ }
            impl VertexLayout {
                pub const fn flags(self) -> VertexFlags {
                    match self { $(Self::$entry => VertexFlags::empty()$(.union(VertexFlags::$attr))*,)+ }
                }
            }
            $(
                #[derive(Clone, Copy)]
                pub struct $entry;
                const _: () = assert!(VertexLayout::$entry.flags().bits().count_ones() as usize == <[&str]>::len(&[$(stringify!($attr)),*]));
                impl crate::sealed::Registered for vertex_layouts!(@vertices [(), ()] $($attr)*) {}
                impl VertexData for vertex_layouts!(@vertices [(), ()] $($attr)*) {
                    type Layout = $entry;
                    const LAYOUT: VertexLayout = VertexLayout::$entry;

                    fn count(&self) -> usize {
                        self.positions().len()
                    }

                    fn streams(&self) -> impl ExactSizeIterator<Item = &[u8]> {
                        vertex_layouts!(@streams self [$($attr),*])
                    }
                }
            )+
        }
    };
}

macro_rules! object_types {
    ($($object:ident => $binding:literal),+ $(,)?) => {
        #[repr(usize)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, EnumCount, EnumIter, VariantArray)]
        pub enum ObjectType { $($object),+ }
        impl ObjectType {
            pub const fn binding(self) -> u32 {
                match self { $(Self::$object => $binding,)+ }
            }
            pub const fn stride(self) -> usize {
                match self { $(Self::$object => size_of::<$object>(),)+ }
            }
        }
        $(impl crate::sealed::Registered for $object {}
          impl ObjectData for $object { const TYPE: ObjectType = ObjectType::$object; })+
        const _: () = {
            #[deny(unreachable_patterns)]
            match 0u32 { $($binding => (),)+ _ => () }
        };
    };
}

// 枚举成员与 Slang 入口同名,编译期生成以 NUL 结尾的静态 C 字符串.
macro_rules! shader_enum {
    ($name:ident { $($entry:ident),+ $(,)? }) => {
        #[allow(non_camel_case_types)]
        #[repr(usize)]
        #[derive(Clone, Copy, EnumCount, EnumIter, VariantArray, IntoStaticStr)]
        pub enum $name { $($entry),+ }

        impl $name {
            pub const fn entry_point(self) -> &'static CStr {
                match self {
                    $(Self::$entry => const {
                        match CStr::from_bytes_with_nul(concat!(stringify!($entry), "\0").as_bytes()) {
                            Ok(name) => name,
                            Err(_) => panic!("Invalid shader entry point"),
                        }
                    }),+
                }
            }
        }
    };
}

macro_rules! vertex_shaders {
    ($($entry:ident),+ $(,)?) => {
        shader_enum!(VertexShader { $($entry),+ });
    };
}

macro_rules! fragment_shaders {
    ($($entry:ident),+ $(,)?) => {
        shader_enum!(FragmentShader { $($entry),+ });
    };
}

macro_rules! graphics_states {
    (@type None) => { () };
    (@type $object:ident) => { $object };
    (@layout None) => { () };
    (@layout $layout:ident) => { layouts::$layout };
    (@layout_id None) => { None };
    (@layout_id $layout:ident) => { Some(VertexLayout::$layout) };
    (@object None) => { None };
    (@object $object:ident) => { Some(<$object as ObjectData>::TYPE) };
    ($($name:ident => ($layout:ident, $object:ident, $vs:ident, $fs:ident)),+ $(,)?) => {
        #[repr(usize)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, EnumCount, EnumIter, VariantArray)]
        pub enum GraphicsStateId { $($name),+ }
        impl GraphicsStateId {
            pub const fn layout(self) -> Option<VertexLayout> {
                match self { $(Self::$name => graphics_states!(@layout_id $layout),)+ }
            }
            pub const fn object_type(self) -> Option<ObjectType> {
                match self { $(Self::$name => graphics_states!(@object $object),)+ }
            }
            pub const fn vertex(self) -> VertexShader {
                match self { $(Self::$name => VertexShader::$vs,)+ }
            }
            pub const fn fragment(self) -> FragmentShader {
                match self { $(Self::$name => FragmentShader::$fs,)+ }
            }
            // 按注册顺序生成紧凑的场景索引，全屏状态不占用间接绘制槽位。
            pub const SCENE_COUNT: usize = 0 $(+ Self::$name.layout().is_some() as usize)+;
            pub const SCENES: [(Self, VertexLayout); Self::SCENE_COUNT] = {
                use strum::VariantArray;
                let mut scenes = [(Self::VARIANTS[0], VertexLayout::VARIANTS[0]); Self::SCENE_COUNT];
                let mut i = 0;
                $(if let Some(layout) = Self::$name.layout() {
                    scenes[i] = (Self::$name, layout);
                    i += 1;
                })+
                assert!(i == Self::SCENE_COUNT);
                scenes
            };
            pub const fn scene_index(self) -> usize {
                use strum::EnumCount;
                const SLOTS: [usize; GraphicsStateId::COUNT] = {
                    let mut slots = [usize::MAX; GraphicsStateId::COUNT];
                    let mut i = 0;
                    while i < GraphicsStateId::SCENE_COUNT {
                        slots[GraphicsStateId::SCENES[i].0 as usize] = i;
                        i += 1;
                    }
                    slots
                };
                let slot = SLOTS[self as usize];
                assert!(slot != usize::MAX, "fullscreen state has no draw range");
                slot
            }
        }
        $(
            pub struct $name;
            impl crate::sealed::Registered for $name {}
            impl GraphicsState for $name {
                type Layout = graphics_states!(@layout $layout);
                type Object = graphics_states!(@type $object);
                const ID: GraphicsStateId = GraphicsStateId::$name;
            }
        )+
    };
}

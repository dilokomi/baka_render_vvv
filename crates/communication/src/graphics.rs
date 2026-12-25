//! 顶点布局、对象存储、着色器入口和绘制状态的统一注册表。
#[macro_use]
mod macros;

use super::object::{ColorObject, ColorUvObject, ObjectData, UvObject};
use layouts::VertexLayout;
use std::ffi::CStr;
use strum_macros::{EnumCount, EnumIter, IntoStaticStr, VariantArray};

pub trait GraphicsState: crate::sealed::Registered {
    type Layout;
    type Object;
    const ID: GraphicsStateId;
}

vertex_layouts! {
    Color => [Color],
    Uv => [Uv],
    ColorUv => [Color, Uv],
}

// Set 1 的布局由 vulkan_renderer 在编译期与 Slang 反射结果核对。
object_types! {
    ColorObject => 0,
    UvObject => 1,
    ColorUvObject => 2,
}

vertex_shaders! {
    vertColor,
    vertUv,
    vertColorUv,
    vertFullscreen,
}

fragment_shaders! {
    fragColor,
    fragUv,
    fragColorUv,
    fragOutputSrgb,
    fragOutputUnorm,
}

graphics_states! {
    //              顶点布局  对象类型       VS              FS
    Color       => (Color,   ColorObject,   vertColor,      fragColor),
    Uv          => (Uv,      UvObject,      vertUv,         fragUv),
    ColorUv     => (ColorUv, ColorUvObject, vertColorUv,    fragColorUv),
    OutputSrgb  => (None,    None,          vertFullscreen, fragOutputSrgb),
    OutputUnorm => (None,    None,          vertFullscreen, fragOutputUnorm),
}

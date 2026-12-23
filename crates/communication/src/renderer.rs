use crate::mesh::{MeshHandle, VertexData};

/// 游戏构建场景时需要的渲染能力。
pub trait Renderer {
    /// 创建网格，返回与顶点布局匹配的句柄。
    fn create_mesh<V: VertexData>(&mut self, vertices: V, indices: &[u16]) -> MeshHandle<V::Layout>;

    /// 返回场景纹理的宽高比。
    fn texture_aspect(&self) -> f32;
}

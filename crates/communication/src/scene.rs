use super::{
    graphics::{GraphicsState, GraphicsStateId},
    mesh::{MeshHandle, MeshRange},
    object::{ObjectData, ObjectType},
};
use glam::Mat4;
use strum::EnumCount;

#[derive(Default)]
pub struct RenderCamera {
    pub view: Mat4,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

/// 只在创建它的 RenderScene 本帧内有效。
#[derive(Clone, Copy)]
pub struct ObjectHandle<T> {
    index: u32,
    marker: std::marker::PhantomData<T>,
}

pub struct DrawItem {
    pub mesh: MeshRange,
    pub object_index: u32,
}

#[derive(Default)]
pub struct RenderScene {
    pub camera: RenderCamera,
    pub objects: [Vec<u8>; ObjectType::COUNT],
    pub draws: [Vec<DrawItem>; GraphicsStateId::SCENE_COUNT],
}
impl RenderScene {
    pub fn clear(&mut self) {
        self.objects.iter_mut().for_each(Vec::clear);
        self.draws.iter_mut().for_each(Vec::clear);
    }

    pub fn create_object<T: ObjectData>(&mut self, object: T) -> ObjectHandle<T> {
        let bytes = &mut self.objects[T::TYPE as usize];
        let index = (bytes.len() / size_of::<T>()).try_into().unwrap();
        bytes.extend_from_slice(bytemuck::bytes_of(&object));
        ObjectHandle {
            index,
            marker: std::marker::PhantomData,
        }
    }

    /// 记录当前帧的区间快照，提交前不得删除或搬迁场景中的网格。
    pub fn draw<M: GraphicsState>(&mut self, mesh: &MeshHandle<M::Layout>, _: M, object: ObjectHandle<M::Object>)
    where
        M::Object: ObjectData,
    {
        let ty = M::Object::TYPE;
        debug_assert_eq!(M::ID.object_type(), Some(ty));
        debug_assert!((object.index as usize) < self.objects[ty as usize].len() / ty.stride());
        self.draws[M::ID.scene_index()].push(DrawItem {
            mesh: mesh.inner.draw_range(),
            object_index: object.index,
        });
    }
}

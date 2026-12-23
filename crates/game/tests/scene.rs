use communication::{
    RenderScene, Renderer,
    mesh::{MeshHandle, VertexData},
};
use game::Game;

#[derive(Default)]
struct TestRenderer {
    meshes: usize,
}

impl Renderer for TestRenderer {
    fn create_mesh<V: VertexData>(&mut self, vertices: V, indices: &[u16]) -> MeshHandle<V::Layout> {
        assert!(indices.iter().all(|&i| usize::from(i) < vertices.count()));
        let handle = MeshHandle::new(self.meshes);
        self.meshes += 1;
        handle
    }

    fn texture_aspect(&self) -> f32 {
        1.5
    }
}

#[test]
fn grid_reuses_meshes_and_replaces_previous_frame() {
    let mut renderer = TestRenderer::default();
    let game = Game::new(&mut renderer);
    let mut scene = RenderScene::default();
    for _ in 0..2 {
        game.extract_render_scene(&mut scene);
        assert_eq!(scene.draws.iter().map(Vec::len).sum::<usize>(), 100);
        assert!(scene.draws.iter().flatten().all(|draw| draw.mesh < renderer.meshes));
    }
    assert!(renderer.meshes < 100);
}

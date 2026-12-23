use crate::{
    communication::{
        RenderScene, graphics,
        mesh::{self, MeshHandle, Vertices},
        object::{ColorObject, ColorUvObject, UvObject},
    },
    renderer::Renderer,
};
use glam::{Mat4, Vec2, Vec3, Vec4};
use rand::{Rng, RngExt};
use std::time::Duration;

const SIDE: usize = 10;
const INDICES: &[u16] = &[0, 1, 2, 2, 3, 0];

pub(super) enum Quad {
    Color(MeshHandle<mesh::Color>),
    Uv(MeshHandle<mesh::Uv>),
    ColorUv(MeshHandle<mesh::ColorUv>, Vec4),
}

fn random_color(rng: &mut impl Rng) -> Vec4 {
    let mut channel = || rng.random_range(-10.0..=100.0);
    Vec4::new(channel(), channel(), channel(), 1.0)
}

pub(super) fn grid(renderer: &mut Renderer) -> Vec<Quad> {
    let mut rng = rand::rng();
    // 顶点按左下、右下、右上、左上排列。图片原点在左上。
    let uvs = || vec![Vec2::Y, Vec2::ONE, Vec2::X, Vec2::ZERO];
    let aspect = renderer.texture_aspect();
    let photo_size = Vec2::new(aspect.min(1.0), (1.0 / aspect).min(1.0));
    let quad = |size: Vec2| {
        let corners = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        Vertices::new(corners.into_iter().map(|xy| (xy - Vec2::splat(0.5)) * size * 0.66).collect())
    };
    let uv_mesh = renderer.create_mesh(quad(photo_size).with_uvs(uvs()), INDICES);
    (0..SIDE * SIDE)
        .map(|i| {
            if i % 3 == 1 {
                return Quad::Uv(uv_mesh);
            }
            let colored = quad(if i % 3 == 0 { Vec2::ONE } else { photo_size })
                .with_colors((0..4).map(|_| random_color(&mut rng)).collect());
            if i % 3 == 0 {
                Quad::Color(renderer.create_mesh(colored, INDICES))
            } else {
                Quad::ColorUv(renderer.create_mesh(colored.with_uvs(uvs()), INDICES), random_color(&mut rng))
            }
        })
        .collect()
}

// XY 平面，绕各自中心旋转。对角线小于网格间距。
pub(super) fn transform(i: usize, elapsed: Duration) -> Mat4 {
    let center = (SIDE - 1) as f32 * 0.5;
    let position = Vec3::new((i % SIDE) as f32 - center, center - (i / SIDE) as f32, 0.0);
    let angle = (elapsed.as_secs_f64() % 4.0) as f32 * std::f32::consts::FRAC_PI_2 + i as f32 * 0.17;
    Mat4::from_translation(position) * Mat4::from_rotation_z(angle)
}

impl Quad {
    pub fn draw(&self, scene: &mut RenderScene, model: Mat4) {
        match *self {
            Self::Color(mesh) => {
                let object = scene.create_object(ColorObject { model });
                scene.draw(mesh, graphics::Color, object);
            }
            Self::Uv(mesh) => {
                let object = scene.create_object(UvObject { model });
                scene.draw(mesh, graphics::Uv, object);
            }
            Self::ColorUv(mesh, tint) => {
                let object = scene.create_object(ColorUvObject { model, tint });
                scene.draw(mesh, graphics::ColorUv, object);
            }
        }
    }
}

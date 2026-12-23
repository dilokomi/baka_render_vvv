implementing shader;

struct Camera { float4x4 viewProj; };
struct ColorObject { float4x4 model; };
struct UvObject { float4x4 model; };
struct ColorUvObject { float4x4 model; float4 tint; };

[[vk::binding(0, 0)]] ConstantBuffer<Camera> camera;

// Set 1 在场景绘制前统一绑定。每个入口用包含 firstInstance 的对象索引访问自己的 SSBO。
[[vk::binding(0, 1)]] StructuredBuffer<ColorObject> colorObjects;
[[vk::binding(1, 1)]] StructuredBuffer<UvObject> uvObjects;
[[vk::binding(2, 1)]] StructuredBuffer<ColorUvObject> colorUvObjects;

[[vk::binding(0, 2)]] Sampler2D photo;

struct ColorOutput {
    [[vk::location(0)]] float3 color;
    float4 position : SV_Position;
};

struct UvOutput {
    [[vk::location(1)]] float2 uv;
    float4 position : SV_Position;
};

struct ColorUvOutput {
    [[vk::location(0)]] float3 color;
    [[vk::location(1)]] float2 uv;
    float4 position : SV_Position;
};

float4 project(float2 position, float4x4 model) {
    return mul(camera.viewProj, mul(model, float4(position, 0.0, 1.0)));
}

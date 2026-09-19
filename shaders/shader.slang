// scRGB 1.0 = 80 nits
struct VSInput {
    float2 inPosition;
    float3 inColor;
};
struct UniformBuffer {
    float4x4 model;
    float4x4 view;
    float4x4 proj;
    float4x4 mvp;
};
ConstantBuffer<UniformBuffer> ubo;
struct VertexOutput {
    float3 color;
    float4 sv_position : SV_Position;
};

[shader("vertex")]
VertexOutput vertMain(VSInput input) {
    VertexOutput output;
    output.sv_position = mul(ubo.mvp, float4(input.inPosition, 0.0, 1.0));
    output.color = input.inColor;
    return output;
}

[shader("fragment")]
float4 fragMain(VertexOutput inVert) : SV_Target
{
    float3 color = inVert.color;
    return float4(color, 1.0);
}
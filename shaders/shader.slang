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

//Khronos PBR Neutral 色调映射
//输入输出都是线性 Rec.709,输出落在 [0,1].
//0.76 以下不做高光压缩(只减去 4% 的菲涅耳偏移,暗部用二次曲线过渡到 0),
//1.0 会映射到约 0.87,把剩下的亮度空间留给高光.
//https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral
float3 toneMapPbrNeutral(float3 color) {
    //f16 渲染目标的亮度上限,同时防止 Inf/NaN 进入后面的除法
    color = clamp(color, 0.0, 65504.0);

    static const float startCompression = 0.8 - 0.04;
    static const float desaturation = 0.01; //去饱和, Khronos 默认0.15

    float x = min(color.r, min(color.g, color.b));
    //减去介电材质正对相机时 4% 的菲涅耳反射(F90 = 0.04),让基色在渲染结果中被精确复现
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return color;
    }

    float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return lerp(color, float3(newPeak, newPeak, newPeak), g);
}

[shader("fragment")]
float4 fragMainSRGB(VertexOutput inVert) : SV_Target
{
    float3 color = fragMain(inVert).rgb;
    return float4(toneMapPbrNeutral(color), 1.0);
}

// UNORM 附件不会自动做 sRGB 编码。逐通道转换线性 RGB，保留 alpha。
float linearToSrgb(float value)
{
    return value <= 0.0031308
        ? 12.92 * value
        : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

[shader("fragment")]
float4 fragMainSRGBUnorm(VertexOutput inVert) : SV_Target
{
    float4 color = fragMainSRGB(inVert);
    return float4(linearToSrgb(color.r), linearToSrgb(color.g), linearToSrgb(color.b), color.a);
}

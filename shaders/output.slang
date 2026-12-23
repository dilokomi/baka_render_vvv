implementing shader;

// SDR 输出 Pass。全屏三角形无需顶点缓冲区或插值 UV。
[[vk::binding(1, 2)]] Texture2D<float4> sceneColor;

[shader("vertex")]
float4 vertFullscreen(uint id : SV_VulkanVertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

float3 loadSceneColor(float4 position) {
    int2 pixel = int2(position.xy);
    return sceneColor.Load(int3(pixel, 0)).rgb;
}

// 每帧只选一个 SDR 入口。sRGB 附件由硬件编码，UNORM 在同一次绘制中执行 OETF。
[shader("fragment")]
float4 fragOutputSrgb(float4 position : SV_Position) : SV_Target {
    return float4(toneMapPbrNeutral(loadSceneColor(position)), 1.0);
}

[shader("fragment")]
float4 fragOutputUnorm(float4 position : SV_Position) : SV_Target {
    return float4(srgbOetf(toneMapPbrNeutral(loadSceneColor(position))), 1.0);
}

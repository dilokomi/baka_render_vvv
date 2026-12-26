implementing shader;

// SDR 输出 Pass。全屏三角形无需顶点缓冲区或插值 UV。
[shader("vertex")]
float4 vertFullscreen(uint id : SV_VulkanVertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

// 输入附件 0 保持不变，输出位置 0 由渲染命令映射到交换链。
[[vk::binding(1, 2)]] [[vk::input_attachment_index(0)]]
SubpassInput<float4> sceneColor;

float3 loadToneMappedColor() {
    return toneMapPbrNeutral(sceneColor.SubpassLoad().rgb);
}

// 每帧只选一个 SDR 入口。sRGB 附件由硬件编码，UNORM 在同一次绘制中执行 OETF。
[shader("fragment")]
float4 fragOutputSrgb() : SV_Target {
    return float4(loadToneMappedColor(), 1.0);
}

[shader("fragment")]
float4 fragOutputUnorm() : SV_Target {
    return float4(srgbOetf(loadToneMappedColor()), 1.0);
}

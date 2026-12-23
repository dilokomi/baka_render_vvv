implementing shader;

[shader("vertex")]
ColorOutput vertColor(
    [[vk::location(0)]] float2 position,
    [[vk::location(1)]] float4 color,
    uint id : SV_VulkanInstanceID
) {
    ColorOutput output;
    output.position = project(position, colorObjects[id].model);
    output.color = color.rgb;
    return output;
}

[shader("vertex")]
UvOutput vertUv(
    [[vk::location(0)]] float2 position,
    [[vk::location(2)]] float2 uv,
    uint id : SV_VulkanInstanceID
) {
    UvOutput output;
    output.position = project(position, uvObjects[id].model);
    output.uv = uv;
    return output;
}

[shader("vertex")]
ColorUvOutput vertColorUv(
    [[vk::location(0)]] float2 position,
    [[vk::location(1)]] float4 color,
    [[vk::location(2)]] float2 uv,
    uint id : SV_VulkanInstanceID
) {
    ColorUvObject obj = colorUvObjects[id];
    ColorUvOutput output;
    output.position = project(position, obj.model);
    output.uv = uv;
    // 把测试场景的 [-10, 100] HDR 颜色映射为适度的染色，保留照片细节。
    output.color = 0.5 + (lerp(color.rgb, obj.tint.rgb, uv.x * uv.y) + 10.0) / 110.0;
    return output;
}

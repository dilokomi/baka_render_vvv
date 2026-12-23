implementing shader;

[shader("fragment")]
float4 fragColor(ColorOutput input) : SV_Target {
    return float4(input.color, 1.0);
}

[shader("fragment")]
float4 fragUv(UvOutput input) : SV_Target {
    return photo.Sample(input.uv);
}

[shader("fragment")]
float4 fragColorUv(ColorUvOutput input) : SV_Target {
    return float4(photo.Sample(input.uv).rgb * input.color, 1.0);
}

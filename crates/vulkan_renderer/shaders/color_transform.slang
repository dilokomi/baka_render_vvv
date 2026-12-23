implementing shader;

//Khronos PBR Neutral 色调映射
//输入输出都是线性 Rec.709,输出落在 [0,1].
//0.76 以下不做高光压缩(只减去 4% 的菲涅耳偏移,暗部用二次曲线过渡到 0),
//1.0 会映射到约 0.87,把剩下的亮度空间留给高光.
//https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral
float3 toneMapPbrNeutral(float3 color) {
    //f16 渲染目标的亮度上限,同时防止 Inf/NaN 进入后面的除法
    color = clamp(color, 0.0, 65504.0);

    static const float startCompression = 0.8 - 0.04;
    static const float desaturation = 0.01; // 高光去饱和强度,Khronos 默认值为 0.15.

    float x = min(color.r, min(color.g, color.b));
    //减去介电材质正对相机时 4% 的菲涅耳反射(F90 = 0.04),让基色在渲染结果中被精确复现
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return color;
    }

    static const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return lerp(color, newPeak.xxx, g);
}

// UNORM 附件不会自动做 sRGB 编码.逐通道转换线性 RGB
float linearToSrgb(float value)
{
    return value <= 0.0031308
        ? 12.92 * value
        : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

float3 srgbOetf(float3 rgb) {
    return float3(linearToSrgb(rgb.r), linearToSrgb(rgb.g), linearToSrgb(rgb.b));
}

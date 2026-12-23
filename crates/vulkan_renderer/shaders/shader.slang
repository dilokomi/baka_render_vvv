// 顶点输入位置固定，各布局的 Buffer binding 按实际属性紧密排列。
// [[vk::location(0)]] position : float2  局部 XY
// [[vk::location(1)]] color    : float4  线性 RGBA
// [[vk::location(2)]] uv       : float2  UV 坐标
// 顶点输出 / 片元输入
// [[vk::location(0)]] color : float3  线性 RGB（Color、ColorUv）
// [[vk::location(1)]] uv    : float2  纹理坐标（Uv、ColorUv）
// scRGB 1.0 = 80 nits

module shader;

__include scene;
__include scene_vertex;
__include scene_fragment;
__include output;
__include color_transform;

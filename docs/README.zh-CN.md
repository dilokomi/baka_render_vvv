# Baka Render VVV

> [!WARNING]
> 本项目采用 [GNU GPLv3](../LICENSE) 许可证.分发基于本项目的衍生作品时,必须将整个衍生作品按 GPLv3 授权.
> 分发本项目或其衍生作品的二进制版本时,还必须按许可证第 6 条的规定提供完整的对应源代码.

## 工作区

在仓库根目录执行 `cargo run`，以便程序读取 `textures/`。构建 `vulkan_renderer` 需要能在 PATH 中找到 `slangc`。
主程序负责组装 `event`、`game` 和 `vulkan_renderer`，这三个 crate 的本地依赖仅限 `communication`。
运行 `python3 scripts/check_workspace.py` 检查依赖边界。运行 `cargo test -p game` 可在不初始化 SDL 和 Vulkan 的情况下测试场景生成。

## vulkan

[vulkan1.3](https://docs.vulkan.org/spec/latest/chapters/features.html#features-requirements)

其他扩展必须写兼容性

### shader object

自己维护传统管线后端而不是使用兼容层

许多新的移动设备不支持shader object或是Graphics pipeline libraries Fast Linking.这些设备性能通常足够,卡顿是不可接受的.

### Graphics pipeline libraries

支持Fast Linking时不再使用 优化linking

性能通常与Unlinked Shader Object接近.

### 着色器接口要求

顶点着色器(VS)与片元着色器(FS)独立编译.修改 [shader.slang](../crates/vulkan_renderer/shaders/shader.slang) 时,对每一种允许的 VS 与 FS 组合检查以下要求.

1. **FS 必须使用 VS 输出的每个用户定义分量.** 如果一些值是不需要的,额外创建一个不计算这个值的方法
2. **不要通过阶段接口传递消费端可以直接确定的常量.** 例如 Alpha 固定为 1 时,VS 只输出颜色的三个分量,FS 直接返回 `float4(input.color, 1.0)`.

这些要求是为了保证Unlinked Shader Object性能与Linked Shader Object性能接近.

Graphics pipeline libraries Fast Linking 也需要满足这些要求.

## 这里放一些对未来技术路线的规划,也就是TODO

- 允许跳过着色器初始化编译,用到了再编译.

- 适配镜面时使用镜像几何变换而不是虚拟摄像头.

- 使用基于帕尼尼投影的软件光栅化,这意味着必须是纯软件光栅化,而不是nanite那样的混合架构.

# Baka Render VVV

## 运行时要求

[vulkan1.3](https://docs.vulkan.org/spec/latest/chapters/features.html#features-requirements)

其他扩展必须写兼容性

## shader object

自己维护传统管线后端而不是使用兼容层

许多新的移动设备不支持shader object或是Graphics pipeline libraries Fast Linking.这些设备性能通常足够,卡顿是不可接受的.

## Graphics pipeline libraries

支持Fast Linking时不再使用 优化linking

性能通常与Unlinked Shader Object接近。

## 着色器接口要求

顶点着色器（VS）与片元着色器（FS）独立编译。修改 [shader.slang](shaders/shader.slang) 时，对每一种允许的 VS 与 FS 组合检查以下要求。

1. **FS 必须使用 VS 输出的每个用户定义分量。** 如果一些值是不需要的,额外创建一个不计算这个值的方法
2. **不要通过阶段接口传递消费端可以直接确定的常量。** 例如 Alpha 固定为 1 时，VS 只输出颜色的三个分量，FS 直接返回 `float4(input.color, 1.0)`。

这些要求是为了保证Unlinked Shader Object性能与Linked Shader Object性能接近。

Graphics pipeline libraries Fast Linking 也需要满足这些要求。

## 这里放一些对未来技术路线的规划,也就是TODO

允许跳过着色器初始化编译,用到了再编译.

适配镜面时使用镜像几何变换而不是虚拟摄像头

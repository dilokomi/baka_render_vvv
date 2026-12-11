# Baka Render VVV

## 运行时要求

[vulkan1.3](https://docs.vulkan.org/spec/latest/chapters/features.html#features-requirements)

其他扩展必须写兼容性

## 这里放一些对未来技术路线的规划,也就是TODO

渲染放到独立线程,以避免阻塞主线程的事件处理(特别是panic hook)。
禁止在主线程阻塞等待渲染线程

适配镜面时使用镜像几何变换而不是虚拟摄像头

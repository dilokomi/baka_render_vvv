# Baka Render VVV

[简体中文](docs/README.zh-CN.md)

> [!WARNING]
> This project is licensed under the [GNU GPLv3](LICENSE). If you distribute a derivative work, you must license the entire derivative work under GPLv3.
> If you distribute binaries of this project or a derivative work, you must also provide the complete corresponding source code as specified in Section 6 of the license.

## Workspace

Run `cargo run` from the repository root so the executable can find `textures/`. Building `vulkan_renderer` requires `slangc` on PATH.
The application connects `event`, `game` and `vulkan_renderer`. Their only local dependency is `communication`.
Run `python3 scripts/check_workspace.py` to check this rule and `cargo test -p game` to test scene generation without SDL or Vulkan initialization.

## Vulkan

The renderer requires [Vulkan 1.3](https://docs.vulkan.org/spec/latest/chapters/features.html#features-requirements). Provide a fallback for each additional extension you use.

### Shader objects

We maintain a traditional graphics pipeline backend to support devices that lack shader objects or fast linking for graphics pipeline libraries. Many recent mobile devices fall into this category. They typically have enough rendering power, but stuttering is unacceptable. Maintaining the backend directly avoids relying on a compatibility layer.

### Graphics pipeline libraries

When fast linking is available, the renderer skips link-time optimization. Performance is typically close to that of unlinked shader objects.

### Shader interface requirements

The vertex shader (VS) and fragment shader (FS) compile independently. When editing [shader.slang](crates/vulkan_renderer/shaders/shader.slang), check every supported VS and FS pairing against both rules.

1. **The FS must consume every component of every user-defined VS output.** If a pairing does not need a value, add a VS variant that skips computing it.
2. **Keep constants out of the stage interface when the consuming stage can supply them directly.** For example, if alpha is always 1, have the VS output only RGB and return `float4(input.color, 1.0)` in the FS.

These rules help unlinked shader objects perform comparably to linked shader objects. They also apply when using fast linking with graphics pipeline libraries.

## Roadmap

- Allow shader compilation to be deferred from initialization until first use.
- Implement mirrors by reflecting geometry instead of using a virtual camera.
- Use a fully software-based rasterizer for Panini projection. This rules out a hybrid architecture like Nanite's.

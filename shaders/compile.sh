slangc ./shaders/shader.slang \
    -O3 -target spirv -profile spirv_1_6 -fvk-use-entrypoint-name \
    -o ./shaders/shader.spv
#version 450
#extension GL_GOOGLE_include_directive : require
#include "uniforms.glsl"
layout(location = 0) in vec3 position;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec2 texcoord;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 uv;
void main() {
    vec4 world = object.model * vec4(position, 1.0);
    worldPosition = world.xyz;
    worldNormal = mat3(object.normalMatrix) * normal;
    uv = texcoord;
    gl_Position = scene.viewProjection * world;
}

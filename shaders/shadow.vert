#version 450
#extension GL_GOOGLE_include_directive : require
#include "uniforms.glsl"
layout(location = 0) in vec3 position;
layout(push_constant) uniform Shadow { mat4 viewProjection; } light;
void main() { gl_Position = light.viewProjection * object.model * vec4(position, 1.0); }

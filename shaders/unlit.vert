#version 450
#extension GL_GOOGLE_include_directive : require
#include "uniforms.glsl"
layout(location = 0) in vec3 position;
layout(location = 0) out vec3 color;
void main() {
    gl_Position = scene.viewProjection * object.model * vec4(position, 1.0);
    color = object.albedo.rgb;
}

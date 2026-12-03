#version 450
layout(location = 0) in vec3 position;
layout(push_constant) uniform Marker { mat4 mvp; vec4 color; } marker;
layout(location = 0) out vec3 color;
void main() {
    gl_Position = marker.mvp * vec4(position, 1.0);
    color = marker.color.rgb;
}

layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 viewProjection;
    vec4 camera;
    vec4 ambient;
    vec4 direction;
    vec4 directionalColor;
    uvec4 lightCounts;
    mat4 sunMatrix;
    mat4 spotMatrix;
    vec4 shadows;
} scene;
layout(std140, set = 1, binding = 0) uniform Model {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specular;
    vec4 parameters;
} object;

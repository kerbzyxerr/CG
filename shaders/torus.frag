#version 450
#extension GL_GOOGLE_include_directive : require
#include "uniforms.glsl"
struct PointLight { vec4 position; vec4 color; };
struct SpotLight { vec4 position; vec4 direction; vec4 color; vec4 angles; };
layout(std430, set = 0, binding = 1) readonly buffer Points { PointLight lights[]; } points;
layout(std430, set = 0, binding = 2) readonly buffer Spots { SpotLight lights[]; } spots;
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 vertexColor;
layout(location = 0) out vec4 outColor;

vec3 safeNormalize(vec3 value) {
    return value * inversesqrt(max(dot(value, value), 0.000001));
}
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo) {
    float diffuse = max(dot(N, L), 0.0);
    vec3 H = safeNormalize(L + V);
    float highlight = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), max(object.parameters.x, 1.0)) : 0.0;
    return (albedo * diffuse + object.specular.rgb * highlight) * radiance;
}
void main() {
    vec3 N = safeNormalize(worldNormal);
    vec3 V = safeNormalize(scene.camera.xyz - worldPosition);
    vec3 albedo = object.albedo.rgb * vertexColor;
    vec3 illumination = albedo * scene.ambient.rgb * scene.ambient.w;
    illumination += blinnPhong(N, V, -scene.direction.xyz,
                               scene.directionalColor.rgb * scene.directionalColor.w, albedo);
    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        vec3 L = safeNormalize(delta);
        illumination += blinnPhong(N, V, L, light.color.rgb * light.color.w / distanceSquared, albedo);
    }
    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        vec3 L = safeNormalize(delta);
        float cosine = dot(light.direction.xyz, -L);
        float inner = light.angles.x, outer = light.angles.y;
        float cone = inner > outer ? smoothstep(outer, inner, cosine) : step(outer, cosine);
        illumination += blinnPhong(N, V, L, light.color.rgb * light.color.w * cone / distanceSquared, albedo);
    }
    outColor = vec4(illumination, 1.0);
}

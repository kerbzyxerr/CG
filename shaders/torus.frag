#version 450
#extension GL_GOOGLE_include_directive : require
#include "uniforms.glsl"
struct PointLight { vec4 position; vec4 color; };
struct SpotLight { vec4 position; vec4 direction; vec4 color; vec4 angles; };
layout(std430, set = 0, binding = 1) readonly buffer Points { PointLight lights[]; } points;
layout(std430, set = 0, binding = 2) readonly buffer Spots { SpotLight lights[]; } spots;
layout(set = 0, binding = 3) uniform sampler2DShadow sunShadow;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadow;
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;
layout(push_constant) uniform Sampling {
    layout(offset = 64) uint animated;
    float time;
    float strength;
    float padding;
} sampling;
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 outColor;

vec3 safeNormalize(vec3 value) { return value * inversesqrt(max(dot(value, value), 0.000001)); }
float visibility(sampler2DShadow map, mat4 matrix) {
    vec4 clip = matrix * vec4(worldPosition, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 position = clip.xyz / clip.w;
    vec2 coordinates = position.xy * 0.5 + 0.5;
    if (position.z <= 0.0 || position.z >= 1.0 || any(lessThan(coordinates, vec2(0))) || any(greaterThan(coordinates, vec2(1)))) return 1.0;
    return texture(map, vec3(coordinates, position.z));
}
vec3 sampleMap(sampler2D map, vec2 a, vec2 b, float weight) {
    return mix(texture(map, a).rgb, texture(map, b).rgb, weight);
}
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 specular) {
    float diffuse = max(dot(N, L), 0.0);
    vec3 H = safeNormalize(L + V);
    float highlight = diffuse > 0.0 ? pow(max(dot(N, H), 0.0), max(object.parameters.x, 1.0)) : 0.0;
    return (albedo * diffuse + specular * highlight) * radiance;
}
void main() {
    vec2 a = uv, b = uv;
    float weight = 0.0;
    vec3 modulation = vec3(1);
    if (sampling.animated != 0u) {
        vec2 delta = uv - 0.5;
        float angle = sampling.strength * 4.0 * sin(sampling.time + length(delta) * 8.0);
        float c = cos(angle), s = sin(angle);
        a = mat2(c, -s, s, c) * delta + 0.5 + 0.12 * vec2(sin(sampling.time), cos(sampling.time * 0.7));
        b = uv * 1.7 + vec2(-0.12, 0.08) * sampling.time;
        weight = 0.5 + 0.25 * sin(sampling.time + uv.x * 6.0);
        modulation = mix(vec3(0.65, 0.85, 1.0), vec3(1.0, 0.75, 0.55), 0.5 + 0.5 * sin(sampling.time));
    }
    vec3 albedo = object.albedo.rgb * sampleMap(albedoTexture, a, b, weight) * modulation;
    vec3 specular = object.specular.rgb * sampleMap(specularTexture, a, b, weight);
    vec3 emissive = sampleMap(emissiveTexture, a, b, weight);
    vec3 N = safeNormalize(worldNormal);
    vec3 V = safeNormalize(scene.camera.xyz - worldPosition);
    vec3 illumination = albedo * scene.ambient.rgb * scene.ambient.w;
    float sunVisibility = scene.shadows.x > 0.5 ? visibility(sunShadow, scene.sunMatrix) : 1.0;
    illumination += blinnPhong(N, V, -scene.direction.xyz, scene.directionalColor.rgb * scene.directionalColor.w, albedo, specular) * sunVisibility;
    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        illumination += blinnPhong(N, V, safeNormalize(delta), light.color.rgb * light.color.w / distanceSquared, albedo, specular);
    }
    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        vec3 L = safeNormalize(delta);
        float cosine = dot(light.direction.xyz, -L);
        float inner = light.angles.x, outer = light.angles.y;
        float cone = inner > outer ? smoothstep(outer, inner, cosine) : step(outer, cosine);
        float shadow = i == 0u && scene.shadows.x > 0.5 && scene.shadows.y > 0.5 ? visibility(spotShadow, scene.spotMatrix) : 1.0;
        illumination += blinnPhong(N, V, L, light.color.rgb * light.color.w * cone / distanceSquared, albedo, specular) * shadow;
    }
    outColor = vec4(illumination + emissive, 1.0);
}

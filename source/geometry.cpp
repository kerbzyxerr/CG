#include "geometry.hpp"

#include <cmath>
#include <glm/gtc/constants.hpp>
#include <stdexcept>

namespace geometry {
Mesh makeTorus(float majorRadius, float minorRadius, uint32_t rings, uint32_t sides) {
    if (!std::isfinite(majorRadius) || !std::isfinite(minorRadius) || minorRadius <= 0 ||
        majorRadius <= minorRadius || rings < 3 || sides < 3 || rings > 256 || sides > 256) {
        throw std::invalid_argument("Invalid torus dimensions or subdivisions");
    }
    Mesh mesh;
    mesh.vertices.reserve((rings + 1) * (sides + 1));
    mesh.indices.reserve(6 * rings * sides);
    for (uint32_t i = 0; i <= rings; ++i) {
        const float u = glm::two_pi<float>() * static_cast<float>(i) / rings;
        for (uint32_t j = 0; j <= sides; ++j) {
            const float v = glm::two_pi<float>() * static_cast<float>(j) / sides;
            const glm::vec3 position{(majorRadius + minorRadius * std::cos(v)) * std::cos(u),
                                     minorRadius * std::sin(v),
                                     (majorRadius + minorRadius * std::cos(v)) * std::sin(u)};
            const glm::vec3 normal{std::cos(v) * std::cos(u), std::sin(v), std::cos(v) * std::sin(u)};
            mesh.vertices.push_back({position,
                                     {1, 1, 1},
                                     normal,
                                     {static_cast<float>(i) / rings, static_cast<float>(j) / sides}});
        }
    }
    const uint32_t stride = sides + 1;
    for (uint32_t i = 0; i < rings; ++i) {
        for (uint32_t j = 0; j < sides; ++j) {
            const uint32_t a = i * stride + j, b = a + stride, c = b + 1, d = a + 1;
            mesh.indices.insert(mesh.indices.end(), {a, d, b, b, d, c});
        }
    }
    return mesh;
}

Mesh makeCube() {
    Mesh mesh;
    mesh.vertices = {{{-1, -1, -1}, {1, 1, 1}}, {{1, -1, -1}, {1, 1, 1}}, {{1, 1, -1}, {1, 1, 1}},
                     {{-1, 1, -1}, {1, 1, 1}},  {{-1, -1, 1}, {1, 1, 1}}, {{1, -1, 1}, {1, 1, 1}},
                     {{1, 1, 1}, {1, 1, 1}},    {{-1, 1, 1}, {1, 1, 1}}};
    mesh.indices = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3,
                    1, 2, 6, 1, 6, 5, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2};
    return mesh;
}
Mesh makePlane() {
    Mesh mesh;
    mesh.vertices = {{{-1, 0, -1}, {1, 1, 1}, {0, 1, 0}, {0, 0}},
                     {{1, 0, -1}, {1, 1, 1}, {0, 1, 0}, {2, 0}},
                     {{1, 0, 1}, {1, 1, 1}, {0, 1, 0}, {2, 2}},
                     {{-1, 0, 1}, {1, 1, 1}, {0, 1, 0}, {0, 2}}};
    mesh.indices = {0, 2, 1, 0, 3, 2};
    return mesh;
}
} // namespace geometry

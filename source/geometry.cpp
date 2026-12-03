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
    mesh.vertices.reserve(rings * sides);
    mesh.indices.reserve(6 * rings * sides);
    for (uint32_t i = 0; i < rings; ++i) {
        const float u = glm::two_pi<float>() * static_cast<float>(i) / rings;
        for (uint32_t j = 0; j < sides; ++j) {
            const float v = glm::two_pi<float>() * static_cast<float>(j) / sides;
            const glm::vec3 position{(majorRadius + minorRadius * std::cos(v)) * std::cos(u),
                                     minorRadius * std::sin(v),
                                     (majorRadius + minorRadius * std::cos(v)) * std::sin(u)};
            const glm::vec3 normalized =
                position / glm::vec3(majorRadius + minorRadius, minorRadius, majorRadius + minorRadius);
            mesh.vertices.push_back({position, glm::vec3(0.5f) + 0.5f * normalized});
            const uint32_t a = i * sides + j;
            const uint32_t b = ((i + 1) % rings) * sides + j;
            const uint32_t c = ((i + 1) % rings) * sides + (j + 1) % sides;
            const uint32_t d = i * sides + (j + 1) % sides;
            // Counterclockwise when viewed from outside; periodic indices close both seams.
            mesh.indices.insert(mesh.indices.end(), {a, d, b, b, d, c});
        }
    }
    return mesh;
}

} // namespace geometry

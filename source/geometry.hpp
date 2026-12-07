#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace geometry {
struct Vertex {
    glm::vec3 position;
    glm::vec3 color;
    glm::vec3 normal{0, 1, 0};
    glm::vec2 texcoord{};
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

Mesh makeTorus(float majorRadius, float minorRadius, uint32_t rings, uint32_t sides);
Mesh makeCube();
Mesh makePlane();
} // namespace geometry

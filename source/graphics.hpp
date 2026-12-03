#pragma once

#include "graphics_internal.hpp"
#include <string>

namespace graphics {
void check(VkResult result, const char* operation);

struct Buffer {
    VkBuffer handle{};
    VmaAllocation allocation{};
    void* mapped{};
};

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage);
void destroyBuffer(Buffer& buffer);
void writeBuffer(Buffer& buffer, const void* data, VkDeviceSize size);
VkShaderModule loadShader(const std::string& path);
} // namespace graphics

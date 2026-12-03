#include "graphics.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace graphics {
void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
    }
}

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer buffer;
    const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                  .size = size,
                                  .usage = usage,
                                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    const VmaAllocationCreateInfo allocation{.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                      VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                             .usage = VMA_MEMORY_USAGE_AUTO};
    VmaAllocationInfo details{};
    check(vmaCreateBuffer(internal::context.allocator, &info, &allocation, &buffer.handle, &buffer.allocation,
                          &details),
          "Create buffer");
    buffer.mapped = details.pMappedData;
    return buffer;
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle) {
        vmaDestroyBuffer(internal::context.allocator, buffer.handle, buffer.allocation);
        buffer = {};
    }
}

void writeBuffer(Buffer& buffer, const void* data, VkDeviceSize size) {
    std::memcpy(buffer.mapped, data, static_cast<size_t>(size));
    check(vmaFlushAllocation(internal::context.allocator, buffer.allocation, 0, size), "Flush buffer");
}

VkShaderModule loadShader(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Cannot open shader: " + path);
    }
    const auto length = file.tellg();
    if (length <= 0 || length % 4 != 0) {
        throw std::runtime_error("Invalid SPIR-V: " + path);
    }
    std::vector<uint32_t> code(static_cast<size_t>(length) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), length)) {
        throw std::runtime_error("Cannot read shader: " + path);
    }
    const VkShaderModuleCreateInfo info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                        .codeSize = code.size() * 4,
                                        .pCode = code.data()};
    VkShaderModule module{};
    check(vkCreateShaderModule(internal::context.device, &info, nullptr, &module), "Create shader");
    return module;
}
} // namespace graphics

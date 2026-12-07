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

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool deviceLocal = false);
void destroyBuffer(Buffer& buffer);
void writeBuffer(Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);
Buffer uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage);
struct Image {
    VkImage handle{};
    VmaAllocation allocation{};
    VkImageView view{};
    VkFormat format{};
    VkExtent2D extent{};
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};
Image createImage(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);
Image loadTexture(const std::string& path, bool srgb);
void destroyImage(Image& image);
void imageBarrier(VkCommandBuffer command, Image& image, VkImageLayout layout,
                  VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage,
                  VkAccessFlags sourceAccess, VkAccessFlags destinationAccess);
VkSampler createSampler(bool compareDepth = false);
VkShaderModule loadShader(const std::string& path);
} // namespace graphics

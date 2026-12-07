#include "graphics.hpp"

#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace graphics {
void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
    }
}

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool deviceLocal) {
    Buffer buffer;
    const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                  .size = size,
                                  .usage = usage,
                                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    const VmaAllocationCreateInfo allocation{
        .flags = deviceLocal ? 0u
                             : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                   VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = deviceLocal ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO,
        .requiredFlags =
            deviceLocal ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT};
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

void writeBuffer(Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset) {
    if (!buffer.mapped) {
        throw std::runtime_error("Buffer is not host mapped");
    }
    std::memcpy(static_cast<char*>(buffer.mapped) + offset, data, static_cast<size_t>(size));
    check(vmaFlushAllocation(internal::context.allocator, buffer.allocation, offset, size), "Flush buffer");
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
namespace {
void transfer(const std::function<void(VkCommandBuffer)>& record) {
    auto& context = internal::context;
    VkCommandPool pool{};
    const VkCommandPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                       .queueFamilyIndex = context.graphics_queue_index};
    check(vkCreateCommandPool(context.device, &info, nullptr, &pool), "Transfer command pool");
    try {
        VkCommandBuffer command{};
        const VkCommandBufferAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                                   .commandPool = pool,
                                                   .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                                   .commandBufferCount = 1};
        check(vkAllocateCommandBuffers(context.device, &allocate, &command), "Transfer commands");
        const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        check(vkBeginCommandBuffer(command, &begin), "Begin transfer");
        record(command);
        check(vkEndCommandBuffer(command), "End transfer");
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &command};
        check(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE), "Submit transfer");
        check(vkQueueWaitIdle(context.graphics_queue), "Wait transfer");
    } catch (...) {
        vkQueueWaitIdle(context.graphics_queue);
        vkDestroyCommandPool(context.device, pool, nullptr);
        throw;
    }
    vkDestroyCommandPool(context.device, pool, nullptr);
}
} // namespace

Buffer uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer staging{}, result{};
    try {
        staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        writeBuffer(staging, data, size);
        result = createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        transfer([&](VkCommandBuffer command) {
            const VkBufferCopy copy{0, 0, size};
            vkCmdCopyBuffer(command, staging.handle, result.handle, 1, &copy);
            const VkBufferMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                                .dstAccessMask = usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                                                                     ? VK_ACCESS_INDEX_READ_BIT
                                                                     : VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                .buffer = result.handle,
                                                .offset = 0,
                                                .size = size};
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 0, nullptr, 1, &barrier, 0, nullptr);
        });
    } catch (...) {
        destroyBuffer(staging);
        destroyBuffer(result);
        throw;
    }
    destroyBuffer(staging);
    return result;
}

Image createImage(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect) {
    Image image;
    image.format = format;
    image.extent = {width, height};
    image.aspect = aspect;
    const VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                 .imageType = VK_IMAGE_TYPE_2D,
                                 .format = format,
                                 .extent = {width, height, 1},
                                 .mipLevels = 1,
                                 .arrayLayers = 1,
                                 .samples = VK_SAMPLE_COUNT_1_BIT,
                                 .tiling = VK_IMAGE_TILING_OPTIMAL,
                                 .usage = usage};
    const VmaAllocationCreateInfo allocation{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                                             .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT};
    check(vmaCreateImage(internal::context.allocator, &info, &allocation, &image.handle, &image.allocation,
                         nullptr),
          "Create image");
    const VkImageViewCreateInfo view{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                     .image = image.handle,
                                     .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                     .format = format,
                                     .subresourceRange = {aspect, 0, 1, 0, 1}};
    try {
        check(vkCreateImageView(internal::context.device, &view, nullptr, &image.view), "Create image view");
    } catch (...) {
        destroyImage(image);
        throw;
    }
    return image;
}

void destroyImage(Image& image) {
    if (image.view) {
        vkDestroyImageView(internal::context.device, image.view, nullptr);
    }
    if (image.handle) {
        vmaDestroyImage(internal::context.allocator, image.handle, image.allocation);
    }
    image = {};
}

void imageBarrier(VkCommandBuffer command, Image& image, VkImageLayout layout,
                  VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage,
                  VkAccessFlags sourceAccess, VkAccessFlags destinationAccess) {
    const VkImageMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                       .srcAccessMask = sourceAccess,
                                       .dstAccessMask = destinationAccess,
                                       .oldLayout = image.layout,
                                       .newLayout = layout,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .image = image.handle,
                                       .subresourceRange = {image.aspect, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(command, sourceStage, destinationStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    image.layout = layout;
}

Image loadTexture(const std::string& path, bool srgb) {
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path.c_str(), &width, &height, &channels, 4), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("Cannot load texture: " + path);
    }
    Buffer staging{};
    Image image;
    try {
        const VkDeviceSize size = VkDeviceSize(width) * height * 4;
        staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        writeBuffer(staging, pixels.get(), size);
        image = createImage(static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                            srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        transfer([&](VkCommandBuffer command) {
            imageBarrier(command, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         VK_ACCESS_TRANSFER_WRITE_BIT);
            const VkBufferImageCopy copy{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1}};
            vkCmdCopyBufferToImage(command, staging.handle, image.handle,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            imageBarrier(command, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        });
    } catch (...) {
        destroyBuffer(staging);
        destroyImage(image);
        throw;
    }
    destroyBuffer(staging);
    return image;
}

VkSampler createSampler(bool compareDepth) {
    const VkSamplerCreateInfo info{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                   .magFilter = compareDepth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
                                   .minFilter = compareDepth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
                                   .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                   .addressModeU = compareDepth ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                                                : VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                   .addressModeV = compareDepth ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                                                : VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                   .addressModeW = compareDepth ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                                                : VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                   .compareEnable = compareDepth,
                                   .compareOp = VK_COMPARE_OP_LESS,
                                   .maxLod = 0,
                                   .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE};
    VkSampler sampler{};
    check(vkCreateSampler(internal::context.device, &info, nullptr, &sampler), "Create sampler");
    return sampler;
}
} // namespace graphics

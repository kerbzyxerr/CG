#include "application.hpp"
#include "geometry.hpp"
#include "graphics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace application {
namespace {
constexpr size_t objectCount = 4;
constexpr size_t materialCount = 3;
struct Object {
    glm::vec3 position{};
    glm::vec3 rotation{35, 0, 15};
    glm::vec3 scale{1};
    glm::vec3 albedo{1};
    glm::vec3 specular{0.5f};
    float shininess = 32;
    bool animated = false;
    float speed = 0.7f, radius = 1, height = 0.5f, phase = 0;
    double elapsed = 0;
    int material = 0;
    bool samplingEffect = false;
    float samplingStrength = 0.35f;
};
struct PointLight {
    glm::vec3 position{-3, 2, 2};
    glm::vec3 color{1, 0.55f, 0.25f};
    float intensity = 8;
};
struct SpotLight {
    glm::vec3 position{3, 3, 3};
    glm::vec3 direction{-0.8f, -1, -1};
    glm::vec3 color{0.35f, 0.65f, 1};
    float intensity = 25;
    float innerAngle = 16, outerAngle = 28;
};
struct alignas(16) SceneUniform {
    glm::mat4 viewProjection;
    glm::vec4 camera, ambient, direction, directionalColor;
    glm::uvec4 lightCounts;
    glm::mat4 sunMatrix, spotMatrix;
    glm::vec4 shadows;
};
struct alignas(16) ModelUniform {
    glm::mat4 model, normalMatrix;
    glm::vec4 albedo, specular, parameters;
};
struct alignas(16) PointUniform {
    glm::vec4 position, color;
};
struct alignas(16) SpotUniform {
    glm::vec4 position, direction, color, angles;
};
struct SamplingConstants {
    uint32_t animated;
    float time, strength, padding;
};
static_assert(sizeof(SceneUniform) == 288 && sizeof(ModelUniform) == 176 && sizeof(SamplingConstants) == 16);
static_assert(sizeof(PointUniform) == 32 && sizeof(SpotUniform) == 64);
struct Material {
    const char* name;
    size_t albedo, specular, emissive;
    VkDescriptorSet set{};
};
std::array<Material, materialCount> materials{{{"Brick", 0, 5, 5}, {"Tiles", 1, 5, 5}, {"Circuit", 2, 3, 4}}};
std::array<graphics::Image, 6> textures;
graphics::Image sunDepth, spotDepth;
VkSampler textureSampler{}, shadowSampler{};
VkFormat shadowFormat = VK_FORMAT_D32_SFLOAT;
constexpr uint32_t shadowSize = 1024;
float shadowExtent = 12, depthBias = 1.5f, slopeBias = 1.5f;
bool shadowsEnabled = true, spotShadows = true;
float samplingTime = 0;
std::array<Object, objectCount> objects;
std::vector<PointLight> pointLights{PointLight{}};
std::vector<SpotLight> spotLights{SpotLight{}};
glm::vec3 cameraPosition{5.5f, 5.5f, 13.5f};
float cameraYaw = -112, cameraPitch = -20, cameraRoll = 0, fov = 50;
bool perspective = true, paused = true, showLights = true;
float orthoSize = 5;
glm::vec3 ambientColor{1}, directionalDirection{-0.5f, -1, -0.4f}, directionalColor{1};
float ambientIntensity = 0.15f, directionalIntensity = 0.7f;
int selected = 0;
double previousTime = -1;

graphics::Buffer vertices, indices, cubeVertices, cubeIndices, sceneBuffer, pointBuffer, spotBuffer,
    lineBuffer, lineStaging, planeVertices, planeIndices, modelBuffer;
VkDeviceSize modelStride = 0, modelCapacity = 0, lineStagingCapacity = 0;
VkDeviceSize pointCapacity = 0, spotCapacity = 0, lineCapacity = 0;
uint32_t indexCount = 0, cubeIndexCount = 0, planeIndexCount = 0;
VkDescriptorSetLayout sceneLayout{}, modelLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorSet sceneSet{};
VkPipelineLayout pipelineLayout{};
VkPipeline pipeline{}, markerPipeline{}, linePipeline{}, shadowPipeline{};

glm::vec3 normalized(const glm::vec3& value, glm::vec3 fallback = {0, -1, 0}) {
    const float squared = glm::dot(value, value);
    return squared > 1e-8f ? value / std::sqrt(squared) : fallback;
}

void uploadMesh(const geometry::Mesh& mesh, graphics::Buffer& vertexBuffer, graphics::Buffer& indexBuffer,
                uint32_t& count) {
    vertexBuffer =
        graphics::uploadBuffer(mesh.vertices.data(), mesh.vertices.size() * sizeof(geometry::Vertex),
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    indexBuffer = graphics::uploadBuffer(mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t),
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    count = static_cast<uint32_t>(mesh.indices.size());
}

bool ensureBuffer(graphics::Buffer& buffer, VkDeviceSize& capacity, VkDeviceSize required,
                  VkBufferUsageFlags usage, bool deviceLocal = false) {
    if (required <= capacity) {
        return false;
    }
    const VkDeviceSize size = std::max(required, capacity * 2);
    auto replacement = graphics::createBuffer(size, usage, deviceLocal);
    graphics::destroyBuffer(buffer);
    buffer = replacement;
    capacity = size;
    return true;
}

void bindBuffer(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const graphics::Buffer& buffer,
                VkDeviceSize size) {
    const VkDescriptorBufferInfo info{buffer.handle, 0, size};
    const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = set,
                                     .dstBinding = binding,
                                     .descriptorCount = 1,
                                     .descriptorType = type,
                                     .pBufferInfo = &info};
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

void bindImage(VkDescriptorSet set, uint32_t binding, const graphics::Image& image, VkSampler sampler,
               VkImageLayout layout) {
    const VkDescriptorImageInfo info{sampler, image.view, layout};
    const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                     .dstSet = set,
                                     .dstBinding = binding,
                                     .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     .pImageInfo = &info};
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

void bindModelBuffer() {
    for (const auto& material : materials) {
        bindBuffer(material.set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, modelBuffer,
                   sizeof(ModelUniform));
    }
}

void createDescriptors() {
    const auto device = graphics::internal::context.device;
    const VkDescriptorSetLayoutBinding sceneBindings[]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding modelBindings[]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutCreateInfo sceneInfo{.sType =
                                                        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                    .bindingCount = 5,
                                                    .pBindings = sceneBindings};
    const VkDescriptorSetLayoutCreateInfo modelInfo{.sType =
                                                        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                    .bindingCount = 4,
                                                    .pBindings = modelBindings};
    graphics::check(vkCreateDescriptorSetLayout(device, &sceneInfo, nullptr, &sceneLayout), "Scene layout");
    graphics::check(vkCreateDescriptorSetLayout(device, &modelInfo, nullptr, &modelLayout),
                    "Material layout");
    const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                       {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, materialCount},
                                       {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * materialCount + 2}};
    const VkDescriptorPoolCreateInfo pool{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                          .maxSets = materialCount + 1,
                                          .poolSizeCount = 4,
                                          .pPoolSizes = sizes};
    graphics::check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool), "Descriptor pool");
    std::array<VkDescriptorSetLayout, materialCount + 1> layouts;
    layouts.fill(modelLayout);
    layouts[0] = sceneLayout;
    std::array<VkDescriptorSet, materialCount + 1> sets{};
    const VkDescriptorSetAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                               .descriptorPool = descriptorPool,
                                               .descriptorSetCount = materialCount + 1,
                                               .pSetLayouts = layouts.data()};
    graphics::check(vkAllocateDescriptorSets(device, &allocate, sets.data()), "Descriptor sets");
    sceneSet = sets[0];
    sceneBuffer = graphics::createBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    bindBuffer(sceneSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sceneBuffer, sizeof(SceneUniform));
    ensureBuffer(pointBuffer, pointCapacity, sizeof(PointUniform), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    ensureBuffer(spotBuffer, spotCapacity, sizeof(SpotUniform), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer, pointCapacity);
    bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer, spotCapacity);
    bindImage(sceneSet, 3, sunDepth, shadowSampler, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    bindImage(sceneSet, 4, spotDepth, shadowSampler, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
    const auto alignment = properties.limits.minUniformBufferOffsetAlignment;
    modelStride = (sizeof(ModelUniform) + alignment - 1) & ~(alignment - 1);
    ensureBuffer(modelBuffer, modelCapacity,
                 modelStride * (objectCount + pointLights.size() + spotLights.size() + 1),
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    for (size_t i = 0; i < materialCount; ++i) {
        auto& material = materials[i];
        material.set = sets[i + 1];
        bindImage(material.set, 1, textures[material.albedo], textureSampler,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bindImage(material.set, 2, textures[material.specular], textureSampler,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        bindImage(material.set, 3, textures[material.emissive], textureSampler,
                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    bindModelBuffer();
}

VkPipeline createPipeline(bool unlit, VkPrimitiveTopology topology, VkPipelineLayout layout) {
    const auto& context = graphics::internal::context;
    VkShaderModule vertex{}, fragment{};
    VkPipeline result{};
    try {
        vertex = graphics::loadShader(unlit ? "shaders/unlit.vert.spv" : "shaders/torus.vert.spv");
        fragment = graphics::loadShader(unlit ? "shaders/unlit.frag.spv" : "shaders/torus.frag.spv");
        const VkPipelineShaderStageCreateInfo stages[]{
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_VERTEX_BIT,
             .module = vertex,
             .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
             .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
             .module = fragment,
             .pName = "main"}};
        const VkVertexInputBindingDescription binding{0, sizeof(geometry::Vertex),
                                                      VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attributes[]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, position)},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, normal)},
            {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(geometry::Vertex, texcoord)}};
        const VkPipelineVertexInputStateCreateInfo input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = unlit ? 1u : 3u,
            .pVertexAttributeDescriptions = attributes};
        const VkPipelineInputAssemblyStateCreateInfo assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = topology};
        const VkPipelineViewportStateCreateInfo viewport{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1};
        const VkPipelineRasterizationStateCreateInfo raster{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = unlit ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .lineWidth = 1};
        const VkPipelineMultisampleStateCreateInfo sampling{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
        const VkPipelineDepthStencilStateCreateInfo depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
        const VkPipelineColorBlendAttachmentState attachment{
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                              VK_COLOR_COMPONENT_A_BIT};
        const VkPipelineColorBlendStateCreateInfo blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &attachment};
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        const VkPipelineDynamicStateCreateInfo dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = states};
        const VkGraphicsPipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                                .stageCount = 2,
                                                .pStages = stages,
                                                .pVertexInputState = &input,
                                                .pInputAssemblyState = &assembly,
                                                .pViewportState = &viewport,
                                                .pRasterizationState = &raster,
                                                .pMultisampleState = &sampling,
                                                .pDepthStencilState = &depth,
                                                .pColorBlendState = &blend,
                                                .pDynamicState = &dynamic,
                                                .layout = layout,
                                                .renderPass = context.render_pass};
        graphics::check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &result),
                        "Graphics pipeline");
    } catch (...) {
        if (vertex) {
            vkDestroyShaderModule(context.device, vertex, nullptr);
        }
        if (fragment) {
            vkDestroyShaderModule(context.device, fragment, nullptr);
        }
        throw;
    }
    vkDestroyShaderModule(context.device, vertex, nullptr);
    vkDestroyShaderModule(context.device, fragment, nullptr);
    return result;
}

VkPipeline createShadowPipeline() {
    const auto device = graphics::internal::context.device;
    const auto vertex = graphics::loadShader("shaders/shadow.vert.spv");
    VkPipeline result{};
    try {
        const VkPipelineShaderStageCreateInfo stage{.sType =
                                                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    .stage = VK_SHADER_STAGE_VERTEX_BIT,
                                                    .module = vertex,
                                                    .pName = "main"};
        const VkVertexInputBindingDescription binding{0, sizeof(geometry::Vertex),
                                                      VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attribute{0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                                                          offsetof(geometry::Vertex, position)};
        const VkPipelineVertexInputStateCreateInfo input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = 1,
            .pVertexAttributeDescriptions = &attribute};
        const VkPipelineInputAssemblyStateCreateInfo assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        const VkPipelineViewportStateCreateInfo viewport{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1};
        const VkPipelineRasterizationStateCreateInfo raster{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_BACK_BIT,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_TRUE,
            .lineWidth = 1};
        const VkPipelineMultisampleStateCreateInfo sampling{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
        const VkPipelineDepthStencilStateCreateInfo depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS};
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                      VK_DYNAMIC_STATE_DEPTH_BIAS};
        const VkPipelineDynamicStateCreateInfo dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 3,
            .pDynamicStates = states};
        const VkPipelineRenderingCreateInfo rendering{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .depthAttachmentFormat = shadowFormat};
        const VkGraphicsPipelineCreateInfo info{.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                                                .pNext = &rendering,
                                                .stageCount = 1,
                                                .pStages = &stage,
                                                .pVertexInputState = &input,
                                                .pInputAssemblyState = &assembly,
                                                .pViewportState = &viewport,
                                                .pRasterizationState = &raster,
                                                .pMultisampleState = &sampling,
                                                .pDepthStencilState = &depth,
                                                .pDynamicState = &dynamic,
                                                .layout = pipelineLayout};
        graphics::check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &result),
                        "Dynamic shadow pipeline");
    } catch (...) {
        vkDestroyShaderModule(device, vertex, nullptr);
        throw;
    }
    vkDestroyShaderModule(device, vertex, nullptr);
    return result;
}

void createPipelines() {
    const auto device = graphics::internal::context.device;
    const VkDescriptorSetLayout layouts[]{sceneLayout, modelLayout};
    const VkPushConstantRange ranges[]{{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)},
                                       {VK_SHADER_STAGE_FRAGMENT_BIT, 64, sizeof(SamplingConstants)}};
    const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                            .setLayoutCount = 2,
                                            .pSetLayouts = layouts,
                                            .pushConstantRangeCount = 2,
                                            .pPushConstantRanges = ranges};
    graphics::check(vkCreatePipelineLayout(device, &layout, nullptr, &pipelineLayout), "Pipeline layout");
    pipeline = createPipeline(false, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelineLayout);
    markerPipeline = createPipeline(true, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelineLayout);
    linePipeline = createPipeline(true, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, pipelineLayout);
    shadowPipeline = createShadowPipeline();
}

glm::mat4 modelMatrix(const Object& object) {
    auto position = object.position;
    auto rotation = glm::radians(object.rotation);
    if (object.animated) {
        const float t = static_cast<float>(object.elapsed) + object.phase;
        position += glm::vec3(object.radius * std::sin(t), object.height * std::sin(2 * t),
                              object.radius * 0.5f * std::sin(3 * t));
        rotation += glm::vec3(0.6f * t, t, 0.35f * std::sin(t));
    }
    auto model = glm::translate(glm::mat4(1), position);
    model = glm::rotate(model, rotation.z, {0, 0, 1});
    model = glm::rotate(model, rotation.y, {0, 1, 0});
    model = glm::rotate(model, rotation.x, {1, 0, 0});
    return glm::scale(model, object.scale);
}

glm::mat4 viewProjection(float aspect) {
    const float yaw = glm::radians(cameraYaw), pitch = glm::radians(cameraPitch);
    const glm::vec3 forward{std::cos(pitch) * std::cos(yaw), std::sin(pitch),
                            std::cos(pitch) * std::sin(yaw)};
    const glm::vec3 up =
        glm::vec3(glm::rotate(glm::mat4(1), glm::radians(cameraRoll), forward) * glm::vec4(0, 1, 0, 0));
    const auto view = glm::lookAt(cameraPosition, cameraPosition + forward, up);
    auto projection = perspective ? glm::perspective(glm::radians(fov), aspect, 0.1f, 100.0f)
                                  : glm::ortho(-orthoSize * aspect, orthoSize * aspect, -orthoSize, orthoSize,
                                               0.1f, 100.0f);
    projection[1][1] *= -1;
    return projection * view;
}

void appendCone(std::vector<geometry::Vertex>& lines, const SpotLight& light) {
    const auto add = [&](glm::vec3 a, glm::vec3 b) {
        lines.push_back({a, {1, 1, 1}});
        lines.push_back({b, {1, 1, 1}});
    };
    const glm::vec3 direction = normalized(light.direction);
    const glm::vec3 reference = std::abs(direction.y) > 0.95f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
    const glm::vec3 right = normalized(glm::cross(direction, reference));
    const glm::vec3 up = glm::cross(right, direction);
    constexpr float length = 3;
    const auto center = light.position + length * direction;
    const float radius = length * std::tan(glm::radians(light.outerAngle));
    add(light.position, center);
    for (int i = 0; i < 32; ++i) {
        const float a = glm::two_pi<float>() * static_cast<float>(i) / 32;
        const float b = glm::two_pi<float>() * static_cast<float>(i + 1) / 32;
        const auto first = center + radius * (right * std::cos(a) + up * std::sin(a));
        const auto second = center + radius * (right * std::cos(b) + up * std::sin(b));
        add(first, second);
        if (i % 4 == 0) {
            add(light.position, first);
        }
    }
}

void lightControls() {
    if (ImGui::CollapsingHeader("Ambient light")) {
        ImGui::ColorEdit3("Ambient color", &ambientColor.x);
        ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0, 1, "%.2f",
                           ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Directional light")) {
        ImGui::DragFloat3("Direction", &directionalDirection.x, 0.02f);
        ImGui::ColorEdit3("Light color", &directionalColor.x);
        ImGui::SliderFloat("Light intensity", &directionalIntensity, 0, 5, "%.2f",
                           ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Point lights")) {
        if (ImGui::Button("Add point light")) {
            pointLights.emplace_back();
        }
        for (size_t i = 0; i < pointLights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::TreeNode("point", "Point light %zu", i + 1)) {
                auto& light = pointLights[i];
                ImGui::DragFloat3("Position", &light.position.x, 0.05f);
                ImGui::ColorEdit3("Color", &light.color.x);
                ImGui::SliderFloat("Intensity", &light.intensity, 0, 100, "%.2f",
                                   ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::Button("Remove point")) {
                    pointLights.erase(pointLights.begin() + static_cast<std::ptrdiff_t>(i));
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }
    if (ImGui::CollapsingHeader("Spot lights")) {
        if (ImGui::Button("Add spot light")) {
            spotLights.emplace_back();
        }
        for (size_t i = 0; i < spotLights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::TreeNode("spot", "Spot light %zu", i + 1)) {
                auto& light = spotLights[i];
                ImGui::DragFloat3("Position", &light.position.x, 0.05f);
                ImGui::DragFloat3("Direction", &light.direction.x, 0.02f);
                ImGui::ColorEdit3("Color", &light.color.x);
                ImGui::SliderFloat("Intensity", &light.intensity, 0, 100, "%.2f",
                                   ImGuiSliderFlags_AlwaysClamp);
                ImGui::SliderFloat("Inner angle", &light.innerAngle, 0, light.outerAngle, "%.1f deg",
                                   ImGuiSliderFlags_AlwaysClamp);
                ImGui::SliderFloat("Outer angle", &light.outerAngle, light.innerAngle, 85, "%.1f deg",
                                   ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::Button("Remove spot")) {
                    spotLights.erase(spotLights.begin() + static_cast<std::ptrdiff_t>(i));
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }
}
} // namespace

namespace {
void createImages() {
    const std::array<const char*, 6> paths{"assets/brick.png",
                                           "assets/tiles.png",
                                           "assets/circuit.png",
                                           "assets/circuit_specular.png",
                                           "assets/circuit_emissive.png",
                                           "assets/black.png"};
    for (size_t i = 0; i < paths.size(); ++i) {
        textures[i] = graphics::loadTexture(paths[i], i < 3 || i == 4);
    }
    bool found = false;
    for (auto format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(graphics::internal::context.physical_device, format, &properties);
        const auto required =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((properties.optimalTilingFeatures & required) == required) {
            shadowFormat = format;
            found = true;
            break;
        }
    }
    if (!found) {
        throw std::runtime_error("No sampled depth format");
    }
    const auto usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    sunDepth = graphics::createImage(shadowSize, shadowSize, shadowFormat, usage, VK_IMAGE_ASPECT_DEPTH_BIT);
    spotDepth = graphics::createImage(shadowSize, shadowSize, shadowFormat, usage, VK_IMAGE_ASPECT_DEPTH_BIT);
    textureSampler = graphics::createSampler();
    shadowSampler = graphics::createSampler(true);
}

glm::mat4 lightView(glm::vec3 eye, glm::vec3 direction) {
    const auto up = std::abs(direction.y) > 0.95f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    return glm::lookAt(eye, eye + direction, up);
}

std::array<glm::mat4, 2> shadowMatrices() {
    const auto direction = normalized(directionalDirection);
    auto sunProjection = glm::ortho(-shadowExtent, shadowExtent, -shadowExtent, shadowExtent, 0.1f, 60.0f);
    sunProjection[1][1] *= -1;
    const auto sun = sunProjection * lightView(-direction * 20.0f, direction);
    if (spotLights.empty()) {
        return {sun, sun};
    }
    const auto& spot = spotLights[0];
    auto projection =
        glm::perspective(glm::radians(std::clamp(spot.outerAngle * 2, 0.5f, 170.0f)), 1.0f, 0.1f, 60.0f);
    projection[1][1] *= -1;
    return {sun, projection * lightView(spot.position, normalized(spot.direction))};
}

void bindModel(VkCommandBuffer command, size_t index, size_t material) {
    const uint32_t offset = static_cast<uint32_t>(modelStride * index);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 1, 1,
                            &materials[material].set, 1, &offset);
}

void bindMesh(VkCommandBuffer command, size_t index) {
    const auto& vertex = index == objectCount - 1 ? planeVertices : vertices;
    const auto& element = index == objectCount - 1 ? planeIndices : indices;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command, 0, 1, &vertex.handle, &offset);
    vkCmdBindIndexBuffer(command, element.handle, 0, VK_INDEX_TYPE_UINT32);
}

void recordShadow(VkCommandBuffer command, graphics::Image& depth, const glm::mat4& matrix) {
    const bool first = depth.layout == VK_IMAGE_LAYOUT_UNDEFINED;
    graphics::imageBarrier(
        command, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        first ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        first ? VkAccessFlags{0} : VkAccessFlags{VK_ACCESS_SHADER_READ_BIT},
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    const VkRenderingAttachmentInfo attachment{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                               .imageView = depth.view,
                                               .imageLayout =
                                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                                               .clearValue = {.depthStencil = {1, 0}}};
    const VkRenderingInfo rendering{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                    .renderArea = {.extent = {shadowSize, shadowSize}},
                                    .layerCount = 1,
                                    .pDepthAttachment = &attachment};
    vkCmdBeginRendering(command, &rendering);
    const VkViewport viewport{0, 0, float(shadowSize), float(shadowSize), 0, 1};
    const VkRect2D scissor{.extent = {shadowSize, shadowSize}};
    vkCmdSetViewport(command, 0, 1, &viewport);
    vkCmdSetScissor(command, 0, 1, &scissor);
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    vkCmdSetDepthBias(command, depthBias, 0, slopeBias);
    vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(matrix), &matrix);
    for (size_t i = 0; i < objectCount; ++i) {
        bindMesh(command, i);
        bindModel(command, i, static_cast<size_t>(objects[i].material));
        vkCmdDrawIndexed(command, i == objectCount - 1 ? planeIndexCount : indexCount, 1, 0, 0, 0);
    }
    vkCmdEndRendering(command);
    graphics::imageBarrier(command, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}
} // namespace

bool initialize() {
    try {
        for (size_t i = 0; i < objectCount - 1; ++i) {
            objects[i].material = static_cast<int>(i % materialCount);
            objects[i].position.x = (static_cast<float>(i) - 1) * 2.8f;
            objects[i].rotation = {35, static_cast<float>(i) * 25, 15};
            objects[i].phase = static_cast<float>(i) * 2.1f;
        }
        objects[objectCount - 1].position = {0, -1.6f, 0};
        objects[objectCount - 1].rotation = {};
        objects[objectCount - 1].scale = {8, 1, 6};
        objects[objectCount - 1].material = 1;
        objects[1].samplingEffect = true;
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        createImages();
        createDescriptors();
        createPipelines();
        uploadMesh(geometry::makeTorus(1.2f, 0.4f, 64, 24), vertices, indices, indexCount);
        uploadMesh(geometry::makeCube(), cubeVertices, cubeIndices, cubeIndexCount);
        uploadMesh(geometry::makePlane(), planeVertices, planeIndices, planeIndexCount);
        return true;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    const auto device = graphics::internal::context.device;
    vkDeviceWaitIdle(device);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipeline(device, markerPipeline, nullptr);
    vkDestroyPipeline(device, linePipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyPipeline(device, shadowPipeline, nullptr);
    vkDestroySampler(device, textureSampler, nullptr);
    vkDestroySampler(device, shadowSampler, nullptr);
    for (auto& texture : textures) {
        graphics::destroyImage(texture);
    }
    graphics::destroyImage(sunDepth);
    graphics::destroyImage(spotDepth);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, sceneLayout, nullptr);
    vkDestroyDescriptorSetLayout(device, modelLayout, nullptr);
    for (auto* buffer :
         {&vertices, &indices, &cubeVertices, &cubeIndices, &sceneBuffer, &pointBuffer, &spotBuffer,
          &lineBuffer, &lineStaging, &planeVertices, &planeIndices, &modelBuffer}) {
        graphics::destroyBuffer(*buffer);
    }
}

void update(double time) {
    const double dt = previousTime < 0 ? 0 : std::clamp(time - previousTime, 0.0, 0.1);
    previousTime = time;
    samplingTime += static_cast<float>(dt);
    ImGui::SetNextWindowPos({14, 14}, ImGuiCond_Always);
    ImGui::SetNextWindowSize({330, std::max(ImGui::GetIO().DisplaySize.y - 28, 120.0f)}, ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(1);
    ImGui::Begin("Labs 3-4: Textures and Shadows", nullptr,
                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse);
    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Eye position", &cameraPosition.x, 0.05f);
        ImGui::SliderFloat("Yaw", &cameraYaw, -180, 180, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Pitch", &cameraPitch, -89, 89, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Roll", &cameraRoll, -180, 180, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Checkbox("Perspective", &perspective);
        if (perspective) {
            ImGui::SliderFloat("FOV", &fov, 20, 100, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        } else {
            ImGui::SliderFloat("Ortho size", &orthoSize, 1, 15, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        }
    }
    lightControls();
    ImGui::Checkbox("Show light sources", &showLights);
    if (ImGui::CollapsingHeader("Shadows")) {
        ImGui::Checkbox("Enable shadows", &shadowsEnabled);
        ImGui::Checkbox("Spotlight shadow", &spotShadows);
        ImGui::TextUnformatted("First spotlight casts shadow");
        ImGui::SliderFloat("Sun coverage", &shadowExtent, 4, 20, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Depth bias", &depthBias, 0, 5, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Slope bias", &slopeBias, 0, 5, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Model and material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderInt("Object", &selected, 0, static_cast<int>(objectCount) - 1, "%d",
                         ImGuiSliderFlags_AlwaysClamp);
        auto& object = objects[static_cast<size_t>(selected)];
        ImGui::DragFloat3("Position", &object.position.x, 0.02f);
        ImGui::DragFloat3("Rotation", &object.rotation.x, 0.5f);
        ImGui::DragFloat3("Scale", &object.scale.x, 0.01f, 0.1f, 3, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        const char* names[]{materials[0].name, materials[1].name, materials[2].name};
        ImGui::Combo("Texture", &object.material, names, static_cast<int>(materialCount));
        ImGui::ColorEdit3("Albedo tint", &object.albedo.x);
        ImGui::Checkbox("Animated sampling", &object.samplingEffect);
        ImGui::SliderFloat("Sampling strength", &object.samplingStrength, 0, 1, "%.2f",
                           ImGuiSliderFlags_AlwaysClamp);
        ImGui::ColorEdit3("Specular", &object.specular.x);
        ImGui::SliderFloat("Shininess", &object.shininess, 1, 256, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (selected < static_cast<int>(objectCount) - 1 && ImGui::CollapsingHeader("Animation")) {
        auto& object = objects[static_cast<size_t>(selected)];
        ImGui::Checkbox("Animate object", &object.animated);
        if (ImGui::Button(paused ? "Play all" : "Pause all")) {
            paused = !paused;
        }
        ImGui::SliderFloat("Speed", &object.speed, 0, 3);
        ImGui::SliderFloat("Orbit radius", &object.radius, 0, 3);
        ImGui::SliderFloat("Orbit height", &object.height, 0, 2);
    }
    ImGui::End();
    if (!paused) {
        for (size_t i = 0; i < objectCount - 1; ++i) {
            auto& object = objects[i];
            if (object.animated) {
                object.elapsed += dt * object.speed;
            }
        }
    }
}

void render(const graphics::internal::FrameData& frame) {
    // The frame fence has completed before any host writes or resource replacement.
    std::vector<PointUniform> pointData;
    std::vector<SpotUniform> spotData;
    std::vector<geometry::Vertex> lines;
    for (const auto& light : pointLights) {
        pointData.push_back({glm::vec4(light.position, 1), glm::vec4(light.color, light.intensity)});
    }
    for (const auto& light : spotLights) {
        spotData.push_back(
            {glm::vec4(light.position, 1),
             glm::vec4(normalized(light.direction), 0),
             glm::vec4(light.color, light.intensity),
             {std::cos(glm::radians(light.innerAngle)), std::cos(glm::radians(light.outerAngle)), 0, 0}});
        if (showLights) {
            appendCone(lines, light);
        }
    }
    if (ensureBuffer(pointBuffer, pointCapacity, std::max(pointData.size(), size_t(1)) * sizeof(PointUniform),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
        bindBuffer(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pointBuffer, pointCapacity);
    }
    if (ensureBuffer(spotBuffer, spotCapacity, std::max(spotData.size(), size_t(1)) * sizeof(SpotUniform),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
        bindBuffer(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spotBuffer, spotCapacity);
    }
    if (!pointData.empty()) {
        graphics::writeBuffer(pointBuffer, pointData.data(), pointData.size() * sizeof(PointUniform));
    }
    if (!spotData.empty()) {
        graphics::writeBuffer(spotBuffer, spotData.data(), spotData.size() * sizeof(SpotUniform));
    }
    const VkDeviceSize lineBytes = lines.size() * sizeof(geometry::Vertex);
    if (lineBytes) {
        ensureBuffer(lineStaging, lineStagingCapacity, lineBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        ensureBuffer(lineBuffer, lineCapacity, lineBytes,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true);
        graphics::writeBuffer(lineStaging, lines.data(), lineBytes);
    }
    const size_t records = objectCount + (showLights ? pointData.size() + spotData.size() : 0) + 1;
    if (ensureBuffer(modelBuffer, modelCapacity, modelStride * records, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) {
        bindModelBuffer();
    }
    const auto& context = graphics::internal::context;
    const float width = static_cast<float>(context.swapchain_extent.width),
                height = static_cast<float>(context.swapchain_extent.height);
    const float panel = std::min(358.0f * ImGui::GetIO().DisplayFramebufferScale.x, width * 0.7f);
    const float sceneWidth = std::max(width - panel, 1.0f);
    const auto vp = viewProjection(sceneWidth / height);
    const auto lightMatrices = shadowMatrices();
    const SceneUniform scene{
        vp,
        glm::vec4(cameraPosition, 1),
        glm::vec4(ambientColor, ambientIntensity),
        glm::vec4(normalized(directionalDirection), 0),
        glm::vec4(directionalColor, directionalIntensity),
        {static_cast<uint32_t>(pointData.size()), static_cast<uint32_t>(spotData.size()), 0, 0},
        lightMatrices[0],
        lightMatrices[1],
        {shadowsEnabled ? 1.0f : 0.0f, spotShadows ? 1.0f : 0.0f, 0, 0}};
    graphics::writeBuffer(sceneBuffer, &scene, sizeof(scene));
    const auto writeModel = [&](size_t index, const glm::mat4& model, glm::vec3 albedo, glm::vec3 specular,
                                float shininess) {
        const ModelUniform data{model,
                                glm::transpose(glm::inverse(model)),
                                glm::vec4(albedo, 1),
                                glm::vec4(specular, 1),
                                {shininess, 0, 0, 0}};
        graphics::writeBuffer(modelBuffer, &data, sizeof(data), modelStride * index);
    };
    for (size_t i = 0; i < objectCount; ++i) {
        writeModel(i, modelMatrix(objects[i]), objects[i].albedo, objects[i].specular, objects[i].shininess);
    }
    size_t markerIndex = objectCount;
    const auto markerModel = [](glm::vec3 position) {
        return glm::scale(glm::translate(glm::mat4(1), position), glm::vec3(0.1f));
    };
    if (showLights) {
        for (const auto& light : pointLights) {
            writeModel(markerIndex++, markerModel(light.position), light.color, glm::vec3(0), 1);
        }
        for (const auto& light : spotLights) {
            writeModel(markerIndex++, markerModel(light.position), light.color, glm::vec3(0), 1);
        }
        writeModel(markerIndex, glm::mat4(1), glm::vec3(1), glm::vec3(0), 1);
    }
    graphics::check(vkResetCommandBuffer(frame.command_buffer, 0), "Reset commands");
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    graphics::check(vkBeginCommandBuffer(frame.command_buffer, &begin), "Begin commands");
    if (lineBytes) {
        const VkBufferCopy copy{0, 0, lineBytes};
        vkCmdCopyBuffer(frame.command_buffer, lineStaging.handle, lineBuffer.handle, 1, &copy);
        const VkBufferMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                            .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .buffer = lineBuffer.handle,
                                            .size = lineBytes};
        vkCmdPipelineBarrier(frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }
    vkCmdBindDescriptorSets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1,
                            &sceneSet, 0, nullptr);
    recordShadow(frame.command_buffer, sunDepth, lightMatrices[0]);
    recordShadow(frame.command_buffer, spotDepth, lightMatrices[1]);
    const VkClearValue clear[]{{.color = {{0.018f, 0.025f, 0.04f, 1}}}, {.depthStencil = {1, 0}}};
    const VkRenderPassBeginInfo pass{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                     .renderPass = context.render_pass,
                                     .framebuffer = frame.framebuffer,
                                     .renderArea = {.extent = context.swapchain_extent},
                                     .clearValueCount = 2,
                                     .pClearValues = clear};
    vkCmdBeginRenderPass(frame.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{panel, 0, sceneWidth, height, 0, 1};
    const VkRect2D scissor{.extent = context.swapchain_extent};
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    for (size_t i = 0; i < objectCount; ++i) {
        bindMesh(frame.command_buffer, i);
        bindModel(frame.command_buffer, i, static_cast<size_t>(objects[i].material));
        const SamplingConstants sampling{objects[i].samplingEffect ? 1u : 0u, samplingTime,
                                         objects[i].samplingStrength, 0};
        vkCmdPushConstants(frame.command_buffer, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 64,
                           sizeof(sampling), &sampling);
        vkCmdDrawIndexed(frame.command_buffer, i == objectCount - 1 ? planeIndexCount : indexCount, 1, 0, 0,
                         0);
    }
    if (showLights) {
        vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline);
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(frame.command_buffer, 0, 1, &cubeVertices.handle, &offset);
        vkCmdBindIndexBuffer(frame.command_buffer, cubeIndices.handle, 0, VK_INDEX_TYPE_UINT32);
        for (size_t i = objectCount; i < markerIndex; ++i) {
            bindModel(frame.command_buffer, i, 0);
            vkCmdDrawIndexed(frame.command_buffer, cubeIndexCount, 1, 0, 0, 0);
        }
        if (lineBytes) {
            vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, linePipeline);
            vkCmdBindVertexBuffers(frame.command_buffer, 0, 1, &lineBuffer.handle, &offset);
            bindModel(frame.command_buffer, markerIndex, 0);
            vkCmdDraw(frame.command_buffer, static_cast<uint32_t>(lines.size()), 1, 0, 0);
        }
    }
    vkCmdEndRenderPass(frame.command_buffer);
    graphics::check(vkEndCommandBuffer(frame.command_buffer), "End commands");
}
} // namespace application

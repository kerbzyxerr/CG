#include "application.hpp"
#include "geometry.hpp"
#include "graphics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>
#include <iostream>
#include <exception>

namespace application {
namespace {
constexpr size_t maxObjects = 3;
struct Object {
    glm::vec3 position{};
    glm::vec3 rotation{35, 0, 15};
    glm::vec3 scale{1};
    glm::vec3 color{1};
    bool animated = true;
    float speed = 0.7f;
    float radius = 1.0f;
    float height = 0.5f;
    float phase = 0;
    double elapsed = 0;
};
struct alignas(16) Uniform {
    glm::mat4 mvp;
    glm::vec4 tint;
};
static_assert(sizeof(Uniform) == 80);
std::array<Object, maxObjects> objects;
std::array<graphics::Buffer, maxObjects> uniforms;
std::array<VkDescriptorSet, maxObjects> descriptorSets{};
graphics::Buffer vertices, indices;
VkDescriptorSetLayout descriptorLayout{};
VkDescriptorPool descriptorPool{};
VkPipelineLayout pipelineLayout{};
VkPipeline pipeline{};
uint32_t indexCount = 0;
constexpr float majorRadius = 1.2f, minorRadius = 0.4f;
constexpr int rings = 64, sides = 24;
int selected = 0;
bool perspective = true, paused = false;
constexpr float fov = 45, orthoHeight = 4.0f, distance = 11.0f;
constexpr float yaw = 20, pitch = 24;
double previousTime = -1;

void initializeObjects() {
    for (size_t i = 0; i < maxObjects; ++i) {
        objects[i] = {};
        objects[i].position.x = (static_cast<float>(i) - 1) * 3.5f;
        objects[i].rotation = {35, static_cast<float>(i) * 25, 15};
        objects[i].phase = static_cast<float>(i) * 2.1f;
    }
    objects[0].color = {1.0f, 0.75f, 0.45f};
    objects[1].color = {0.5f, 1.0f, 0.8f};
    objects[2].color = {0.7f, 0.65f, 1.0f};
}

void createMesh() {
    const auto mesh = geometry::makeTorus(majorRadius, minorRadius, static_cast<uint32_t>(rings),
                                          static_cast<uint32_t>(sides));
    graphics::Buffer nextVertices{}, nextIndices{};
    try {
        nextVertices = graphics::createBuffer(mesh.vertices.size() * sizeof(geometry::Vertex),
                                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        nextIndices =
            graphics::createBuffer(mesh.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        graphics::writeBuffer(nextVertices, mesh.vertices.data(),
                              mesh.vertices.size() * sizeof(geometry::Vertex));
        graphics::writeBuffer(nextIndices, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
    } catch (...) {
        graphics::destroyBuffer(nextVertices);
        graphics::destroyBuffer(nextIndices);
        throw;
    }
    graphics::destroyBuffer(vertices);
    graphics::destroyBuffer(indices);
    vertices = nextVertices;
    indices = nextIndices;
    indexCount = static_cast<uint32_t>(mesh.indices.size());
}

void createDescriptors() {
    const auto device = graphics::internal::context.device;
    const VkDescriptorSetLayoutBinding binding{.binding = 0,
                                               .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                               .descriptorCount = 1,
                                               .stageFlags = VK_SHADER_STAGE_VERTEX_BIT};
    const VkDescriptorSetLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                 .bindingCount = 1,
                                                 .pBindings = &binding};
    graphics::check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &descriptorLayout),
                    "Descriptor layout");
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, maxObjects};
    const VkDescriptorPoolCreateInfo pool{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                          .maxSets = maxObjects,
                                          .poolSizeCount = 1,
                                          .pPoolSizes = &size};
    graphics::check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool), "Descriptor pool");
    std::array<VkDescriptorSetLayout, maxObjects> layouts;
    layouts.fill(descriptorLayout);
    const VkDescriptorSetAllocateInfo allocate{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                               .descriptorPool = descriptorPool,
                                               .descriptorSetCount = maxObjects,
                                               .pSetLayouts = layouts.data()};
    graphics::check(vkAllocateDescriptorSets(device, &allocate, descriptorSets.data()), "Descriptor sets");
    for (size_t i = 0; i < maxObjects; ++i) {
        uniforms[i] = graphics::createBuffer(sizeof(Uniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        const VkDescriptorBufferInfo buffer{uniforms[i].handle, 0, sizeof(Uniform)};
        const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         .dstSet = descriptorSets[i],
                                         .dstBinding = 0,
                                         .descriptorCount = 1,
                                         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                         .pBufferInfo = &buffer};
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    }
}

void createPipeline() {
    const auto &context = graphics::internal::context;
    const VkPipelineLayoutCreateInfo layout{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                            .setLayoutCount = 1,
                                            .pSetLayouts = &descriptorLayout};
    graphics::check(vkCreatePipelineLayout(context.device, &layout, nullptr, &pipelineLayout),
                    "Pipeline layout");
    VkShaderModule vertex{}, fragment{};
    try {
        vertex = graphics::loadShader("shaders/torus.vert.spv");
        fragment = graphics::loadShader("shaders/torus.frag.spv");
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
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, color)}};
        const VkPipelineVertexInputStateCreateInfo input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = 2,
            .pVertexAttributeDescriptions = attributes};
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
            .lineWidth = 1};
        const VkPipelineMultisampleStateCreateInfo sampling{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
        const VkPipelineDepthStencilStateCreateInfo depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS};
        const VkPipelineColorBlendAttachmentState attachment{
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                              VK_COLOR_COMPONENT_A_BIT};
        const VkPipelineColorBlendStateCreateInfo blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &attachment};
        const VkDynamicState dynamicStates[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        const VkPipelineDynamicStateCreateInfo dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dynamicStates};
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
                                                .layout = pipelineLayout,
                                                .renderPass = context.render_pass};
        graphics::check(
            vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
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
}

glm::mat4 modelMatrix(const Object &object) {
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
} // namespace

bool initialize() {
    try {
        initializeObjects();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        createDescriptors();
        createPipeline();
        createMesh();
        return true;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    const auto device = graphics::internal::context.device;
    vkDeviceWaitIdle(device);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
    for (auto &buffer : uniforms) {
        graphics::destroyBuffer(buffer);
    }
    graphics::destroyBuffer(vertices);
    graphics::destroyBuffer(indices);
}

void update(double time) {
    const double dt = previousTime < 0 ? 0 : std::clamp(time - previousTime, 0.0, 0.1);
    previousTime = time;
    ImGui::SetNextWindowPos({14, 14}, ImGuiCond_Always);
    ImGui::SetNextWindowSize({320, std::max(ImGui::GetIO().DisplaySize.y - 28, 120.0f)}, ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(1);
    ImGui::Begin("Lab 1 | Variant 7: Torus", nullptr,
                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse);
    ImGui::Checkbox("Perspective", &perspective);
    ImGui::SliderInt("Object", &selected, 0, static_cast<int>(maxObjects) - 1);
    auto &object = objects[static_cast<size_t>(selected)];
    if (ImGui::CollapsingHeader("Transform and color", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Position", &object.position.x, 0.02f, -12, 12);
        ImGui::DragFloat3("Rotation", &object.rotation.x, 0.5f, -360, 360);
        ImGui::DragFloat3("Scale", &object.scale.x, 0.01f, 0.1f, 3);
        ImGui::ColorEdit3("Tint", &object.color.x);
    }
    if (ImGui::CollapsingHeader("Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Animate object", &object.animated);
        if (ImGui::Button(paused ? "Play all" : "Pause all")) {
            paused = !paused;
        }
        ImGui::SliderFloat("Speed", &object.speed, 0, 3, "%.2f rad/s");
        ImGui::SliderFloat("Orbit radius", &object.radius, 0, 3);
        ImGui::SliderFloat("Orbit height", &object.height, 0, 2);
    }
    ImGui::End();
    if (!paused) {
        for (int i = 0; i < static_cast<int>(maxObjects); ++i) {
            if (objects[i].animated) {
                objects[i].elapsed += dt * objects[i].speed;
            }
        }
    }
}

void render(const graphics::internal::FrameData &frame) {
    // prepare() has waited for the previous frame's fence. Host writes are safe here.
    const auto &context = graphics::internal::context;
    const float width = static_cast<float>(context.swapchain_extent.width);
    const float height = static_cast<float>(context.swapchain_extent.height);
    const float panel = std::min(348.0f * ImGui::GetIO().DisplayFramebufferScale.x, width * 0.7f);
    const float sceneWidth = std::max(width - panel, 1.0f);
    const float aspect = sceneWidth / height;
    const float azimuth = glm::radians(yaw), elevation = glm::radians(pitch);
    const float fit = std::max(1.0f, 1.5f / aspect);
    const glm::vec3 eye = distance * fit *
                          glm::vec3(std::cos(elevation) * std::sin(azimuth), std::sin(elevation),
                                    std::cos(elevation) * std::cos(azimuth));
    const auto view = glm::lookAt(eye, glm::vec3(0), glm::vec3(0, 1, 0));
    auto projection = perspective ? glm::perspective(glm::radians(fov), aspect, 0.1f, 100.0f)
                                  : glm::ortho(-orthoHeight * fit * aspect, orthoHeight * fit * aspect,
                                               -orthoHeight * fit, orthoHeight * fit, 0.1f, 100.0f);
    projection[1][1] *= -1; // Vulkan framebuffer Y points down; depth is [0, 1].
    for (int i = 0; i < static_cast<int>(maxObjects); ++i) {
        const Uniform data{projection * view * modelMatrix(objects[i]), glm::vec4(objects[i].color, 1)};
        graphics::writeBuffer(uniforms[i], &data, sizeof(data));
    }
    graphics::check(vkResetCommandBuffer(frame.command_buffer, 0), "Reset command buffer");
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    graphics::check(vkBeginCommandBuffer(frame.command_buffer, &begin), "Begin command buffer");
    const VkClearValue clear[]{{.color = {{0.025f, 0.035f, 0.055f, 1}}}, {.depthStencil = {1, 0}}};
    const VkRenderPassBeginInfo pass{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                     .renderPass = context.render_pass,
                                     .framebuffer = frame.framebuffer,
                                     .renderArea = {.extent = context.swapchain_extent},
                                     .clearValueCount = 2,
                                     .pClearValues = clear};
    vkCmdBeginRenderPass(frame.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{panel, 0, sceneWidth, height, 0, 1};
    const VkRect2D scissor{.offset = {0, 0}, .extent = context.swapchain_extent};
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(frame.command_buffer, 0, 1, &vertices.handle, &offset);
    vkCmdBindIndexBuffer(frame.command_buffer, indices.handle, 0, VK_INDEX_TYPE_UINT32);
    for (int i = 0; i < static_cast<int>(maxObjects); ++i) {
        vkCmdBindDescriptorSets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1,
                                &descriptorSets[i], 0, nullptr);
        vkCmdDrawIndexed(frame.command_buffer, indexCount, 1, 0, 0, 0);
    }
    vkCmdEndRenderPass(frame.command_buffer);
    graphics::check(vkEndCommandBuffer(frame.command_buffer), "End command buffer");
}
} // namespace application

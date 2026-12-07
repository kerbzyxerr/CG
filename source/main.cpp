#include <cstdint>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <backends/imgui_impl_glfw.h>
#include <imgui.h>

#include "application.hpp"
#include "graphics_internal.hpp"

namespace {
constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "CG Labs 3 and 4 - Textures and Shadows";

GLFWwindow *glfw_window;

} // namespace

int main() {
    int status = EXIT_SUCCESS;

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

    glfw_window =
        glfwCreateWindow(default_window_width, default_window_height, default_window_title, nullptr, nullptr);
    if (glfw_window == nullptr) {
        status = EXIT_FAILURE;
        goto err_null_window;
    }

    glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow *, int width, int height) {
        if (width == 0 || height == 0) {
            return;
        }

        graphics::internal::resize(width, height);
    });

    if (ImGui::CreateContext() == nullptr) {
        std::cerr << "Failed to create ImGUI context\n";
        status = EXIT_FAILURE;
        goto err_imgui_init;
    }

    if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
        std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
        status = EXIT_FAILURE;
        goto err_imgui_glfw_init;
    }

    if (!graphics::internal::initialize(glfw_window)) {
        std::cerr << "Failed to initialize graphics\n";
        status = EXIT_FAILURE;
        goto err_graphics_init;
    }

    if (!application::initialize()) {
        std::cerr << "Failed to initialize application\n";
        status = EXIT_FAILURE;
        goto err_application_init;
    }

    while (!glfwWindowShouldClose(glfw_window)) {
        const double time = glfwGetTime();

        glfwPollEvents();
        int width = 0, height = 0;
        glfwGetFramebufferSize(glfw_window, &width, &height);
        if (width == 0 || height == 0) {
            glfwWaitEvents();
            continue;
        }
        ImGui_ImplGlfw_NewFrame();

        ImGui::NewFrame();
        application::update(time);
        ImGui::Render();

        graphics::internal::FrameData fd = graphics::internal::prepare();
        try {
            if (!fd.command_buffer) {
                throw std::runtime_error("Frame acquisition failed");
            }
            application::render(fd);
            graphics::internal::submitAndPresent();
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            status = EXIT_FAILURE;
            break;
        }
    }

    application::shutdown();
err_application_init:
    graphics::internal::shutdown();
err_graphics_init:
    ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
    ImGui::DestroyContext();
err_imgui_init:
    glfwDestroyWindow(glfw_window);
err_null_window:
    glfwTerminate();

    return status;
}
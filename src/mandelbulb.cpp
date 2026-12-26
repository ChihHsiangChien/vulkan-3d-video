#include "vk_common.hpp"

struct Push {
    Vec4 resTimePower;
    Vec4 camPos;
    Vec4 camTarget;
};

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "01_raymarched_mandelbulb.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(false);

        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule vertMod = createShaderModule(ctx.device, shaderDir + "/fullscreen.vert.spv");
        VkShaderModule fragMod = createShaderModule(ctx.device, shaderDir + "/mandelbulb.frag.spv");

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertMod, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragMod, "main", nullptr};

        VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vis;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb;
        gpci.layout = layout;
        gpci.renderPass = ctx.renderPass;

        VkPipeline pipeline;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline));

        constexpr uint32_t TOTAL_FRAMES = 360; // 6 seconds @ 60fps
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float t = static_cast<float>(f) / FPS;
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;

            float camR = 2.45f - 0.55f * std::sin(phase * 0.5f);
            float power = 6.0f + 2.5f * std::sin(phase);
            Push pc{};
            pc.resTimePower = {static_cast<float>(WIDTH), static_cast<float>(HEIGHT), t, power};
            pc.camPos = {camR * std::cos(phase), 0.75f * std::sin(phase * 2.0f), camR * std::sin(phase), 0.0f};
            pc.camTarget = {0.0f, 0.0f, 0.0f, 0.0f};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clr{};
            clr.color = {{0, 0, 0, 1}};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 1, &clr};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pc);
            vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cmd);

            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyShaderModule(ctx.device, vertMod, nullptr);
        vkDestroyShaderModule(ctx.device, fragMod, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

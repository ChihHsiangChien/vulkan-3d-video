#include "vk_common.hpp"

struct GridVertex {
    float x, z, u, v;
};

struct SkyPush {
    Mat4 invViewProj;
    Vec4 camPosTime;
};

struct OceanPush {
    Mat4 viewProj;
    Vec4 camPosTime;
};

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "02_cyber_ocean_sun.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        // Build high-res 220x220 ocean/mountain grid
        constexpr int NX = 220, NZ = 220;
        std::vector<GridVertex> verts;
        std::vector<uint32_t> inds;
        verts.reserve((NX + 1) * (NZ + 1));
        for (int iz = 0; iz <= NZ; ++iz) {
            float vz = static_cast<float>(iz) / NZ;
            float z = -55.0f + vz * 62.0f; // from -55 (horizon) to +7 (behind cam)
            for (int ix = 0; ix <= NX; ++ix) {
                float ux = static_cast<float>(ix) / NX;
                float x = -32.0f + ux * 64.0f;
                verts.push_back({x, z, ux, vz});
            }
        }
        for (int iz = 0; iz < NZ; ++iz) {
            for (int ix = 0; ix < NX; ++ix) {
                uint32_t a = iz * (NX + 1) + ix;
                uint32_t b = a + 1;
                uint32_t c = a + (NX + 1);
                uint32_t d = c + 1;
                inds.insert(inds.end(), {a, c, b, b, c, d});
            }
        }

        VkBuffer vb, ib;
        VkDeviceMemory vbMem, ibMem;
        VkDeviceSize vbSz = verts.size() * sizeof(GridVertex);
        VkDeviceSize ibSz = inds.size() * sizeof(uint32_t);
        createBuffer(ctx.device, ctx.physDev, vbSz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vb, vbMem);
        createBuffer(ctx.device, ctx.physDev, ibSz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ib, ibMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, vbMem, 0, vbSz, 0, &ptr); std::memcpy(ptr, verts.data(), vbSz); vkUnmapMemory(ctx.device, vbMem);
        vkMapMemory(ctx.device, ibMem, 0, ibSz, 0, &ptr); std::memcpy(ptr, inds.data(), ibSz); vkUnmapMemory(ctx.device, ibMem);

        // Shared pipeline layout (80 bytes push constant)
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(OceanPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule fullVert = createShaderModule(ctx.device, shaderDir + "/fullscreen.vert.spv");
        VkShaderModule skyFrag = createShaderModule(ctx.device, shaderDir + "/sky.frag.spv");
        VkShaderModule oceanVert = createShaderModule(ctx.device, shaderDir + "/ocean.vert.spv");
        VkShaderModule oceanFrag = createShaderModule(ctx.device, shaderDir + "/ocean.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

        // Sky Pipeline (no vertex input, no depth write)
        VkPipeline skyPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, fullVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, skyFrag, "main", nullptr}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_FALSE; ds.depthWriteEnable = VK_FALSE;

            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &skyPipe));
        }

        // Ocean Pipeline
        VkPipeline oceanPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, oceanVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, oceanFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(GridVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[2]{
                {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
                {1, 0, VK_FORMAT_R32G32_SFLOAT, 8}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 2, via};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &oceanPipe));
        }

        constexpr uint32_t TOTAL_FRAMES = 360;
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float t = static_cast<float>(f) / FPS;
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;

            Vec3 camPos{1.2f * std::sin(phase), 2.35f + 0.35f * std::cos(phase * 2.0f), 4.5f};
            Vec3 camTarget{0.4f * std::sin(phase * 0.5f), 1.35f, -20.0f};
            Mat4 vpMat = perspectiveVK(55.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 120.0f) *
                         lookAt(camPos, camTarget, {0, 1, 0});

            SkyPush sp{invertMat4(vpMat), {camPos.x, camPos.y, camPos.z, t}};
            OceanPush op{vpMat, {camPos.x, camPos.y, camPos.z, t}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.02f, 0.01f, 0.08f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyPipe);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPush), &sp);
            vkCmdDraw(ctx.cmd, 3, 1, 0, 0);

            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, oceanPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(ctx.cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(OceanPush), &op);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(inds.size()), 1, 0, 0, 0);

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyBuffer(ctx.device, vb, nullptr); vkFreeMemory(ctx.device, vbMem, nullptr);
        vkDestroyBuffer(ctx.device, ib, nullptr); vkFreeMemory(ctx.device, ibMem, nullptr);
        vkDestroyPipeline(ctx.device, skyPipe, nullptr);
        vkDestroyPipeline(ctx.device, oceanPipe, nullptr);
        vkDestroyShaderModule(ctx.device, fullVert, nullptr);
        vkDestroyShaderModule(ctx.device, skyFrag, nullptr);
        vkDestroyShaderModule(ctx.device, oceanVert, nullptr);
        vkDestroyShaderModule(ctx.device, oceanFrag, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

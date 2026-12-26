#include "vk_common.hpp"
#include <random>

struct Particle {
    Vec4 posLife;
    Vec4 velSize;
};

struct Push {
    Mat4 viewProj;
    Vec4 timeDtCount;
};

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "03_gpu_particle_galaxy.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(false);

        constexpr uint32_t NUM_PARTICLES = 120000;
        std::vector<Particle> initData(NUM_PARTICLES);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        for (uint32_t i = 0; i < NUM_PARTICLES; ++i) {
            int arm = i % 3;
            float r = 0.25f + std::pow(u01(rng), 0.75f) * 6.5f;
            float angle = (arm * 2.0f * PI / 3.0f) + r * 0.75f + (u01(rng) - 0.5f) * (0.55f + 0.15f * r);
            float y = (u01(rng) - 0.5f) * (0.65f / (0.4f + r * 0.35f));
            Vec3 pos{r * std::cos(angle), y, r * std::sin(angle)};
            float speed = std::sqrt(2.4f / (0.45f + r));
            Vec3 vel{-std::sin(angle) * speed, 0.0f, std::cos(angle) * speed};
            initData[i] = {{pos.x, pos.y, pos.z, u01(rng)}, {vel.x, vel.y, vel.z, 0.6f + u01(rng) * 1.1f}};
        }

        VkBuffer ssbo;
        VkDeviceMemory ssboMem;
        VkDeviceSize ssboSize = NUM_PARTICLES * sizeof(Particle);
        createBuffer(ctx.device, ctx.physDev, ssboSize,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ssbo, ssboMem);
        void* mapped = nullptr;
        vkMapMemory(ctx.device, ssboMem, 0, ssboSize, 0, &mapped);
        std::memcpy(mapped, initData.data(), ssboSize);
        vkUnmapMemory(ctx.device, ssboMem);

        // Descriptor set for compute shader SSBO
        VkDescriptorSetLayoutBinding bind{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &bind};
        VkDescriptorSetLayout dsl;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
        VkDescriptorPool descPool;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descPool));

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool, 1, &dsl};
        VkDescriptorSet descSet;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &descSet));

        VkDescriptorBufferInfo dbi{ssbo, 0, ssboSize};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi, nullptr};
        vkUpdateDescriptorSets(ctx.device, 1, &wds, 0, nullptr);

        // Compute Pipeline
        VkShaderModule compMod = createShaderModule(ctx.device, shaderDir + "/galaxy.comp.spv");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, compMod, "main", nullptr};
        cpci.layout = layout;
        VkPipeline compPipe;
        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &compPipe));

        // Graphics Pipeline (Additive-blended 3D Point Sprites)
        VkShaderModule vertMod = createShaderModule(ctx.device, shaderDir + "/galaxy.vert.spv");
        VkShaderModule fragMod = createShaderModule(ctx.device, shaderDir + "/galaxy.frag.spv");
        VkPipelineShaderStageCreateInfo st[2]{
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertMod, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragMod, "main", nullptr}
        };
        VkVertexInputBindingDescription vib{0, sizeof(Particle), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription via[2]{
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}
        };
        VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 2, via};
        VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_FALSE};
        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE; // Additive glow
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
        VkPipeline gfxPipe;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &gfxPipe));

        constexpr uint32_t TOTAL_FRAMES = 360;
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float t = static_cast<float>(f) / FPS;
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;
            Vec3 camPos{8.5f * std::cos(phase * 0.7f), 4.2f + 2.5f * std::sin(phase), 8.5f * std::sin(phase * 0.7f)};
            Mat4 vpMat = perspectiveVK(52.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 80.0f) *
                         lookAt(camPos, {0, 0, 0}, {0, 1, 0});
            Push pc{vpMat, {t, 1.0f / FPS, static_cast<float>(NUM_PARTICLES), 0.0f}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            // 1. Compute Dispatch: Update 120,000 particles on GPU
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compPipe);
            vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descSet, 0, nullptr);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push), &pc);
            vkCmdDispatch(ctx.cmd, (NUM_PARTICLES + 255) / 256, 1, 1);

            // Memory barrier: Compute write -> Vertex input read
            VkBufferMemoryBarrier bar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
            bar.buffer = ssbo;
            bar.size = ssboSize;
            vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 0, nullptr, 1, &bar, 0, nullptr);

            // 2. Graphics Render: Draw 120,000 additive particles
            VkClearValue clr{};
            clr.color = {{0.006f, 0.008f, 0.020f, 1.0f}};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 1, &clr};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &ssbo, &off);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Push), &pc);
            vkCmdDraw(ctx.cmd, NUM_PARTICLES, 1, 0, 0);
            vkCmdEndRenderPass(ctx.cmd);

            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyPipeline(ctx.device, compPipe, nullptr);
        vkDestroyPipeline(ctx.device, gfxPipe, nullptr);
        vkDestroyShaderModule(ctx.device, compMod, nullptr);
        vkDestroyShaderModule(ctx.device, vertMod, nullptr);
        vkDestroyShaderModule(ctx.device, fragMod, nullptr);
        vkDestroyDescriptorPool(ctx.device, descPool, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyBuffer(ctx.device, ssbo, nullptr);
        vkFreeMemory(ctx.device, ssboMem, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

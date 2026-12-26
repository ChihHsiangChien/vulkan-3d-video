#include "vk_common.hpp"
#include <random>

struct CoralVertex {
    Vec3 pos;
    Vec3 normal;
    Vec4 colorTag; // rgb = color, a = 0 seabed, 1 rigid coral, 2 swaying anemone/polyp
};

struct BubbleVertex {
    Vec4 posSize;
    Vec4 colSeed;
};

struct Push {
    Mat4 viewProj;
    Vec4 camPosPhase;
};

void addTaperedLimb(std::vector<CoralVertex>& verts, std::vector<uint32_t>& inds,
                    const Vec3& a, const Vec3& b, float rA, float rB,
                    const Vec3& col, float tag, int segs = 8) {
    Vec3 dir = b - a;
    float len = std::sqrt(dot(dir, dir));
    if (len < 1e-4f) return;
    Vec3 T = dir * (1.0f / len);
    Vec3 up = std::abs(T.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 B = normalize(cross(T, up));
    Vec3 N = cross(B, T);

    uint32_t base = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float ang = (static_cast<float>(i) / segs) * 2.0f * PI;
        Vec3 n = normalize(N * std::cos(ang) + B * std::sin(ang));
        verts.push_back({a + n * rA, n, {col.x, col.y, col.z, tag}});
        verts.push_back({b + n * rB, n, {col.x, col.y, col.z, tag}});
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t a0 = base + i * 2;
        inds.insert(inds.end(), {a0, a0 + 1, a0 + 2, a0 + 1, a0 + 3, a0 + 2});
    }
}

void addCoralDome(std::vector<CoralVertex>& verts, std::vector<uint32_t>& inds,
                  const Vec3& center, float rad, const Vec3& col, std::mt19937& rng) {
    constexpr int STACKS = 14, SLICES = 24;
    uint32_t base = static_cast<uint32_t>(verts.size());
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    float s = u01(rng) * 10.0f;
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * (PI * 0.55f);
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            float groove = 1.0f + 0.08f * std::sin(n.x * 14.0f + s) * std::cos(n.z * 14.0f);
            verts.push_back({center + n * (rad * groove), n, {col.x, col.y, col.z, 1.0f}});
        }
    }
    int stride = SLICES + 1;
    for (int i = 0; i < STACKS; ++i) {
        for (int j = 0; j < SLICES; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            inds.insert(inds.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "10_coral_reef_bioluminescence.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        std::mt19937 rng(404);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u11(-1.0f, 1.0f);

        std::vector<CoralVertex> cVerts;
        std::vector<uint32_t> cInds;

        // 1. Undulating Seabed Terrain
        constexpr int NX = 90, NZ = 90;
        uint32_t sbBase = static_cast<uint32_t>(cVerts.size());
        auto seabedH = [](float x, float z) {
            return 0.28f * std::sin(x * 0.45f) * std::cos(z * 0.42f) + 0.14f * std::sin(x * 1.1f + z * 0.9f);
        };
        for (int iz = 0; iz <= NZ; ++iz) {
            float z = -14.0f + (static_cast<float>(iz) / NZ) * 28.0f;
            for (int ix = 0; ix <= NX; ++ix) {
                float x = -14.0f + (static_cast<float>(ix) / NX) * 28.0f;
                float h = seabedH(x, z);
                float eps = 0.08f;
                Vec3 n = normalize({h - seabedH(x + eps, z), eps, h - seabedH(x, z + eps)});
                cVerts.push_back({{x, h, z}, n, {0.42f, 0.38f, 0.30f, 0.0f}});
            }
        }
        for (int iz = 0; iz < NZ; ++iz) {
            for (int ix = 0; ix < NX; ++ix) {
                uint32_t a = sbBase + iz * (NX + 1) + ix;
                uint32_t b = a + 1, c = a + (NX + 1), d = c + 1;
                cInds.insert(cInds.end(), {a, c, b, b, c, d});
            }
        }

        // 2. Branching Staghorn Coral Colonies
        auto growStaghorn = [&](auto& self, const Vec3& start, const Vec3& dirIn,
                                float len, float rad, int depth, const Vec3& col) -> void {
            Vec3 cur = start;
            Vec3 dir = normalize(dirIn);
            for (int s = 0; s < 3; ++s) {
                dir = normalize(dir + Vec3{u11(rng) * 0.2f, 0.22f, u11(rng) * 0.2f});
                Vec3 next = cur + dir * (len / 3.0f);
                addTaperedLimb(cVerts, cInds, cur, next, rad, rad * 0.85f, col, 1.0f, 8);
                cur = next;
                rad *= 0.85f;
            }
            if (depth < 2) {
                for (int c = 0; c < 2; ++c) {
                    Vec3 cDir = normalize(dir + Vec3{u11(rng) * 0.65f, 0.35f, u11(rng) * 0.65f});
                    self(self, cur, cDir, len * 0.72f, rad * 0.88f, depth + 1, col);
                }
            }
        };

        Vec3 coralCols[4] = {
            {0.15f, 0.95f, 0.45f}, // GFP Emerald Green
            {0.98f, 0.28f, 0.65f}, // Coral Magenta
            {0.12f, 0.88f, 1.00f}, // Cyan Biofluorescence
            {1.00f, 0.62f, 0.18f}  // Warm Reef Orange
        };

        for (int i = 0; i < 16; ++i) {
            float a = u01(rng) * 2.0f * PI;
            float r = 0.8f + u01(rng) * 5.2f;
            float x = r * std::cos(a), z = r * std::sin(a);
            float y = seabedH(x, z);
            Vec3 col = coralCols[i % 4];
            if (i % 3 == 0) {
                addCoralDome(cVerts, cInds, {x, y - 0.1f, z}, 0.55f + u01(rng) * 0.35f, col, rng);
            } else {
                growStaghorn(growStaghorn, {x, y, z}, {u11(rng) * 0.25f, 1.0f, u11(rng) * 0.25f},
                             0.85f + u01(rng) * 0.45f, 0.11f, 0, col);
            }
        }

        // 3. Swaying Sea Anemones (tag = 2.0)
        for (int a = 0; a < 10; ++a) {
            float ang = u01(rng) * 2.0f * PI;
            float r = 0.5f + u01(rng) * 4.0f;
            float cx = r * std::cos(ang), cz = r * std::sin(ang);
            float cy = seabedH(cx, cz);
            Vec3 col = coralCols[(a + 1) % 4];
            for (int t = 0; t < 14; ++t) {
                float ta = (static_cast<float>(t) / 14.0f) * 2.0f * PI;
                float tr = 0.08f + 0.12f * u01(rng);
                Vec3 baseP{cx + tr * std::cos(ta), cy, cz + tr * std::sin(ta)};
                Vec3 tipP{cx + (tr + 0.35f) * std::cos(ta), cy + 0.75f + u01(rng) * 0.35f, cz + (tr + 0.35f) * std::sin(ta)};
                Vec3 midP = (baseP + tipP) * 0.5f + Vec3{0, 0.15f, 0};
                addTaperedLimb(cVerts, cInds, baseP, midP, 0.045f, 0.032f, col, 2.0f, 6);
                addTaperedLimb(cVerts, cInds, midP, tipP, 0.032f, 0.014f, col, 2.0f, 6);
            }
        }

        VkBuffer cVB, cIB;
        VkDeviceMemory cVBMem, cIBMem;
        createBuffer(ctx.device, ctx.physDev, cVerts.size() * sizeof(CoralVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, cVB, cVBMem);
        createBuffer(ctx.device, ctx.physDev, cInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, cIB, cIBMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, cVBMem, 0, cVerts.size() * sizeof(CoralVertex), 0, &ptr); std::memcpy(ptr, cVerts.data(), cVerts.size() * sizeof(CoralVertex)); vkUnmapMemory(ctx.device, cVBMem);
        vkMapMemory(ctx.device, cIBMem, 0, cInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, cInds.data(), cInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, cIBMem);

        // 4. Rising Oxygen Bubbles & Bioluminescent Plankton
        constexpr uint32_t NUM_BUBBLES = 2800;
        std::vector<BubbleVertex> bVerts(NUM_BUBBLES);
        for (uint32_t i = 0; i < NUM_BUBBLES; ++i) {
            float x = u11(rng) * 8.0f;
            float y = u11(rng) * 4.5f + 1.5f;
            float z = u11(rng) * 8.0f;
            Vec3 c = (i % 3 == 0) ? Vec3{0.2f, 1.0f, 0.65f} : Vec3{0.35f, 0.88f, 1.0f};
            bVerts[i] = {{x, y, z, 0.45f + u01(rng) * 1.1f}, {c.x, c.y, c.z, u01(rng)}};
        }
        VkBuffer bVB; VkDeviceMemory bVBMem;
        createBuffer(ctx.device, ctx.physDev, bVerts.size() * sizeof(BubbleVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, bVB, bVBMem);
        vkMapMemory(ctx.device, bVBMem, 0, bVerts.size() * sizeof(BubbleVertex), 0, &ptr); std::memcpy(ptr, bVerts.data(), bVerts.size() * sizeof(BubbleVertex)); vkUnmapMemory(ctx.device, bVBMem);

        // Pipelines
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule cVertMod = createShaderModule(ctx.device, shaderDir + "/coral.vert.spv");
        VkShaderModule cFragMod = createShaderModule(ctx.device, shaderDir + "/coral.frag.spv");
        VkShaderModule pVertMod = createShaderModule(ctx.device, shaderDir + "/bubble.vert.spv");
        VkShaderModule pFragMod = createShaderModule(ctx.device, shaderDir + "/plankton.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        VkPipeline coralPipe, bubblePipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, cVertMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, cFragMod, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(CoralVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CoralVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CoralVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(CoralVertex, colorTag)}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 3, via};
            VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &coralPipe));
        }
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pVertMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pFragMod, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(BubbleVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[2]{
                {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 2, via};
            VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{};
            cba.blendEnable = VK_TRUE; cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.colorBlendOp = VK_BLEND_OP_ADD; cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.alphaBlendOp = VK_BLEND_OP_ADD; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &bubblePipe));
        }

        constexpr uint32_t TOTAL_FRAMES = 420; // 7 seconds @ 60fps seamless day-night loop
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;
            float night = 0.5f - 0.5f * std::cos(phase);

            Vec3 camPos{6.4f * std::sin(phase), 2.15f + 0.55f * std::cos(phase * 2.0f), 6.4f * std::cos(phase)};
            Mat4 vpMat = perspectiveVK(50.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 50.0f) *
                         lookAt(camPos, {0.0f, 0.85f, 0.0f}, {0, 1, 0});
            Push pc{vpMat, {camPos.x, camPos.y, camPos.z, phase}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.03f*(1-night)+0.006f*night, 0.26f*(1-night)+0.014f*night, 0.38f*(1-night)+0.042f*night, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, coralPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &cVB, &off);
            vkCmdBindIndexBuffer(ctx.cmd, cIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pc);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(cInds.size()), 1, 0, 0, 0);

            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bubblePipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &bVB, &off);
            vkCmdDraw(ctx.cmd, NUM_BUBBLES, 1, 0, 0);

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyBuffer(ctx.device, cVB, nullptr); vkFreeMemory(ctx.device, cVBMem, nullptr);
        vkDestroyBuffer(ctx.device, cIB, nullptr); vkFreeMemory(ctx.device, cIBMem, nullptr);
        vkDestroyBuffer(ctx.device, bVB, nullptr); vkFreeMemory(ctx.device, bVBMem, nullptr);
        vkDestroyPipeline(ctx.device, coralPipe, nullptr);
        vkDestroyPipeline(ctx.device, bubblePipe, nullptr);
        vkDestroyShaderModule(ctx.device, cVertMod, nullptr);
        vkDestroyShaderModule(ctx.device, cFragMod, nullptr);
        vkDestroyShaderModule(ctx.device, pVertMod, nullptr);
        vkDestroyShaderModule(ctx.device, pFragMod, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

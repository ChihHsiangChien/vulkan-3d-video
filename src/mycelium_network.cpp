#include "vk_common.hpp"
#include <random>

struct MyceliumVertex {
    Vec3 pos;
    Vec3 normal;
    float seed;
    float pathDist;
};

struct SporeVertex {
    Vec4 posA;
    Vec4 posB;
    Vec4 colMode;
};

struct Segment {
    Vec3 a, b;
};

struct Push {
    Mat4 viewProj;
    Vec4 camPosPhase;
};

void addTaperedSegment(std::vector<MyceliumVertex>& verts, std::vector<uint32_t>& inds,
                       const Vec3& a, const Vec3& b, float rA, float rB,
                       float seed, float dA, float dB, int radialSegs = 8) {
    Vec3 dir = b - a;
    float len = std::sqrt(dot(dir, dir));
    if (len < 1e-4f) return;
    Vec3 T = dir * (1.0f / len);
    Vec3 up = std::abs(T.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 B = normalize(cross(T, up));
    Vec3 N = cross(B, T);

    uint32_t base = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= radialSegs; ++i) {
        float ang = (static_cast<float>(i) / radialSegs) * 2.0f * PI;
        Vec3 n = normalize(N * std::cos(ang) + B * std::sin(ang));
        verts.push_back({a + n * rA, n, seed, dA});
        verts.push_back({b + n * rB, n, seed, dB});
    }
    for (int i = 0; i < radialSegs; ++i) {
        uint32_t a0 = base + i * 2;
        uint32_t b0 = a0 + 1;
        uint32_t a1 = a0 + 2;
        uint32_t b1 = a0 + 3;
        inds.insert(inds.end(), {a0, b0, a1, b0, b1, a1});
    }
}

void addHubSphere(std::vector<MyceliumVertex>& verts, std::vector<uint32_t>& inds,
                  const Vec3& center, float radius, float seed) {
    constexpr int STACKS = 12, SLICES = 18;
    uint32_t base = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            verts.push_back({center + n * radius, n, seed, 0.0f});
        }
    }
    int stride = SLICES + 1;
    for (int i = 0; i < STACKS; ++i) {
        for (int j = 0; j < SLICES; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "07_mycelium_nutrient_network.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        std::mt19937 rng(1337);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u11(-1.0f, 1.0f);

        std::vector<MyceliumVertex> mVerts;
        std::vector<uint32_t> mInds;
        std::vector<Segment> segments;
        std::vector<Vec3> nodePositions;

        // 5 Major Mycorrhizal Hubs (tree-root / fungal symbiosis centers)
        std::vector<Vec3> hubs = {
            { 0.0f,  0.2f,  0.0f},
            {-2.7f,  0.5f, -1.9f},
            { 2.6f, -0.3f, -1.6f},
            { 0.5f,  0.7f,  2.5f},
            {-2.2f, -0.7f,  1.8f}
        };

        auto growBranch = [&](auto& self, const Vec3& start, const Vec3& dirIn,
                              float len, float rad, int depth, float pathD, float seed) -> void {
            Vec3 cur = start;
            Vec3 dir = normalize(dirIn);
            int steps = 5;
            float stepLen = len / steps;
            float curR = rad;
            float curD = pathD;

            for (int s = 0; s < steps; ++s) {
                Vec3 jitter{u11(rng) * 0.25f, u11(rng) * 0.18f, u11(rng) * 0.25f};
                dir = normalize(dir + jitter);
                Vec3 next = cur + dir * stepLen;
                float nextR = curR * 0.86f;
                float nextD = curD + stepLen;
                addTaperedSegment(mVerts, mInds, cur, next, curR, nextR, seed, curD, nextD, depth == 0 ? 10 : 7);
                segments.push_back({cur, next});
                cur = next;
                curR = nextR;
                curD = nextD;
            }
            nodePositions.push_back(cur);

            if (depth < 3) {
                int children = (depth == 0) ? 3 : 2;
                for (int c = 0; c < children; ++c) {
                    Vec3 cDir = normalize(dir + Vec3{u11(rng) * 0.75f, u11(rng) * 0.45f, u11(rng) * 0.75f});
                    self(self, cur, cDir, len * 0.72f, curR * 0.92f, depth + 1, curD, u01(rng));
                }
            }
        };

        for (size_t hi = 0; hi < hubs.size(); ++hi) {
            addHubSphere(mVerts, mInds, hubs[hi], 0.18f, u01(rng));
            nodePositions.push_back(hubs[hi]);
            int mainBranches = (hi == 0) ? 7 : 5;
            for (int b = 0; b < mainBranches; ++b) {
                float a = (static_cast<float>(b) / mainBranches) * 2.0f * PI + u11(rng) * 0.35f;
                Vec3 dir{std::cos(a), u11(rng) * 0.38f, std::sin(a)};
                growBranch(growBranch, hubs[hi], dir, 1.45f + u01(rng) * 0.6f, 0.068f, 0, 0.0f, u01(rng));
            }
        }

        // Cross-link nearby nodes to form an interconnected ecological web (anastomoses)
        for (size_t i = 0; i < nodePositions.size(); ++i) {
            for (size_t j = i + 1; j < nodePositions.size(); ++j) {
                Vec3 d = nodePositions[j] - nodePositions[i];
                float dist = std::sqrt(dot(d, d));
                if (dist > 0.65f && dist < 1.55f && u01(rng) < 0.28f) {
                    Vec3 mid = (nodePositions[i] + nodePositions[j]) * 0.5f + Vec3{u11(rng) * 0.15f, u11(rng) * 0.15f, u11(rng) * 0.15f};
                    float sd = u01(rng);
                    addTaperedSegment(mVerts, mInds, nodePositions[i], mid, 0.024f, 0.022f, sd, 0.0f, dist * 0.5f, 6);
                    addTaperedSegment(mVerts, mInds, mid, nodePositions[j], 0.022f, 0.024f, sd, dist * 0.5f, dist, 6);
                    segments.push_back({nodePositions[i], mid});
                    segments.push_back({mid, nodePositions[j]});
                }
            }
        }

        std::cout << "[Mycelium] Built " << segments.size() << " hyphae segments ("
                  << mVerts.size() << " vertices)\n";

        VkBuffer mVB, mIB;
        VkDeviceMemory mVBMem, mIBMem;
        createBuffer(ctx.device, ctx.physDev, mVerts.size() * sizeof(MyceliumVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, mVB, mVBMem);
        createBuffer(ctx.device, ctx.physDev, mInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, mIB, mIBMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, mVBMem, 0, mVerts.size() * sizeof(MyceliumVertex), 0, &ptr); std::memcpy(ptr, mVerts.data(), mVerts.size() * sizeof(MyceliumVertex)); vkUnmapMemory(ctx.device, mVBMem);
        vkMapMemory(ctx.device, mIBMem, 0, mInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, mInds.data(), mInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, mIBMem);

        // Build 2,400 Nutrient Packets (riding hyphae) + 1,400 Ambient Spores
        constexpr uint32_t NUM_PACKETS = 2400;
        constexpr uint32_t NUM_AMBIENT = 1400;
        constexpr uint32_t TOTAL_SPORES = NUM_PACKETS + NUM_AMBIENT;
        std::vector<SporeVertex> sVerts(TOTAL_SPORES);

        for (uint32_t i = 0; i < NUM_PACKETS; ++i) {
            const auto& seg = segments[i % segments.size()];
            bool isGold = (i % 3 != 0);
            Vec3 col = isGold ? Vec3{1.0f, 0.72f, 0.20f} : Vec3{0.12f, 0.95f, 0.84f};
            float speedInt = static_cast<float>(1 + (i % 3));
            sVerts[i] = {
                {seg.a.x, seg.a.y, seg.a.z, 0.65f + u01(rng) * 0.95f},
                {seg.b.x, seg.b.y, seg.b.z, u01(rng)},
                {col.x, col.y, col.z, speedInt}
            };
        }
        for (uint32_t i = NUM_PACKETS; i < TOTAL_SPORES; ++i) {
            Vec3 p{u11(rng) * 6.5f, u11(rng) * 3.5f, u11(rng) * 6.5f};
            Vec3 amp{0.18f + u01(rng) * 0.25f, 0.14f + u01(rng) * 0.22f, 0.18f + u01(rng) * 0.25f};
            Vec3 col = (i % 2 == 0) ? Vec3{0.25f, 0.85f, 0.65f} : Vec3{0.95f, 0.65f, 0.28f};
            sVerts[i] = {
                {p.x, p.y, p.z, 0.45f + u01(rng) * 0.85f},
                {amp.x, amp.y, amp.z, u01(rng)},
                {col.x, col.y, col.z, 0.0f}
            };
        }

        VkBuffer sVB; VkDeviceMemory sVBMem;
        createBuffer(ctx.device, ctx.physDev, sVerts.size() * sizeof(SporeVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sVB, sVBMem);
        vkMapMemory(ctx.device, sVBMem, 0, sVerts.size() * sizeof(SporeVertex), 0, &ptr); std::memcpy(ptr, sVerts.data(), sVerts.size() * sizeof(SporeVertex)); vkUnmapMemory(ctx.device, sVBMem);

        // Pipelines
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule mVert = createShaderModule(ctx.device, shaderDir + "/mycelium.vert.spv");
        VkShaderModule mFrag = createShaderModule(ctx.device, shaderDir + "/mycelium.frag.spv");
        VkShaderModule sVert = createShaderModule(ctx.device, shaderDir + "/spore.vert.spv");
        VkShaderModule sFrag = createShaderModule(ctx.device, shaderDir + "/plankton.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        VkPipeline mycPipe, sporePipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(MyceliumVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MyceliumVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MyceliumVertex, normal)},
                {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(MyceliumVertex, seed)}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 3, via};
            VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &mycPipe));
        }
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, sVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, sFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(SporeVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 3, via};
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &sporePipe));
        }

        constexpr uint32_t TOTAL_FRAMES = 420; // 7 seconds @ 60fps seamless loop
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;
            float camR = 6.2f + 0.65f * std::sin(phase * 2.0f);
            Vec3 camPos{camR * std::sin(phase), 1.65f + 0.95f * std::cos(phase), camR * std::cos(phase)};
            Mat4 vpMat = perspectiveVK(50.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 60.0f) *
                         lookAt(camPos, {0.0f, 0.05f, 0.0f}, {0, 1, 0});
            Push pc{vpMat, {camPos.x, camPos.y, camPos.z, phase}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.010f, 0.015f, 0.020f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 1. Subterranean Mycelium Network
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mycPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &mVB, &off);
            vkCmdBindIndexBuffer(ctx.cmd, mIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pc);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(mInds.size()), 1, 0, 0, 0);

            // 2. Flowing Nutrient Packets & Ambient Spores
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sporePipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &sVB, &off);
            vkCmdDraw(ctx.cmd, TOTAL_SPORES, 1, 0, 0);

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyBuffer(ctx.device, mVB, nullptr); vkFreeMemory(ctx.device, mVBMem, nullptr);
        vkDestroyBuffer(ctx.device, mIB, nullptr); vkFreeMemory(ctx.device, mIBMem, nullptr);
        vkDestroyBuffer(ctx.device, sVB, nullptr); vkFreeMemory(ctx.device, sVBMem, nullptr);
        vkDestroyPipeline(ctx.device, mycPipe, nullptr);
        vkDestroyPipeline(ctx.device, sporePipe, nullptr);
        vkDestroyShaderModule(ctx.device, mVert, nullptr);
        vkDestroyShaderModule(ctx.device, mFrag, nullptr);
        vkDestroyShaderModule(ctx.device, sVert, nullptr);
        vkDestroyShaderModule(ctx.device, sFrag, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

#include "vk_common.hpp"
#include <random>

struct JellyVertex {
    Vec3 pos;
    Vec3 normal;
    float u, v;
};

struct PlanktonVertex {
    Vec4 posSize;
    Vec4 colSeed;
};

struct MeshSlice {
    uint32_t firstIndex;
    uint32_t indexCount;
};

struct Push {
    Mat4 viewProj;
    Mat4 model;
    Vec4 params0; // x = time, y = pulsePhase, z = partType, w = unused
    Vec4 params1; // xyz = camPos, w = unused
};

inline Mat4 translate(const Vec3& t) {
    Mat4 r = Mat4::identity();
    r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
    return r;
}

inline Mat4 scaleM(float s) {
    Mat4 r;
    r.m[0] = r.m[5] = r.m[10] = s; r.m[15] = 1.0f;
    return r;
}

inline Mat4 rotateY(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c; r.m[8] = s; r.m[2] = -s; r.m[10] = c;
    return r;
}

inline Mat4 rotateZ(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c; r.m[4] = -s; r.m[1] = s; r.m[5] = c;
    return r;
}

MeshSlice buildBell(std::vector<JellyVertex>& verts, std::vector<uint32_t>& inds) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    constexpr int RINGS = 32;
    constexpr int SEGS = 64;

    for (int i = 0; i <= RINGS; ++i) {
        float v = static_cast<float>(i) / RINGS;
        float phi = v * PI * 0.56f;
        float rad = 1.45f * std::sin(phi);
        float y = 1.05f * std::cos(phi);
        for (int j = 0; j <= SEGS; ++j) {
            float u = static_cast<float>(j) / SEGS;
            float th = u * 2.0f * PI;
            Vec3 p{rad * std::cos(th), y, rad * std::sin(th)};
            Vec3 n = normalize(Vec3{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)});
            verts.push_back({p, n, u, v});
        }
    }
    int stride = SEGS + 1;
    for (int i = 0; i < RINGS; ++i) {
        for (int j = 0; j < SEGS; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice buildInnerCore(std::vector<JellyVertex>& verts, std::vector<uint32_t>& inds) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    constexpr int RINGS = 20;
    constexpr int SEGS = 48;

    for (int i = 0; i <= RINGS; ++i) {
        float v = static_cast<float>(i) / RINGS;
        float phi = v * PI;
        for (int j = 0; j <= SEGS; ++j) {
            float u = static_cast<float>(j) / SEGS;
            float th = u * 2.0f * PI;
            float clover = 0.45f + 0.16f * std::cos(th * 4.0f);
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            Vec3 p{n.x * clover, 0.55f + n.y * 0.34f, n.z * clover};
            verts.push_back({p, normalize(n), u, v});
        }
    }
    int stride = SEGS + 1;
    for (int i = 0; i < RINGS; ++i) {
        for (int j = 0; j < SEGS; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice buildTentaclesAndArms(std::vector<JellyVertex>& verts, std::vector<uint32_t>& inds) {
    uint32_t first = static_cast<uint32_t>(inds.size());

    auto addTube = [&](float rootR, float angle, float length, float baseThick, float uTag, int segsY, int segsR, bool frilly) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        float cx0 = rootR * std::cos(angle);
        float cz0 = rootR * std::sin(angle);
        for (int i = 0; i <= segsY; ++i) {
            float v = static_cast<float>(i) / segsY;
            float y = 0.12f - v * length;
            float thick = baseThick * (1.0f - 0.78f * v);
            if (frilly) thick *= (1.0f + 0.55f * std::sin(v * 26.0f));
            float spiral = frilly ? 0.18f * std::sin(v * 10.0f + angle) : 0.0f;
            for (int j = 0; j <= segsR; ++j) {
                float a = (static_cast<float>(j) / segsR) * 2.0f * PI;
                Vec3 n{std::cos(a), 0.0f, std::sin(a)};
                Vec3 p{cx0 + spiral + n.x * thick, y, cz0 + spiral + n.z * thick};
                verts.push_back({p, n, uTag, v});
            }
        }
        int stride = segsR + 1;
        for (int i = 0; i < segsY; ++i) {
            for (int j = 0; j < segsR; ++j) {
                uint32_t a = base + i * stride + j;
                uint32_t b = a + stride;
                uint32_t c = b + 1;
                uint32_t d = a + 1;
                inds.insert(inds.end(), {a, b, d, d, b, c});
            }
        }
    };

    // 4 central frilly oral arms
    for (int k = 0; k < 4; ++k) {
        float ang = k * (2.0f * PI / 4.0f) + 0.4f;
        addTube(0.28f, ang, 3.1f, 0.11f, static_cast<float>(k) / 4.0f, 36, 8, true);
    }

    // 24 slender rim tentacles
    for (int k = 0; k < 24; ++k) {
        float ang = k * (2.0f * PI / 24.0f);
        float len = 3.4f + 0.9f * std::sin(k * 1.7f);
        addTube(1.22f, ang, len, 0.032f, static_cast<float>(k) / 24.0f, 32, 6, false);
    }

    return {first, static_cast<uint32_t>(inds.size()) - first};
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "04_bioluminescent_jellyfish.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        // Build Jellyfish meshes
        std::vector<JellyVertex> jVerts;
        std::vector<uint32_t> jInds;
        MeshSlice bellMesh = buildBell(jVerts, jInds);
        MeshSlice coreMesh = buildInnerCore(jVerts, jInds);
        MeshSlice tentMesh = buildTentaclesAndArms(jVerts, jInds);

        VkBuffer jVB, jIB, pVB;
        VkDeviceMemory jVBMem, jIBMem, pVBMem;
        VkDeviceSize jVBSz = jVerts.size() * sizeof(JellyVertex);
        VkDeviceSize jIBSz = jInds.size() * sizeof(uint32_t);
        createBuffer(ctx.device, ctx.physDev, jVBSz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, jVB, jVBMem);
        createBuffer(ctx.device, ctx.physDev, jIBSz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, jIB, jIBMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, jVBMem, 0, jVBSz, 0, &ptr); std::memcpy(ptr, jVerts.data(), jVBSz); vkUnmapMemory(ctx.device, jVBMem);
        vkMapMemory(ctx.device, jIBMem, 0, jIBSz, 0, &ptr); std::memcpy(ptr, jInds.data(), jIBSz); vkUnmapMemory(ctx.device, jIBMem);

        // Build 4,000 Bioluminescent Plankton particles
        constexpr uint32_t NUM_PLANKTON = 4000;
        std::vector<PlanktonVertex> pVerts(NUM_PLANKTON);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (uint32_t i = 0; i < NUM_PLANKTON; ++i) {
            float x = (u01(rng) - 0.5f) * 18.0f;
            float y = (u01(rng) - 0.5f) * 12.0f;
            float z = (u01(rng) - 0.5f) * 18.0f;
            float sz = 0.4f + u01(rng) * 1.4f;
            Vec3 c = (i % 3 == 0) ? Vec3{0.1f, 0.95f, 1.0f} : ((i % 3 == 1) ? Vec3{0.85f, 0.35f, 1.0f} : Vec3{0.35f, 1.0f, 0.72f});
            pVerts[i] = {{x, y, z, sz}, {c.x, c.y, c.z, u01(rng)}};
        }
        VkDeviceSize pVBSz = pVerts.size() * sizeof(PlanktonVertex);
        createBuffer(ctx.device, ctx.physDev, pVBSz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pVB, pVBMem);
        vkMapMemory(ctx.device, pVBMem, 0, pVBSz, 0, &ptr); std::memcpy(ptr, pVerts.data(), pVBSz); vkUnmapMemory(ctx.device, pVBMem);

        // Pipeline Layout
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule fullVert = createShaderModule(ctx.device, shaderDir + "/fullscreen.vert.spv");
        VkShaderModule bgFrag = createShaderModule(ctx.device, shaderDir + "/deep_sea_bg.frag.spv");
        VkShaderModule jellyVert = createShaderModule(ctx.device, shaderDir + "/jelly.vert.spv");
        VkShaderModule jellyFrag = createShaderModule(ctx.device, shaderDir + "/jelly.frag.spv");
        VkShaderModule plankVert = createShaderModule(ctx.device, shaderDir + "/plankton.vert.spv");
        VkShaderModule plankFrag = createShaderModule(ctx.device, shaderDir + "/plankton.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        // 1. Background Pipeline
        VkPipeline bgPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, fullVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, bgFrag, "main", nullptr}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_FALSE; ds.depthWriteEnable = VK_FALSE;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &bgPipe));
        }

        // 2. Plankton Additive Particle Pipeline
        VkPipeline plankPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, plankVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, plankFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(PlanktonVertex), VK_VERTEX_INPUT_RATE_VERTEX};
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &plankPipe));
        }

        // 3. Jellyfish Translucent Bioluminescent Pipeline
        VkPipeline jellyPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, jellyVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, jellyFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(JellyVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(JellyVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(JellyVertex, normal)},
                {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(JellyVertex, u)}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 3, via};
            VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState cba{};
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
            cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &jellyPipe));
        }

        constexpr uint32_t TOTAL_FRAMES = 420; // 7 seconds @ 60fps
        FILE* pipe = openFFmpegPipe(outPath);

        struct JellyInstance {
            Vec3 basePos;
            float scale;
            float phaseOffset;
            float tilt;
        };
        std::vector<JellyInstance> jellies = {
            {{-2.4f,  0.4f, -2.8f}, 0.55f, 1.4f,  0.18f},
            {{ 2.5f, -0.6f, -1.9f}, 0.48f, 3.1f, -0.22f},
            {{ 0.0f,  0.1f,  0.0f}, 1.00f, 0.0f,  0.12f} // Hero jellyfish last for proper alpha compositing
        };

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;

            // Seamless 360-degree camera orbit + gentle vertical bob
            Vec3 camPos{5.8f * std::sin(phase), -0.6f + 0.75f * std::cos(phase * 2.0f), 5.8f * std::cos(phase)};
            Vec3 camTarget{0.0f, -0.45f, 0.0f};
            Mat4 vpMat = perspectiveVK(48.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 60.0f) *
                         lookAt(camPos, camTarget, {0, 1, 0});

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.005f, 0.02f, 0.05f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 1. Deep-sea backdrop (pass phase in params0.x for seamless loop)
            Push bgPush{vpMat, Mat4::identity(), {phase, 0, 0, 0}, {camPos.x, camPos.y, camPos.z, 0}};
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bgPipe);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &bgPush);
            vkCmdDraw(ctx.cmd, 3, 1, 0, 0);

            // 2. Drifting Bioluminescent Plankton
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plankPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &pVB, &off);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &bgPush);
            vkCmdDraw(ctx.cmd, NUM_PLANKTON, 1, 0, 0);

            // 3. Bioluminescent Jellyfish (all motions integer multiples of phase for seamless loop)
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, jellyPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &jVB, &off);
            vkCmdBindIndexBuffer(ctx.cmd, jIB, 0, VK_INDEX_TYPE_UINT32);

            for (const auto& j : jellies) {
                float pulse = phase * 3.0f + j.phaseOffset;
                float bobY = 0.28f * std::sin(pulse - 0.6f);
                Mat4 model = translate({j.basePos.x, j.basePos.y + bobY, j.basePos.z}) *
                             rotateY(phase + j.phaseOffset) *
                             rotateZ(j.tilt * std::sin(phase * 2.0f + j.phaseOffset)) *
                             scaleM(j.scale);

                // Inner Core
                Push pCore{vpMat, model, {phase, pulse, 1.0f, 0}, {camPos.x, camPos.y, camPos.z, 0}};
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pCore);
                vkCmdDrawIndexed(ctx.cmd, coreMesh.indexCount, 1, coreMesh.firstIndex, 0, 0);

                // Tentacles & Oral Arms
                Push pTent{vpMat, model, {phase, pulse, 2.0f, 0}, {camPos.x, camPos.y, camPos.z, 0}};
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pTent);
                vkCmdDrawIndexed(ctx.cmd, tentMesh.indexCount, 1, tentMesh.firstIndex, 0, 0);

                // Translucent Bell
                Push pBell{vpMat, model, {phase, pulse, 0.0f, 0}, {camPos.x, camPos.y, camPos.z, 0}};
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pBell);
                vkCmdDrawIndexed(ctx.cmd, bellMesh.indexCount, 1, bellMesh.firstIndex, 0, 0);
            }

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyBuffer(ctx.device, jVB, nullptr); vkFreeMemory(ctx.device, jVBMem, nullptr);
        vkDestroyBuffer(ctx.device, jIB, nullptr); vkFreeMemory(ctx.device, jIBMem, nullptr);
        vkDestroyBuffer(ctx.device, pVB, nullptr); vkFreeMemory(ctx.device, pVBMem, nullptr);
        vkDestroyPipeline(ctx.device, bgPipe, nullptr);
        vkDestroyPipeline(ctx.device, plankPipe, nullptr);
        vkDestroyPipeline(ctx.device, jellyPipe, nullptr);
        vkDestroyShaderModule(ctx.device, fullVert, nullptr);
        vkDestroyShaderModule(ctx.device, bgFrag, nullptr);
        vkDestroyShaderModule(ctx.device, jellyVert, nullptr);
        vkDestroyShaderModule(ctx.device, jellyFrag, nullptr);
        vkDestroyShaderModule(ctx.device, plankVert, nullptr);
        vkDestroyShaderModule(ctx.device, plankFrag, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

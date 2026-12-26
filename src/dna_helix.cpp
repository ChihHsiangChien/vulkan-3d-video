#include "vk_common.hpp"
#include <array>

struct Vertex {
    Vec3 pos;
    Vec3 normal;
};

struct MeshSlice {
    uint32_t firstIndex;
    uint32_t indexCount;
};

struct PushConstants {
    Mat4 model;
    Vec4 baseColorMetallic;
    Vec4 roughnessEmissive;
};

struct SceneUBO {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Vec4 camPosTime;
    Vec4 dirLightDir;
    Vec4 dirLightColor;
    Vec4 pointLightPos[3];
    Vec4 pointLightColor[3];
};

constexpr uint32_t SHADOW_SIZE = 2048;

inline Mat4 translateM(const Vec3& t) {
    Mat4 r = Mat4::identity();
    r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
    return r;
}

inline Mat4 scaleM(const Vec3& s) {
    Mat4 r;
    r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z; r.m[15] = 1.0f;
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

MeshSlice appendSphere(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float radius, int stacks, int slices) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    for (int i = 0; i <= stacks; ++i) {
        float phi = (static_cast<float>(i) / stacks) * PI;
        for (int j = 0; j <= slices; ++j) {
            float th = (static_cast<float>(j) / slices) * 2.0f * PI;
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            verts.push_back({n * radius, n});
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendCylinder(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float r, float height, int segs) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    float hh = height * 0.5f;
    uint32_t sb = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        Vec3 n{std::cos(a), 0, std::sin(a)};
        verts.push_back({{r * n.x, -hh, r * n.z}, n});
        verts.push_back({{r * n.x,  hh, r * n.z}, n});
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t b0 = sb + i * 2;
        inds.insert(inds.end(), {b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2});
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendHelixStrand(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
                            float helixR, float tubeR, float pitch, float turns, float angleOff,
                            int segs, int radialSegs) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    float totalH = pitch * turns;
    auto eval = [&](float u) -> Vec3 {
        float ang = u * turns * 2.0f * PI + angleOff;
        return {helixR * std::cos(ang), (u - 0.5f) * totalH, helixR * std::sin(ang)};
    };
    for (int i = 0; i <= segs; ++i) {
        float u = static_cast<float>(i) / segs;
        Vec3 p = eval(u);
        Vec3 T = normalize(eval(u + 0.0015f) - p);
        Vec3 up = std::abs(T.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 B = normalize(cross(T, up));
        Vec3 N = cross(B, T);
        for (int j = 0; j <= radialSegs; ++j) {
            float v = (static_cast<float>(j) / radialSegs) * 2.0f * PI;
            Vec3 n = normalize(N * std::cos(v) + B * std::sin(v));
            verts.push_back({p + n * tubeR, n});
        }
    }
    int stride = radialSegs + 1;
    for (int i = 0; i < segs; ++i) {
        for (int j = 0; j < radialSegs; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "09_dna_double_helix.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        // Shadow Map
        VkImage shadowImg; VkDeviceMemory shadowMem;
        createImage(ctx.device, ctx.physDev, SHADOW_SIZE, SHADOW_SIZE, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, shadowImg, shadowMem);
        VkImageView shadowView = createImageView(ctx.device, shadowImg, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        VkSampler shadowSampler;
        VK_CHECK(vkCreateSampler(ctx.device, &sci, nullptr, &shadowSampler));

        VkRenderPass shadowRP;
        {
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_D32_SFLOAT; att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sub.pDepthStencilAttachment = &ref;
            VkSubpassDependency dep{0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, 0};
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &att, 1, &sub, 1, &dep};
            VK_CHECK(vkCreateRenderPass(ctx.device, &rpci, nullptr, &shadowRP));
        }
        VkFramebuffer shadowFB;
        {
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, shadowRP, 1, &shadowView, SHADOW_SIZE, SHADOW_SIZE, 1};
            VK_CHECK(vkCreateFramebuffer(ctx.device, &fbci, nullptr, &shadowFB));
        }

        VkDescriptorSetLayoutBinding binds[2]{
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, binds};
        VkDescriptorSetLayout dsl;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule shadowVert = createShaderModule(ctx.device, shaderDir + "/shadow.vert.spv");
        VkShaderModule pbrVert = createShaderModule(ctx.device, shaderDir + "/pbr.vert.spv");
        VkShaderModule pbrFrag = createShaderModule(ctx.device, shaderDir + "/capsid_pbr.frag.spv");

        VkVertexInputBindingDescription vib{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription via[2]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)}
        };
        VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 2, via};
        VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipeline shadowPipe, pbrPipe;
        {
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, shadowVert, "main", nullptr};
            VkViewport vp{0, 0, static_cast<float>(SHADOW_SIZE), static_cast<float>(SHADOW_SIZE), 0, 1};
            VkRect2D sc{{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            rs.depthBiasEnable = VK_TRUE; rs.depthBiasConstantFactor = 1.5f; rs.depthBiasSlopeFactor = 1.75f; rs.lineWidth = 1.0f;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 1; gpci.pStages = &st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = shadowRP;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &shadowPipe));
        }
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pbrVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pbrFrag, "main", nullptr}
            };
            VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
            VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pbrPipe));
        }

        // Build DNA Double Helix Meshes (Pitch = 3.4, 5 full turns = 17.0 units tall)
        constexpr float PITCH = 3.4f;
        constexpr float HELIX_R = 1.25f;
        constexpr int TURNS = 5;
        std::vector<Vertex> verts;
        std::vector<uint32_t> inds;
        MeshSlice strand1 = appendHelixStrand(verts, inds, HELIX_R, 0.14f, PITCH, static_cast<float>(TURNS), 0.0f, 320, 18);
        MeshSlice strand2 = appendHelixStrand(verts, inds, HELIX_R, 0.14f, PITCH, static_cast<float>(TURNS), 2.35f, 320, 18); // Major/minor groove offset
        MeshSlice rungCyl = appendCylinder(verts, inds, 0.085f, HELIX_R * 0.92f, 20);
        MeshSlice sphereMesh = appendSphere(verts, inds, 1.0f, 20, 28);

        VkBuffer vb, ib, uboBuf;
        VkDeviceMemory vbMem, ibMem, uboMem;
        createBuffer(ctx.device, ctx.physDev, verts.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vb, vbMem);
        createBuffer(ctx.device, ctx.physDev, inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ib, ibMem);
        createBuffer(ctx.device, ctx.physDev, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, uboBuf, uboMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, vbMem, 0, verts.size() * sizeof(Vertex), 0, &ptr); std::memcpy(ptr, verts.data(), verts.size() * sizeof(Vertex)); vkUnmapMemory(ctx.device, vbMem);
        vkMapMemory(ctx.device, ibMem, 0, inds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, inds.data(), inds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, ibMem);
        SceneUBO* ubo = nullptr;
        vkMapMemory(ctx.device, uboMem, 0, sizeof(SceneUBO), 0, reinterpret_cast<void**>(&ubo));

        VkDescriptorPoolSize dps[2]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, dps};
        VkDescriptorPool descPool;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &descPool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool, 1, &dsl};
        VkDescriptorSet descSet;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &descSet));
        VkDescriptorBufferInfo dbi{uboBuf, 0, sizeof(SceneUBO)};
        VkDescriptorImageInfo dii{shadowSampler, shadowView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds[2]{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr}
        };
        vkUpdateDescriptorSets(ctx.device, 2, wds, 0, nullptr);

        constexpr uint32_t TOTAL_FRAMES = 420; // 7 seconds @ 60fps seamless loop
        FILE* pipe = openFFmpegPipe(outPath);

        struct DrawItem { MeshSlice mesh; PushConstants pc; };

        Vec3 baseCols[4] = {
            {0.10f, 0.85f, 0.78f}, // A - Teal
            {0.95f, 0.35f, 0.45f}, // T - Coral
            {0.98f, 0.76f, 0.22f}, // G - Gold
            {0.38f, 0.46f, 0.95f}  // C - Indigo
        };

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float u = static_cast<float>(f) / TOTAL_FRAMES;
            float phase = u * 2.0f * PI;

            // Seamless infinite-scroll: translate upward by 1 full PITCH (3.4) and rotate by 2*PI!
            // Actually, rotating by 2*PI and shifting Y by 1 PITCH returns the periodic helix to the exact same state!
            float scrollY = (u - 0.5f) * PITCH;
            Vec3 camPos{5.6f * std::sin(phase * 0.0f + 0.3f), 0.3f * std::sin(phase), 5.6f};
            Mat4 view = lookAt(camPos, {0, 0, 0}, {0, 1, 0});
            Mat4 proj = perspectiveVK(45.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 50.0f);

            Vec3 lightPos{6.0f, 6.5f, 5.5f};
            Mat4 lightView = lookAt(lightPos, {0, 0, 0}, {0, 1, 0});
            Mat4 lightProj = perspectiveVK(55.0f * PI / 180.0f, 1.0f, 1.0f, 25.0f);

            ubo->viewProj = proj * view;
            ubo->lightViewProj = lightProj * lightView;
            ubo->camPosTime = {camPos.x, camPos.y, camPos.z, phase};
            Vec3 lDir = normalize(lightPos);
            ubo->dirLightDir = {lDir.x, lDir.y, lDir.z, 3.2f};
            ubo->dirLightColor = {1.0f, 0.97f, 0.92f, 1.0f};
            ubo->pointLightPos[0] = {3.8f * std::cos(phase), 2.0f, 3.8f * std::sin(phase), 1.0f};
            ubo->pointLightColor[0] = {0.15f, 0.85f, 1.0f, 14.0f};
            ubo->pointLightPos[1] = {-3.8f * std::cos(phase), -2.0f, -3.8f * std::sin(phase), 1.0f};
            ubo->pointLightColor[1] = {1.0f, 0.45f, 0.65f, 12.0f};
            ubo->pointLightPos[2] = {0.0f, 3.5f * std::sin(phase * 2.0f), 3.8f, 1.0f};
            ubo->pointLightColor[2] = {0.95f, 0.82f, 0.35f, 10.0f};

            Mat4 dnaTilt = rotateZ(0.28f);
            Mat4 dnaModel = dnaTilt * translateM({0, scrollY, 0}) * rotateY(phase);

            std::vector<DrawItem> items;
            items.reserve(160);

            // 2 Sugar-Phosphate Backbones (Brushed Platinum-Cyan & Rose-Gold)
            items.push_back({strand1, {dnaModel, {0.72f, 0.88f, 0.98f, 0.85f}, {0.18f, 0, 0, 0}}});
            items.push_back({strand2, {dnaModel, {0.88f, 0.78f, 0.96f, 0.85f}, {0.18f, 0, 0, 0}}});

            // 50 Base-Pair Rungs (10 per pitch turn, identical pattern every pitch for 100% seamless loop!)
            constexpr int RUNGS_PER_TURN = 10;
            constexpr int TOTAL_RUNGS = TURNS * RUNGS_PER_TURN;
            float totalH = PITCH * TURNS;
            for (int r = 0; r < TOTAL_RUNGS; ++r) {
                float ur = (static_cast<float>(r) + 0.5f) / TOTAL_RUNGS;
                float y = (ur - 0.5f) * totalH;
                float a1 = ur * TURNS * 2.0f * PI;
                float a2 = a1 + 2.35f;
                Vec3 p1{HELIX_R * std::cos(a1), y, HELIX_R * std::sin(a1)};
                Vec3 p2{HELIX_R * std::cos(a2), y, HELIX_R * std::sin(a2)};
                Vec3 mid = (p1 + p2) * 0.5f;
                Vec3 dir = p2 - p1;
                float yaw = std::atan2(dir.z, dir.x);

                int pairIdx = r % RUNGS_PER_TURN; // Periodic every 1 pitch!
                int cA = (pairIdx % 2 == 0) ? 0 : 2; // A or G
                int cB = cA + 1;                     // T or C

                // Half-rung A
                Mat4 mA = dnaModel * translateM((p1 + mid) * 0.5f) * rotateY(-yaw) * rotateZ(PI * 0.5f) * scaleM({1.0f, 0.52f, 1.0f});
                items.push_back({rungCyl, {mA, {baseCols[cA].x, baseCols[cA].y, baseCols[cA].z, 0.30f}, {0.24f, 0, 0, 0}}});

                // Half-rung B
                Mat4 mB = dnaModel * translateM((mid + p2) * 0.5f) * rotateY(-yaw) * rotateZ(PI * 0.5f) * scaleM({1.0f, 0.52f, 1.0f});
                items.push_back({rungCyl, {mB, {baseCols[cB].x, baseCols[cB].y, baseCols[cB].z, 0.30f}, {0.24f, 0, 0, 0}}});

                // Hydrogen-bond glowing junction bead
                Mat4 mJ = dnaModel * translateM(mid) * scaleM({0.13f, 0.13f, 0.13f});
                items.push_back({sphereMesh, {mJ, {1.0f, 0.92f, 0.65f, 0.2f}, {0.15f, 0.45f, 0.38f, 0.12f}}});
            }

            // Floating molecular ions orbiting in closed loops
            for (int i = 0; i < 18; ++i) {
                float a = phase + i * (2.0f * PI / 18.0f);
                float rad = 2.6f + 0.5f * std::sin(i * 2.1f);
                float y = 2.8f * std::sin(phase + i * 1.3f);
                Mat4 mI = translateM({rad * std::cos(a), y, rad * std::sin(a)}) * scaleM({0.075f, 0.075f, 0.075f});
                items.push_back({sphereMesh, {mI, {0.3f, 0.9f, 1.0f, 0.1f}, {0.2f, 0.2f, 0.7f, 1.0f}}});
            }

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(ctx.cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &descSet, 0, nullptr);

            VkClearValue sClr{}; sClr.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo srp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadowRP, shadowFB, {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}}, 1, &sClr};
            vkCmdBeginRenderPass(ctx.cmd, &srp, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipe);
            for (const auto& it : items) {
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &it.pc);
                vkCmdDrawIndexed(ctx.cmd, it.mesh.indexCount, 1, it.mesh.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(ctx.cmd);

            VkClearValue mClrs[2]{};
            mClrs[0].color = {{0.015f, 0.025f, 0.052f, 1.0f}};
            mClrs[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo mrp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, mClrs};
            vkCmdBeginRenderPass(ctx.cmd, &mrp, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipe);
            for (const auto& it : items) {
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &it.pc);
                vkCmdDrawIndexed(ctx.cmd, it.mesh.indexCount, 1, it.mesh.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(ctx.cmd);

            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkUnmapMemory(ctx.device, uboMem);
        vkDestroyDescriptorPool(ctx.device, descPool, nullptr);
        vkDestroyBuffer(ctx.device, uboBuf, nullptr); vkFreeMemory(ctx.device, uboMem, nullptr);
        vkDestroyBuffer(ctx.device, vb, nullptr); vkFreeMemory(ctx.device, vbMem, nullptr);
        vkDestroyBuffer(ctx.device, ib, nullptr); vkFreeMemory(ctx.device, ibMem, nullptr);
        vkDestroyPipeline(ctx.device, shadowPipe, nullptr);
        vkDestroyPipeline(ctx.device, pbrPipe, nullptr);
        vkDestroyShaderModule(ctx.device, shadowVert, nullptr);
        vkDestroyShaderModule(ctx.device, pbrVert, nullptr);
        vkDestroyShaderModule(ctx.device, pbrFrag, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyFramebuffer(ctx.device, shadowFB, nullptr);
        vkDestroyRenderPass(ctx.device, shadowRP, nullptr);
        vkDestroySampler(ctx.device, shadowSampler, nullptr);
        vkDestroyImageView(ctx.device, shadowView, nullptr);
        vkDestroyImage(ctx.device, shadowImg, nullptr);
        vkFreeMemory(ctx.device, shadowMem, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

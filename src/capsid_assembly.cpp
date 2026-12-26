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

inline Mat4 rotateAxisAngle(const Vec3& axisIn, float angle) {
    Vec3 a = normalize(axisIn);
    float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
    Mat4 r = Mat4::identity();
    r.m[0] = t*a.x*a.x + c;      r.m[4] = t*a.x*a.y - s*a.z; r.m[8]  = t*a.x*a.z + s*a.y;
    r.m[1] = t*a.x*a.y + s*a.z;  r.m[5] = t*a.y*a.y + c;     r.m[9]  = t*a.y*a.z - s*a.x;
    r.m[2] = t*a.x*a.z - s*a.y;  r.m[6] = t*a.y*a.z + s*a.x; r.m[10] = t*a.z*a.z + c;
    return r;
}

inline Mat4 frameMatrix(const Vec3& pos, const Vec3& T, const Vec3& B, const Vec3& N) {
    Mat4 r = Mat4::identity();
    r.m[0] = T.x; r.m[1] = T.y; r.m[2] = T.z;
    r.m[4] = N.x; r.m[5] = N.y; r.m[6] = N.z; // local +Y aligns with outward normal N
    r.m[8] = B.x; r.m[9] = B.y; r.m[10] = B.z;
    r.m[12] = pos.x; r.m[13] = pos.y; r.m[14] = pos.z;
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

MeshSlice appendCylinder(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float rBot, float rTop, float height, int segs) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    float hh = height * 0.5f;
    uint32_t sideBase = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        float ca = std::cos(a), sa = std::sin(a);
        Vec3 n = normalize(Vec3{ca, (rBot - rTop) / height, sa});
        verts.push_back({{rBot * ca, -hh, rBot * sa}, n});
        verts.push_back({{rTop * ca,  hh, rTop * sa}, n});
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t b0 = sideBase + i * 2;
        inds.insert(inds.end(), {b0, b0 + 1, b0 + 2, b0 + 1, b0 + 3, b0 + 2});
    }
    uint32_t tc = static_cast<uint32_t>(verts.size());
    verts.push_back({{0, hh, 0}, {0, 1, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        verts.push_back({{rTop * std::cos(a), hh, rTop * std::sin(a)}, {0, 1, 0}});
    }
    for (int i = 0; i < segs; ++i) inds.insert(inds.end(), {tc, tc + 1 + i + 1, tc + 1 + i});

    uint32_t bc = static_cast<uint32_t>(verts.size());
    verts.push_back({{0, -hh, 0}, {0, -1, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        verts.push_back({{rBot * std::cos(a), -hh, rBot * std::sin(a)}, {0, -1, 0}});
    }
    for (int i = 0; i < segs; ++i) inds.insert(inds.end(), {bc, bc + 1 + i, bc + 1 + i + 1});
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

// Alpha-Helix protein ribbon coil (along +X axis from -len/2 to +len/2)
MeshSlice appendAlphaHelix(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
                           float length, float coilR, float tubeR, float turns, int segs, int radialSegs) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    auto eval = [&](float u) -> Vec3 {
        float ang = u * turns * 2.0f * PI;
        return {(u - 0.5f) * length, coilR * std::sin(ang), coilR * std::cos(ang)};
    };
    for (int i = 0; i <= segs; ++i) {
        float u = static_cast<float>(i) / segs;
        Vec3 p = eval(u);
        Vec3 T = normalize(eval(u + 0.002f) - p);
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

// Triangular protein capsomer base plate (in XZ plane, normal +Y)
MeshSlice appendTriPlate(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float radius, float thickness) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    float hy = thickness * 0.5f;
    Vec3 pts[3];
    for (int i = 0; i < 3; ++i) {
        float a = i * (2.0f * PI / 3.0f);
        pts[i] = {radius * std::cos(a), 0.0f, radius * std::sin(a)};
    }
    auto addQuad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back({a, n}); verts.push_back({b, n}); verts.push_back({c, n}); verts.push_back({d, n});
        inds.insert(inds.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };
    // Top & bottom faces
    uint32_t t0 = static_cast<uint32_t>(verts.size());
    for (int i = 0; i < 3; ++i) verts.push_back({{pts[i].x, hy, pts[i].z}, {0, 1, 0}});
    inds.insert(inds.end(), {t0, t0 + 2, t0 + 1});
    uint32_t b0 = static_cast<uint32_t>(verts.size());
    for (int i = 0; i < 3; ++i) verts.push_back({{pts[i].x, -hy, pts[i].z}, {0, -1, 0}});
    inds.insert(inds.end(), {b0, b0 + 1, b0 + 2});
    // Sides
    for (int i = 0; i < 3; ++i) {
        Vec3 p0 = pts[i], p1 = pts[(i + 1) % 3];
        Vec3 n = normalize(cross({p1.x - p0.x, 0, p1.z - p0.z}, {0, 1, 0}));
        addQuad({p0.x, -hy, p0.z}, {p1.x, -hy, p1.z}, {p1.x, hy, p1.z}, {p0.x, hy, p0.z}, n);
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "06_icosahedral_capsid_assembly.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        VkOffscreenContext ctx;
        ctx.init(true);

        // Shadow Map Resources
        VkImage shadowImg; VkDeviceMemory shadowMem;
        createImage(ctx.device, ctx.physDev, SHADOW_SIZE, SHADOW_SIZE, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, shadowImg, shadowMem);
        VkImageView shadowView = createImageView(ctx.device, shadowImg, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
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

        // Descriptors & Layout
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

        // Build Protein & Capsid Meshes
        std::vector<Vertex> verts;
        std::vector<uint32_t> inds;
        MeshSlice triPlate = appendTriPlate(verts, inds, 1.06f, 0.14f);
        MeshSlice helixMesh = appendAlphaHelix(verts, inds, 1.15f, 0.11f, 0.055f, 3.0f, 72, 14);
        MeshSlice sphereMesh = appendSphere(verts, inds, 1.0f, 22, 30);
        MeshSlice spikeStalk = appendCylinder(verts, inds, 0.11f, 0.18f, 0.72f, 24);
        MeshSlice genomeHelix = appendAlphaHelix(verts, inds, 2.2f, 0.42f, 0.085f, 3.5f, 120, 16);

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

        // Icosahedron Vertices (12) & Faces (20)
        float tPhi = (1.0f + std::sqrt(5.0f)) * 0.5f;
        std::array<Vec3, 12> icoV = {
            normalize({-1,  tPhi, 0}), normalize({ 1,  tPhi, 0}), normalize({-1, -tPhi, 0}), normalize({ 1, -tPhi, 0}),
            normalize({ 0, -1,  tPhi}), normalize({ 0,  1,  tPhi}), normalize({ 0, -1, -tPhi}), normalize({ 0,  1, -tPhi}),
            normalize({ tPhi, 0, -1}), normalize({ tPhi, 0,  1}), normalize({-tPhi, 0, -1}), normalize({-tPhi, 0,  1})
        };
        std::array<std::array<int, 3>, 20> icoF = {{
            {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
            {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
            {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
            {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}
        }};

        constexpr uint32_t TOTAL_FRAMES = 420; // 7 seconds @ 60fps seamless loop
        FILE* pipe = openFFmpegPipe(outPath);

        struct DrawItem { MeshSlice mesh; PushConstants pc; };

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float phase = (static_cast<float>(f) / TOTAL_FRAMES) * 2.0f * PI;

            // Smooth assembly wave: 0 (expanded) -> 1 (locked icosahedron at phase=PI) -> 0 (expanded at 2*PI)
            float raw = 0.5f - 0.5f * std::cos(phase);
            float assemble = raw * raw * (3.0f - 2.0f * raw); // smoothstep hold at extremes
            float expand = 1.0f - assemble;

            Vec3 camPos{7.2f * std::sin(phase), 2.1f + 1.1f * std::sin(phase * 2.0f), 7.2f * std::cos(phase)};
            Mat4 view = lookAt(camPos, {0, 0, 0}, {0, 1, 0});
            Mat4 proj = perspectiveVK(45.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 60.0f);

            Vec3 lightPos{6.5f, 8.5f, 5.5f};
            Mat4 lightView = lookAt(lightPos, {0, 0, 0}, {0, 1, 0});
            Mat4 lightProj = perspectiveVK(55.0f * PI / 180.0f, 1.0f, 1.0f, 25.0f);

            ubo->viewProj = proj * view;
            ubo->lightViewProj = lightProj * lightView;
            ubo->camPosTime = {camPos.x, camPos.y, camPos.z, phase};
            Vec3 lDir = normalize(lightPos);
            ubo->dirLightDir = {lDir.x, lDir.y, lDir.z, 3.0f};
            ubo->dirLightColor = {1.0f, 0.97f, 0.92f, 1.0f};
            ubo->pointLightPos[0] = {4.5f * std::cos(phase), 2.5f, 4.5f * std::sin(phase), 1.0f};
            ubo->pointLightColor[0] = {0.2f, 0.85f, 1.0f, 14.0f};
            ubo->pointLightPos[1] = {-4.5f * std::cos(phase), -2.0f, -4.5f * std::sin(phase), 1.0f};
            ubo->pointLightColor[1] = {1.0f, 0.45f, 0.65f, 12.0f};
            ubo->pointLightPos[2] = {0.0f, 4.5f * std::sin(phase * 2.0f), 4.5f * std::cos(phase * 2.0f), 1.0f};
            ubo->pointLightColor[2] = {0.6f, 0.9f, 1.0f, 10.0f};

            Mat4 globalSpin = rotateAxisAngle({0.25f, 1.0f, 0.15f}, phase);

            std::vector<DrawItem> items;
            items.reserve(220);

            // 1. Inner Helical RNA/DNA Genome Core
            Mat4 gM = globalSpin * rotateAxisAngle({0, 0, 1}, PI * 0.5f) * rotateAxisAngle({1, 0, 0}, phase * 2.0f);
            items.push_back({genomeHelix, {gM, {0.10f, 0.95f, 0.72f, 0.25f}, {0.20f, 0.08f, 0.85f, 0.65f}}});
            Mat4 gM2 = globalSpin * rotateAxisAngle({0, 0, 1}, PI * 0.5f) * rotateAxisAngle({1, 0, 0}, phase * 2.0f + PI);
            items.push_back({genomeHelix, {gM2, {0.20f, 0.75f, 1.0f, 0.25f}, {0.20f, 0.12f, 0.55f, 0.95f}}});

            // 2. 20 Triangular Protein Trimer Capsomers
            float dockedR = 1.62f;
            float maxFloatDist = 1.85f;
            Vec3 chainCols[3] = {
                {0.10f, 0.72f, 0.85f}, // Chain A: Teal-Cyan
                {0.90f, 0.34f, 0.48f}, // Chain B: Coral-Rose
                {0.36f, 0.44f, 0.88f}  // Chain C: Royal Indigo
            };

            for (int fi = 0; fi < 20; ++fi) {
                Vec3 v0 = icoV[icoF[fi][0]], v1 = icoV[icoF[fi][1]], v2 = icoV[icoF[fi][2]];
                Vec3 faceN = normalize(v0 + v1 + v2);
                Vec3 faceT = normalize(v0 - faceN * dot(v0, faceN));
                Vec3 faceB = cross(faceN, faceT);

                float dist = dockedR + expand * (maxFloatDist + 0.35f * std::sin(fi * 1.7f));
                float twist = expand * 1.25f * ((fi % 2 == 0) ? 1.0f : -1.0f);
                Mat4 baseM = globalSpin * frameMatrix(faceN * dist, faceT, faceB, faceN) * rotateAxisAngle({0, 1, 0}, twist);

                // Central protein trimer plate
                items.push_back({triPlate, {baseM, {0.22f, 0.26f, 0.34f, 0.45f}, {0.32f, 0, 0, 0}}});

                // 3 Alpha-Helix subunits + 3 Globular protein domains per face
                for (int k = 0; k < 3; ++k) {
                    Mat4 rot3 = rotateAxisAngle({0, 1, 0}, k * (2.0f * PI / 3.0f));
                    Mat4 hM = baseM * rot3 * translateM({0.0f, 0.14f, 0.32f}) * rotateAxisAngle({0, 1, 0}, 0.45f);
                    items.push_back({helixMesh, {hM, {chainCols[k].x, chainCols[k].y, chainCols[k].z, 0.35f}, {0.22f, 0, 0, 0}}});

                    Mat4 sM = baseM * rot3 * translateM({0.46f, 0.12f, 0.0f}) * scaleM({0.18f, 0.14f, 0.18f});
                    items.push_back({sphereMesh, {sM, {chainCols[k].x, chainCols[k].y, chainCols[k].z, 0.25f}, {0.25f, 0, 0, 0}}});
                }
            }

            // 3. 12 Penton Vertex Gold Glycoprotein Spikes
            for (int vi = 0; vi < 12; ++vi) {
                Vec3 N = icoV[vi];
                Vec3 up = std::abs(N.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
                Vec3 T = normalize(cross(up, N));
                Vec3 B = cross(N, T);

                float dist = 2.15f + expand * (2.35f + 0.3f * std::cos(vi * 2.1f));
                Mat4 spM = globalSpin * frameMatrix(N * dist, T, B, N) * rotateAxisAngle({0, 1, 0}, expand * 2.0f);
                items.push_back({spikeStalk, {spM, {0.95f, 0.74f, 0.24f, 0.88f}, {0.18f, 0, 0, 0}}});
                items.push_back({sphereMesh, {spM * translateM({0, 0.44f, 0}) * scaleM({0.25f, 0.22f, 0.25f}), {0.98f, 0.82f, 0.32f, 0.92f}, {0.14f, 0.08f, 0.05f, 0.0f}}});
            }

            // Record Command Buffer
            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(ctx.cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &descSet, 0, nullptr);

            // Pass 1: Shadow Map
            VkClearValue sClr{}; sClr.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo srp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadowRP, shadowFB, {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}}, 1, &sClr};
            vkCmdBeginRenderPass(ctx.cmd, &srp, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipe);
            for (const auto& it : items) {
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &it.pc);
                vkCmdDrawIndexed(ctx.cmd, it.mesh.indexCount, 1, it.mesh.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(ctx.cmd);

            // Pass 2: Main 1080p PBR Render
            VkClearValue mClrs[2]{};
            mClrs[0].color = {{0.022f, 0.032f, 0.058f, 1.0f}};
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

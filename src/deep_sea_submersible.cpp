#include "vk_common.hpp"
#include <random>

struct SceneVertex {
    Vec3 pos;
    Vec3 normal;
    Vec4 colorTag; // rgb = albedo, a = tag (0=rock, 1=vent, 2=tubeworm, 3=fish)
};

struct ParticleVertex {
    Vec4 posSize;
    Vec4 colMode;
};

struct MeshSlice {
    uint32_t firstIndex;
    uint32_t indexCount;
};

struct Push {
    Mat4 model;
    Vec4 tintTag;
};

struct SceneUBO {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Vec4 camPosPhase;
    Vec4 spotPos;
    Vec4 spotDirCos;
    Vec4 spotColorGain;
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

inline Mat4 rotateX(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[5] = c; r.m[9] = -s; r.m[6] = s; r.m[10] = c;
    return r;
}

void addTaperedTube(std::vector<SceneVertex>& verts, std::vector<uint32_t>& inds,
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

MeshSlice buildFishMesh(std::vector<SceneVertex>& verts, std::vector<uint32_t>& inds) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    uint32_t base = static_cast<uint32_t>(verts.size());
    // Realistic deep-sea fish body (+Z = nose at +0.36, -Z = forked tail at -0.44)
    constexpr int Z_SEGS = 14, R_SEGS = 12;
    for (int i = 0; i <= Z_SEGS; ++i) {
        float u = static_cast<float>(i) / Z_SEGS;
        float z = 0.36f - u * 0.80f;
        float rx, ry;
        if (u < 0.72f) {
            float t = u / 0.72f;
            float env = std::sin(t * PI * 0.88f);
            rx = env * 0.068f;
            ry = env * 0.135f;
        } else {
            float t = (u - 0.72f) / 0.28f;
            rx = 0.012f * (1.0f - 0.5f * t);
            ry = 0.045f + t * 0.145f;
        }
        for (int j = 0; j <= R_SEGS; ++j) {
            float a = (static_cast<float>(j) / R_SEGS) * 2.0f * PI;
            float ca = std::cos(a), sa = std::sin(a);
            float zMod = z;
            if (u > 0.85f) {
                zMod += (1.0f - std::abs(sa)) * 0.09f * ((u - 0.85f) / 0.15f);
            }
            Vec3 n = normalize(Vec3{ca, sa * 0.55f, 0.0f});
            Vec3 col = (sa > 0.25f) ? Vec3{0.22f, 0.30f, 0.40f} : Vec3{0.58f, 0.66f, 0.74f};
            verts.push_back({{rx * ca, ry * sa, zMod}, n, {col.x, col.y, col.z, 3.0f}});
        }
    }
    int stride = R_SEGS + 1;
    for (int i = 0; i < Z_SEGS; ++i) {
        for (int j = 0; j < R_SEGS; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = a + stride;
            inds.insert(inds.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    uint32_t dBase = static_cast<uint32_t>(verts.size());
    Vec3 dCol{0.26f, 0.34f, 0.44f};
    verts.push_back({{ 0.0f, 0.11f,  0.08f}, {1, 0, 0}, {dCol.x, dCol.y, dCol.z, 3.0f}});
    verts.push_back({{ 0.0f, 0.22f, -0.06f}, {1, 0, 0}, {dCol.x, dCol.y, dCol.z, 3.0f}});
    verts.push_back({{ 0.0f, 0.07f, -0.14f}, {1, 0, 0}, {dCol.x, dCol.y, dCol.z, 3.0f}});
    inds.insert(inds.end(), {dBase, dBase + 1, dBase + 2});
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "11_deep_sea_submersible_ecosystem.mp4";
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

        // Descriptors & Layout
        VkDescriptorSetLayoutBinding binds[2]{
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
        };
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, binds};
        VkDescriptorSetLayout dsl;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule fullVert = createShaderModule(ctx.device, shaderDir + "/fullscreen.vert.spv");
        VkShaderModule skyFrag = createShaderModule(ctx.device, shaderDir + "/sub_sky.frag.spv");
        VkShaderModule sVert = createShaderModule(ctx.device, shaderDir + "/sub_shadow.vert.spv");
        VkShaderModule mVert = createShaderModule(ctx.device, shaderDir + "/sub_scene.vert.spv");
        VkShaderModule mFrag = createShaderModule(ctx.device, shaderDir + "/sub_scene.frag.spv");
        VkShaderModule pVert = createShaderModule(ctx.device, shaderDir + "/sub_particle.vert.spv");
        VkShaderModule pFrag = createShaderModule(ctx.device, shaderDir + "/sub_particle.frag.spv");

        VkVertexInputBindingDescription vib{0, sizeof(SceneVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription via[3]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(SceneVertex, pos)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(SceneVertex, normal)},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SceneVertex, colorTag)}
        };
        VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 3, via};
        VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipeline shadowPipe, skyPipe, scenePipe, partPipe;
        {
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, sVert, "main", nullptr};
            VkViewport vp{0, 0, static_cast<float>(SHADOW_SIZE), static_cast<float>(SHADOW_SIZE), 0, 1};
            VkRect2D sc{{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE;
            rs.depthBiasEnable = VK_TRUE; rs.depthBiasConstantFactor = 1.5f; rs.depthBiasSlopeFactor = 1.75f; rs.lineWidth = 1.0f;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 1; gpci.pStages = &st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = shadowRP;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &shadowPipe));
        }
        {
            VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
            VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
            VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
            VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};

            // Sky Pipe
            VkPipelineShaderStageCreateInfo skSt[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, fullVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, skyFrag, "main", nullptr}
            };
            VkPipelineVertexInputStateCreateInfo emptyVis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineDepthStencilStateCreateInfo noDs{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            VkGraphicsPipelineCreateInfo skci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            skci.stageCount = 2; skci.pStages = skSt; skci.pVertexInputState = &emptyVis; skci.pInputAssemblyState = &ias;
            skci.pViewportState = &vps; skci.pRasterizationState = &rs; skci.pMultisampleState = &ms;
            skci.pDepthStencilState = &noDs; skci.pColorBlendState = &cb; skci.layout = layout; skci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &skci, nullptr, &skyPipe));

            // Scene Pipe
            VkPipelineShaderStageCreateInfo scSt[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mFrag, "main", nullptr}
            };
            VkGraphicsPipelineCreateInfo scci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            scci.stageCount = 2; scci.pStages = scSt; scci.pVertexInputState = &vis; scci.pInputAssemblyState = &ias;
            scci.pViewportState = &vps; scci.pRasterizationState = &rs; scci.pMultisampleState = &ms;
            scci.pDepthStencilState = &ds; scci.pColorBlendState = &cb; scci.layout = layout; scci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &scci, nullptr, &scenePipe));

            // Particle Pipe
            VkPipelineShaderStageCreateInfo pSt[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription pvib{0, sizeof(ParticleVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription pvia[2]{
                {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16}
            };
            VkPipelineVertexInputStateCreateInfo pvis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &pvib, 2, pvia};
            VkPipelineInputAssemblyStateCreateInfo pias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
            VkPipelineDepthStencilStateCreateInfo pds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            pds.depthTestEnable = VK_TRUE; pds.depthWriteEnable = VK_FALSE; pds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            VkPipelineColorBlendAttachmentState pcba{};
            pcba.blendEnable = VK_TRUE; pcba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; pcba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            pcba.colorBlendOp = VK_BLEND_OP_ADD; pcba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; pcba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            pcba.alphaBlendOp = VK_BLEND_OP_ADD; pcba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo pcb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &pcba};
            VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            pci.stageCount = 2; pci.pStages = pSt; pci.pVertexInputState = &pvis; pci.pInputAssemblyState = &pias;
            pci.pViewportState = &vps; pci.pRasterizationState = &rs; pci.pMultisampleState = &ms;
            pci.pDepthStencilState = &pds; pci.pColorBlendState = &pcb; pci.layout = layout; pci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &partPipe));
        }

        // Build Deep-Sea Ecosystem Geometry
        std::mt19937 rng(888);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u11(-1.0f, 1.0f);

        std::vector<SceneVertex> verts;
        std::vector<uint32_t> inds;

        // 1. Periodic Rocky Basalt Seabed Terrain (PERIOD_L = 36.0 along Z for seamless S-curve flight)
        constexpr float PERIOD_L = 36.0f;
        auto seabedH = [](float x, float z) {
            float kz = z * (2.0f * PI / PERIOD_L);
            float ridge = 0.65f * std::sin(x * 0.24f) * std::cos(kz * 2.0f) +
                          0.32f * std::sin(x * 0.55f + kz * 3.0f) +
                          0.18f * std::cos(x * 1.1f - kz * 5.0f);
            // Slight canyon depression along the S-curve flight corridor
            float valley = -0.35f * std::exp(-x * x * 0.035f);
            return ridge + valley - 0.35f;
        };
        uint32_t envFirst = static_cast<uint32_t>(inds.size());
        constexpr int NX = 120, NZ = 220;
        float zMin = -2.2f * PERIOD_L, zMax = 0.35f * PERIOD_L;
        for (int iz = 0; iz <= NZ; ++iz) {
            float z = zMin + (static_cast<float>(iz) / NZ) * (zMax - zMin);
            for (int ix = 0; ix <= NX; ++ix) {
                float x = -20.0f + (static_cast<float>(ix) / NX) * 40.0f;
                float h = seabedH(x, z);
                float eps = 0.08f;
                Vec3 n = normalize({h - seabedH(x + eps, z), eps, h - seabedH(x, z + eps)});
                float rockVar = 0.5f + 0.5f * std::sin(x * 1.3f + z * (2.0f * PI / PERIOD_L) * 6.0f);
                Vec3 rCol{0.18f + 0.12f * rockVar, 0.20f + 0.10f * rockVar, 0.22f + 0.08f * rockVar};
                verts.push_back({{x, h, z}, n, {rCol.x, rCol.y, rCol.z, 0.0f}});
            }
        }
        for (int iz = 0; iz < NZ; ++iz) {
            for (int ix = 0; ix < NX; ++ix) {
                uint32_t a = iz * (NX + 1) + ix;
                uint32_t b = a + 1, c = a + (NX + 1), d = c + 1;
                inds.insert(inds.end(), {a, c, b, b, c, d});
            }
        }

        // 2. Hydrothermal Vent Chimneys tiled across [-2*PERIOD_L, 0)
        struct Vent { Vec3 pos; float height; };
        std::vector<Vent> baseVents = {
            {{-1.6f, 0.0f,  -7.5f}, 2.15f},
            {{ 2.2f, 0.0f, -12.0f}, 1.85f},
            {{-3.8f, 0.0f, -19.5f}, 2.35f},
            {{ 1.4f, 0.0f, -24.5f}, 1.95f},
            {{-2.0f, 0.0f, -31.0f}, 2.05f},
            {{ 5.8f, 0.0f,  -9.0f}, 1.75f},
            {{-6.2f, 0.0f, -27.0f}, 2.10f}
        };
        std::vector<Vent> vents;
        for (int rep = 0; rep < 2; ++rep) {
            float zOff = -rep * PERIOD_L;
            for (auto v : baseVents) {
                v.pos.z += zOff;
                v.pos.y = seabedH(v.pos.x, v.pos.z) - 0.2f;
                constexpr int V_RINGS = 12, V_SEGS = 16;
                uint32_t vBase = static_cast<uint32_t>(verts.size());
                for (int ir = 0; ir <= V_RINGS; ++ir) {
                    float tv = static_cast<float>(ir) / V_RINGS;
                    float cy = v.pos.y + tv * v.height;
                    float baseR = 0.62f * (1.0f - 0.58f * tv);
                    for (int is = 0; is <= V_SEGS; ++is) {
                        float ang = (static_cast<float>(is) / V_SEGS) * 2.0f * PI;
                        float crag = 1.0f + 0.16f * std::sin(ang * 4.0f + tv * 7.0f) + 0.08f * std::cos(ang * 7.0f - tv * 5.0f);
                        float rr = baseR * crag;
                        Vec3 n = normalize(Vec3{std::cos(ang), 0.28f, std::sin(ang)});
                        verts.push_back({{v.pos.x + rr * std::cos(ang), cy, v.pos.z + rr * std::sin(ang)}, n, {0.22f, 0.19f, 0.17f, 1.0f}});
                    }
                }
                int stride = V_SEGS + 1;
                for (int ir = 0; ir < V_RINGS; ++ir) {
                    for (int is = 0; is < V_SEGS; ++is) {
                        uint32_t a = vBase + ir * stride + is;
                        uint32_t b = a + stride;
                        inds.insert(inds.end(), {a, b, a + 1, a + 1, b, b + 1});
                    }
                }
                v.pos.y += v.height;
                vents.push_back(v);
            }
        }

        // 3. 550 Tube Worms & Deep-Sea Sea Pens scattered across the seabed & tiled over PERIOD_L
        struct WormSeed { float x, z, h, lx, lz; int colorIdx; };
        std::vector<WormSeed> wormSeeds(550);
        for (int i = 0; i < 550; ++i) {
            float x, z;
            if (i < 220) {
                const auto& bv = baseVents[i % baseVents.size()];
                float a = u01(rng) * 2.0f * PI;
                float r = 0.85f + u01(rng) * 3.2f;
                x = bv.pos.x + r * std::cos(a);
                z = std::fmod(bv.pos.z + r * std::sin(a) - PERIOD_L, PERIOD_L); // keep in [-PERIOD_L, 0)
                if (z > 0.0f) z -= PERIOD_L;
            } else {
                x = u11(rng) * 14.5f;
                z = -u01(rng) * PERIOD_L;
            }
            wormSeeds[i] = {x, z, 0.42f + u01(rng) * 0.78f, u11(rng) * 0.22f, u11(rng) * 0.22f, i};
        }
        for (int rep = 0; rep < 2; ++rep) {
            float zOff = -rep * PERIOD_L;
            for (const auto& ws : wormSeeds) {
                float x = ws.x, z = ws.z + zOff;
                float y = seabedH(x, z) - 0.05f;
                Vec3 p0{x, y, z};
                Vec3 p1{x + ws.lx * 0.4f, y + ws.h * 0.42f, z + ws.lz * 0.4f};
                Vec3 p2{x + ws.lx * 0.85f, y + ws.h * 0.76f, z + ws.lz * 0.85f};
                Vec3 p3{x + ws.lx, y + ws.h, z + ws.lz};
                addTaperedTube(verts, inds, p0, p1, 0.042f, 0.038f, {0.74f, 0.72f, 0.66f}, 2.0f, 6);
                addTaperedTube(verts, inds, p1, p2, 0.038f, 0.034f, {0.78f, 0.76f, 0.71f}, 2.0f, 6);
                Vec3 plumeCol = (ws.colorIdx % 6 == 0) ? Vec3{0.92f, 0.45f, 0.16f} :
                                (ws.colorIdx % 7 == 0) ? Vec3{0.68f, 0.25f, 0.62f} : Vec3{0.82f, 0.11f, 0.17f};
                addTaperedTube(verts, inds, p2, p3, 0.046f, 0.026f, plumeCol, 2.0f, 6);
            }
        }
        MeshSlice envSlice{envFirst, static_cast<uint32_t>(inds.size()) - envFirst};

        // 4. Streamlined 3D Fish Mesh
        MeshSlice fishSlice = buildFishMesh(verts, inds);

        VkBuffer vb, ib, uboBuf;
        VkDeviceMemory vbMem, ibMem, uboMem;
        createBuffer(ctx.device, ctx.physDev, verts.size() * sizeof(SceneVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vb, vbMem);
        createBuffer(ctx.device, ctx.physDev, inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ib, ibMem);
        createBuffer(ctx.device, ctx.physDev, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, uboBuf, uboMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, vbMem, 0, verts.size() * sizeof(SceneVertex), 0, &ptr); std::memcpy(ptr, verts.data(), verts.size() * sizeof(SceneVertex)); vkUnmapMemory(ctx.device, vbMem);
        vkMapMemory(ctx.device, ibMem, 0, inds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, inds.data(), inds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, ibMem);
        SceneUBO* ubo = nullptr;
        vkMapMemory(ctx.device, uboMem, 0, sizeof(SceneUBO), 0, reinterpret_cast<void**>(&ubo));

        // 5. Particles: 1,800 Vent Plumes + 1,700 Marine Snow
        constexpr uint32_t NUM_PARTICLES = 3500;
        std::vector<ParticleVertex> pVerts(NUM_PARTICLES);
        for (uint32_t i = 0; i < 1800; ++i) {
            const auto& v = vents[i % vents.size()];
            Vec3 p{v.pos.x + u11(rng) * 0.18f, v.pos.y, v.pos.z + u11(rng) * 0.18f};
            bool isEmber = (i % 4 == 0);
            Vec3 c = isEmber ? Vec3{1.0f, 0.55f, 0.15f} : Vec3{0.35f, 0.42f, 0.48f};
            pVerts[i] = {{p.x, p.y, p.z, isEmber ? 0.7f : 1.3f}, {c.x, c.y, c.z, 1.0f + u01(rng)}};
        }
        for (uint32_t i = 1800; i < NUM_PARTICLES; ++i) {
            Vec3 p{u11(rng) * 14.0f, u01(rng) * 5.8f - 0.2f, -u01(rng) * PERIOD_L};
            pVerts[i] = {{p.x, p.y, p.z, 0.45f + u01(rng) * 0.9f}, {0.65f, 0.88f, 1.0f, 0.0f}};
        }
        VkBuffer pVB; VkDeviceMemory pVBMem;
        createBuffer(ctx.device, ctx.physDev, pVerts.size() * sizeof(ParticleVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pVB, pVBMem);
        vkMapMemory(ctx.device, pVBMem, 0, pVerts.size() * sizeof(ParticleVertex), 0, &ptr); std::memcpy(ptr, pVerts.data(), pVerts.size() * sizeof(ParticleVertex)); vkUnmapMemory(ctx.device, pVBMem);

        // Descriptors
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

        // 6. Sparse 18 Deep-Sea Fish appearing occasionally along the [-PERIOD_L, 0) corridor (tiled x2)
        struct FishSim {
            Vec3 home;
            Vec3 amp;
            Vec3 freqInt;
            Vec3 phaseOff;
            float scale;
            Vec3 col;
        };
        std::vector<FishSim> fishes(36);
        for (int i = 0; i < 18; ++i) {
            bool isAbyssalBlue = (i % 3 == 0);
            Vec3 c = isAbyssalBlue ? Vec3{0.42f, 0.56f, 0.72f} : Vec3{0.58f, 0.65f, 0.74f};
            Vec3 home{u11(rng) * 6.5f, 1.1f + u01(rng) * 2.4f, -((i + 0.5f) / 18.0f) * PERIOD_L};
            Vec3 amp{1.4f + u01(rng) * 1.8f, 0.25f + u01(rng) * 0.45f, 1.2f + u01(rng) * 1.6f};
            Vec3 freq{1.0f, static_cast<float>(1 + (i % 2)), 1.0f};
            Vec3 ph{u01(rng) * 2.0f * PI, u01(rng) * 2.0f * PI, u01(rng) * 2.0f * PI};
            float sc = 0.65f + u01(rng) * 0.45f;
            fishes[i]      = {home, amp, freq, ph, sc, c};
            fishes[i + 18] = {{home.x, home.y, home.z - PERIOD_L}, amp, freq, ph, sc, c};
        }

        auto evalFishPos = [](const FishSim& fi, float phase) -> Vec3 {
            return {
                fi.home.x + fi.amp.x * std::sin(fi.freqInt.x * phase + fi.phaseOff.x),
                fi.home.y + fi.amp.y * std::sin(fi.freqInt.y * phase + fi.phaseOff.y),
                fi.home.z + fi.amp.z * std::cos(fi.freqInt.z * phase + fi.phaseOff.z)
            };
        };

        constexpr uint32_t TOTAL_FRAMES = 840; // 14 seconds @ 60fps slow S-curve seabed scan
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float u = static_cast<float>(f) / TOTAL_FRAMES;
            float phase = u * 2.0f * PI;

            // Slow S-curve submarine flight scanning the seabed + gentle Zoom In/Out
            float camZ = -u * PERIOD_L;
            float camX = 2.35f * std::sin(phase);
            float camY = 2.65f + 0.35f * std::cos(phase * 2.0f);
            Vec3 camPos{camX, camY, camZ};

            float zoomWave = 0.5f - 0.5f * std::cos(phase * 2.0f);
            float fovDeg = 54.0f - 18.0f * zoomWave; // 54° wide scan -> 36° close-up inspection

            Vec3 camTarget{camX * 0.55f + 0.9f * std::sin(phase * 2.0f), 0.72f, camZ - 6.2f};

            Vec3 fwd = normalize(camTarget - camPos);
            Vec3 right = normalize(cross(fwd, {0, 1, 0}));
            Vec3 up = cross(right, fwd);

            // Submarine mounted spotlight sweeping gently left & right across the seabed
            Vec3 spotPos = camPos + right * 0.55f - up * 0.25f;
            Vec3 spotTarget = camTarget + right * (2.1f * std::sin(phase * 3.0f));
            Vec3 spotDir = normalize(spotTarget - spotPos);

            Mat4 view = lookAt(camPos, camTarget, {0, 1, 0});
            Mat4 proj = perspectiveVK(fovDeg * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 65.0f);
            Mat4 lightView = lookAt(spotPos, spotTarget, {0, 1, 0});
            Mat4 lightProj = perspectiveVK(48.0f * PI / 180.0f, 1.0f, 0.4f, 35.0f);

            ubo->viewProj = proj * view;
            ubo->lightViewProj = lightProj * lightView;
            ubo->camPosPhase = {camPos.x, camPos.y, camPos.z, phase};
            ubo->spotPos = {spotPos.x, spotPos.y, spotPos.z, 1.0f};
            ubo->spotDirCos = {spotDir.x, spotDir.y, spotDir.z, std::cos(24.0f * PI / 180.0f)};
            ubo->spotColorGain = {0.82f, 0.95f, 1.00f, 7.5f};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(ctx.cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &descSet, 0, nullptr);

            // Pass 1: Spotlight Shadow Map
            VkClearValue sClr{}; sClr.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo srp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadowRP, shadowFB, {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}}, 1, &sClr};
            vkCmdBeginRenderPass(ctx.cmd, &srp, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipe);

            Push envPush{Mat4::identity(), {1, 1, 1, -1.0f}};
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &envPush);
            vkCmdDrawIndexed(ctx.cmd, envSlice.indexCount, 1, envSlice.firstIndex, 0, 0);

            for (const auto& fi : fishes) {
                Vec3 pos = evalFishPos(fi, phase);
                Vec3 toCam = pos - camPos;
                float dCam = std::sqrt(dot(toCam, toCam));
                if (dCam < 2.2f) pos = camPos + normalize(toCam) * 2.2f;

                Vec3 nextPos = evalFishPos(fi, phase + 0.01f);
                Vec3 vel = normalize(nextPos - pos);
                float yaw = std::atan2(vel.x, vel.z);
                float pitch = -std::asin(std::max(-0.95f, std::min(0.95f, vel.y)));
                Mat4 m = translateM(pos) * rotateY(yaw) * rotateX(pitch) * scaleM({fi.scale, fi.scale, fi.scale});
                Push fp{m, {fi.col.x, fi.col.y, fi.col.z, 3.0f}};
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &fp);
                vkCmdDrawIndexed(ctx.cmd, fishSlice.indexCount, 1, fishSlice.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(ctx.cmd);

            // Pass 2: Main 1080p Render
            VkClearValue mClrs[2]{};
            mClrs[0].color = {{0.015f, 0.048f, 0.095f, 1.0f}};
            mClrs[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo mrp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, mClrs};
            vkCmdBeginRenderPass(ctx.cmd, &mrp, VK_SUBPASS_CONTENTS_INLINE);

            // 2a. Deep-Sea Backdrop + Volumetric Spotlight Beam
            Push skyPush{invertMat4(ubo->viewProj), {0, 0, 0, 0}};
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyPipe);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &skyPush);
            vkCmdDraw(ctx.cmd, 3, 1, 0, 0);

            // 2b. Seabed, Hydrothermal Vents, Tube Worms & Fish
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vb, &off);
            vkCmdBindIndexBuffer(ctx.cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &envPush);
            vkCmdDrawIndexed(ctx.cmd, envSlice.indexCount, 1, envSlice.firstIndex, 0, 0);

            for (const auto& fi : fishes) {
                Vec3 pos = evalFishPos(fi, phase);
                Vec3 toCam = pos - camPos;
                float dCam = std::sqrt(dot(toCam, toCam));
                if (dCam < 2.2f) pos = camPos + normalize(toCam) * 2.2f;

                Vec3 nextPos = evalFishPos(fi, phase + 0.01f);
                Vec3 vel = normalize(nextPos - pos);
                float yaw = std::atan2(vel.x, vel.z);
                float pitch = -std::asin(std::max(-0.95f, std::min(0.95f, vel.y)));
                Mat4 m = translateM(pos) * rotateY(yaw) * rotateX(pitch) * scaleM({fi.scale, fi.scale, fi.scale});
                Push fp{m, {fi.col.x, fi.col.y, fi.col.z, 3.0f}};
                vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &fp);
                vkCmdDrawIndexed(ctx.cmd, fishSlice.indexCount, 1, fishSlice.firstIndex, 0, 0);
            }

            // 2c. Vent Plumes & Spotlight-Lit Marine Snow
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, partPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &pVB, &off);
            vkCmdDraw(ctx.cmd, NUM_PARTICLES, 1, 0, 0);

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
        vkDestroyBuffer(ctx.device, pVB, nullptr); vkFreeMemory(ctx.device, pVBMem, nullptr);
        vkDestroyPipeline(ctx.device, shadowPipe, nullptr);
        vkDestroyPipeline(ctx.device, skyPipe, nullptr);
        vkDestroyPipeline(ctx.device, scenePipe, nullptr);
        vkDestroyPipeline(ctx.device, partPipe, nullptr);
        vkDestroyShaderModule(ctx.device, fullVert, nullptr);
        vkDestroyShaderModule(ctx.device, skyFrag, nullptr);
        vkDestroyShaderModule(ctx.device, sVert, nullptr);
        vkDestroyShaderModule(ctx.device, mVert, nullptr);
        vkDestroyShaderModule(ctx.device, mFrag, nullptr);
        vkDestroyShaderModule(ctx.device, pVert, nullptr);
        vkDestroyShaderModule(ctx.device, pFrag, nullptr);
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

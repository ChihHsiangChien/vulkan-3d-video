#include "vk_common.hpp"
#include <random>

struct VesselVertex {
    Vec3 pos;
    Vec3 normal;
    float u, v;
};

struct CellVertex {
    Vec3 pos;
    Vec3 normal;
};

struct CellInstance {
    Mat4 model;
    Vec4 colorType; // rgb = tint, a = 0 (RBC) or 1 (WBC)
};

struct PlasmaVertex {
    Vec4 posSize;
    Vec4 colSeed;
};

struct Push {
    Mat4 viewProj;
    Vec4 camPosPhase;
};

constexpr float PERIOD_L = 42.0f;
constexpr float VESSEL_R = 3.25f;

inline Vec3 vesselCenter(float z) {
    float a = z * (2.0f * PI / PERIOD_L);
    return {
        2.60f * std::sin(a) + 1.15f * std::sin(2.0f * a + 0.7f),
        1.65f * std::cos(a) + 0.85f * std::sin(3.0f * a - 0.4f),
        z
    };
}

inline Mat4 translateM(const Vec3& t) {
    Mat4 r = Mat4::identity();
    r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z;
    return r;
}

inline Mat4 scaleM(float s) {
    Mat4 r;
    r.m[0] = r.m[5] = r.m[10] = s; r.m[15] = 1.0f;
    return r;
}

inline Mat4 rotateX(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[5] = c; r.m[9] = -s; r.m[6] = s; r.m[10] = c;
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

void buildVesselMesh(std::vector<VesselVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int Z_SEGS = 240;
    constexpr int R_SEGS = 56;
    float zStart = -2.0f * PERIOD_L;
    float zEnd = 1.0f * PERIOD_L;

    for (int iz = 0; iz <= Z_SEGS; ++iz) {
        float v = static_cast<float>(iz) / Z_SEGS;
        float z = zStart + v * (zEnd - zStart);
        Vec3 c = vesselCenter(z);
        Vec3 cNext = vesselCenter(z + 0.05f);
        Vec3 T = normalize(cNext - c);
        Vec3 B = normalize(cross(T, {0, 1, 0}));
        Vec3 N = cross(B, T);

        for (int ir = 0; ir <= R_SEGS; ++ir) {
            float u = static_cast<float>(ir) / R_SEGS;
            float ang = u * 2.0f * PI;
            Vec3 radial = N * std::cos(ang) + B * std::sin(ang);
            Vec3 pos = c + radial * VESSEL_R;
            Vec3 inwardN = radial * -1.0f;
            verts.push_back({pos, inwardN, u, (z / PERIOD_L) * 4.0f});
        }
    }
    int stride = R_SEGS + 1;
    for (int iz = 0; iz < Z_SEGS; ++iz) {
        for (int ir = 0; ir < R_SEGS; ++ir) {
            uint32_t a = iz * stride + ir;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, d, b, d, c, b});
        }
    }
}

// Evans & Fung parametric human Red Blood Cell (Biconcave Disc)
void buildRBCMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int R_SEGS = 24;
    constexpr int A_SEGS = 40;

    auto evalRBC = [](float rNorm, float theta, float side) -> Vec3 {
        float r2 = rNorm * rNorm;
        float r4 = r2 * r2;
        float y = side * 0.45f * std::sqrt(std::max(1.0f - r2, 0.0f)) * (0.21f + 2.00f * r2 - 1.12f * r4);
        return {rNorm * std::cos(theta), y, rNorm * std::sin(theta)};
    };

    auto addHalf = [&](float side) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int ir = 0; ir <= R_SEGS; ++ir) {
            float r = static_cast<float>(ir) / R_SEGS;
            for (int ia = 0; ia <= A_SEGS; ++ia) {
                float th = (static_cast<float>(ia) / A_SEGS) * 2.0f * PI;
                Vec3 p = evalRBC(r, th, side);
                // Numerical normal
                float dr = 0.01f, da = 0.01f;
                Vec3 pr = evalRBC(std::min(r + dr, 1.0f), th, side);
                Vec3 pa = evalRBC(r, th + da, side);
                Vec3 n = (r < 0.02f) ? Vec3{0, side, 0} :
                         (r > 0.99f) ? normalize(Vec3{std::cos(th), 0.0f, std::sin(th)}) :
                         normalize(cross(pa - p, pr - p) * side);
                verts.push_back({p, n});
            }
        }
        int stride = A_SEGS + 1;
        for (int ir = 0; ir < R_SEGS; ++ir) {
            for (int ia = 0; ia < A_SEGS; ++ia) {
                uint32_t a = base + ir * stride + ia;
                uint32_t b = a + stride;
                uint32_t c = b + 1;
                uint32_t d = a + 1;
                if (side > 0) inds.insert(inds.end(), {a, d, b, d, c, b});
                else          inds.insert(inds.end(), {a, b, d, d, b, c});
            }
        }
    };
    addHalf(1.0f);
    addHalf(-1.0f);
}

// Sculpted White Blood Cell (Leukocyte) with organic microvilli ruffles
void buildWBCMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 44;
    constexpr int SLICES = 64;

    auto evalWBC = [](float phi, float th) -> Vec3 {
        Vec3 dir{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
        // Multi-frequency organic microvilli protrusions
        float b1 = std::sin(dir.x * 7.5f + 0.4f) * std::cos(dir.y * 7.5f - 0.3f) * std::sin(dir.z * 7.5f + 0.9f);
        float b2 = std::cos(dir.x * 13.0f - dir.z * 11.0f) * std::sin(dir.y * 12.0f + 0.5f);
        float r = 0.94f + 0.14f * std::abs(b1) + 0.06f * b2;
        return dir * r;
    };

    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 p = evalWBC(phi, th);
            float eps = 0.015f;
            Vec3 pPhi = evalWBC(std::min(phi + eps, PI), th);
            Vec3 pTh = evalWBC(phi, th + eps);
            Vec3 n = (i == 0) ? Vec3{0, 1, 0} : (i == STACKS) ? Vec3{0, -1, 0} : normalize(cross(pTh - p, pPhi - p));
            verts.push_back({p, n});
        }
    }
    int stride = SLICES + 1;
    for (int i = 0; i < STACKS; ++i) {
        for (int j = 0; j < SLICES; ++j) {
            uint32_t a = i * stride + j;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

struct CellSim {
    float z0;
    float rDist;
    float rAngle;
    float scale;
    float speedInt;
    float rotXInt, rotYInt, rotZInt;
    float rotOffset;
    Vec3 tint;
    float type; // 0 = RBC, 1 = WBC
};

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "05_blood_microcirculation.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";
        float durationSec = (argc > 3) ? std::stof(argv[3]) : 7.0f;

        VkOffscreenContext ctx;
        ctx.init(true);

        // 1. Vessel Mesh
        std::vector<VesselVertex> vVerts;
        std::vector<uint32_t> vInds;
        buildVesselMesh(vVerts, vInds);
        VkBuffer vVB, vIB;
        VkDeviceMemory vVBMem, vIBMem;
        createBuffer(ctx.device, ctx.physDev, vVerts.size() * sizeof(VesselVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vVB, vVBMem);
        createBuffer(ctx.device, ctx.physDev, vInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vIB, vIBMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, vVBMem, 0, vVerts.size() * sizeof(VesselVertex), 0, &ptr); std::memcpy(ptr, vVerts.data(), vVerts.size() * sizeof(VesselVertex)); vkUnmapMemory(ctx.device, vVBMem);
        vkMapMemory(ctx.device, vIBMem, 0, vInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, vInds.data(), vInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, vIBMem);

        // 2. RBC & WBC Meshes
        std::vector<CellVertex> rbcVerts, wbcVerts;
        std::vector<uint32_t> rbcInds, wbcInds;
        buildRBCMesh(rbcVerts, rbcInds);
        buildWBCMesh(wbcVerts, wbcInds);

        VkBuffer rbcVB, rbcIB, wbcVB, wbcIB;
        VkDeviceMemory rbcVBMem, rbcIBMem, wbcVBMem, wbcIBMem;
        createBuffer(ctx.device, ctx.physDev, rbcVerts.size() * sizeof(CellVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rbcVB, rbcVBMem);
        createBuffer(ctx.device, ctx.physDev, rbcInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rbcIB, rbcIBMem);
        createBuffer(ctx.device, ctx.physDev, wbcVerts.size() * sizeof(CellVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, wbcVB, wbcVBMem);
        createBuffer(ctx.device, ctx.physDev, wbcInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, wbcIB, wbcIBMem);

        vkMapMemory(ctx.device, rbcVBMem, 0, rbcVerts.size() * sizeof(CellVertex), 0, &ptr); std::memcpy(ptr, rbcVerts.data(), rbcVerts.size() * sizeof(CellVertex)); vkUnmapMemory(ctx.device, rbcVBMem);
        vkMapMemory(ctx.device, rbcIBMem, 0, rbcInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, rbcInds.data(), rbcInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, rbcIBMem);
        vkMapMemory(ctx.device, wbcVBMem, 0, wbcVerts.size() * sizeof(CellVertex), 0, &ptr); std::memcpy(ptr, wbcVerts.data(), wbcVerts.size() * sizeof(CellVertex)); vkUnmapMemory(ctx.device, wbcVBMem);
        vkMapMemory(ctx.device, wbcIBMem, 0, wbcInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, wbcInds.data(), wbcInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, wbcIBMem);

        // 3. Instance Buffer (240 RBCs + 5 WBCs)
        constexpr uint32_t NUM_RBC = 240;
        constexpr uint32_t NUM_WBC = 5;
        constexpr uint32_t TOTAL_CELLS = NUM_RBC + NUM_WBC;
        std::vector<CellSim> sims(TOTAL_CELLS);
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        for (uint32_t i = 0; i < TOTAL_CELLS; ++i) {
            bool isWBC = (i >= NUM_RBC);
            sims[i] = {
                u01(rng) * PERIOD_L,
                0.25f + std::sqrt(u01(rng)) * 2.15f,
                u01(rng) * 2.0f * PI,
                isWBC ? (0.48f + u01(rng) * 0.14f) : (0.36f + u01(rng) * 0.12f),
                isWBC ? 1.0f : static_cast<float>(1 + (i % 2)),
                static_cast<float>(1 + (i % 2)),
                static_cast<float>(1 + ((i + 1) % 3)),
                static_cast<float>(1 + (i % 2)),
                u01(rng) * 2.0f * PI,
                isWBC ? Vec3{1, 1, 1} : Vec3{0.88f + 0.15f * u01(rng), 0.75f + 0.25f * u01(rng), 0.75f + 0.25f * u01(rng)},
                isWBC ? 1.0f : 0.0f
            };
        }

        VkBuffer instBuf;
        VkDeviceMemory instMem;
        createBuffer(ctx.device, ctx.physDev, TOTAL_CELLS * sizeof(CellInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, instBuf, instMem);
        CellInstance* instMapped = nullptr;
        vkMapMemory(ctx.device, instMem, 0, TOTAL_CELLS * sizeof(CellInstance), 0, reinterpret_cast<void**>(&instMapped));

        // 4. Plasma Particles (2,500 particles)
        constexpr uint32_t NUM_PLASMA = 2500;
        std::vector<PlasmaVertex> pVerts(NUM_PLASMA);
        for (uint32_t i = 0; i < NUM_PLASMA; ++i) {
            float r = std::sqrt(u01(rng)) * 2.85f;
            float a = u01(rng) * 2.0f * PI;
            Vec3 col = (i % 4 == 0) ? Vec3{1.0f, 0.75f, 0.35f} : Vec3{1.0f, 0.35f, 0.30f};
            pVerts[i] = {{r * std::cos(a), r * std::sin(a), u01(rng) * PERIOD_L, 0.45f + u01(rng) * 0.9f},
                         {col.x, col.y, col.z, u01(rng)}};
        }
        VkBuffer pVB;
        VkDeviceMemory pVBMem;
        createBuffer(ctx.device, ctx.physDev, pVerts.size() * sizeof(PlasmaVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pVB, pVBMem);
        vkMapMemory(ctx.device, pVBMem, 0, pVerts.size() * sizeof(PlasmaVertex), 0, &ptr); std::memcpy(ptr, pVerts.data(), pVerts.size() * sizeof(PlasmaVertex)); vkUnmapMemory(ctx.device, pVBMem);

        // 5. Pipelines
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule vVert = createShaderModule(ctx.device, shaderDir + "/vessel.vert.spv");
        VkShaderModule vFrag = createShaderModule(ctx.device, shaderDir + "/vessel.frag.spv");
        VkShaderModule rVert = createShaderModule(ctx.device, shaderDir + "/rbc.vert.spv");
        VkShaderModule rFrag = createShaderModule(ctx.device, shaderDir + "/rbc.frag.spv");
        VkShaderModule pVert = createShaderModule(ctx.device, shaderDir + "/plasma.vert.spv");
        VkShaderModule pFrag = createShaderModule(ctx.device, shaderDir + "/plankton.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        // Vessel Pipeline
        VkPipeline vesselPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, vFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(VesselVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VesselVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VesselVertex, normal)},
                {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(VesselVertex, u)}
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &vesselPipe));
        }

        // Instanced RBC/WBC Pipeline
        VkPipeline cellPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, rVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, rFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib[2]{
                {0, sizeof(CellVertex), VK_VERTEX_INPUT_RATE_VERTEX},
                {1, sizeof(CellInstance), VK_VERTEX_INPUT_RATE_INSTANCE}
            };
            VkVertexInputAttributeDescription via[7]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CellVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(CellVertex, normal)},
                {2, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                {3, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                {4, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
                {5, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 48},
                {6, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 64}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 2, vib, 7, via};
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &cellPipe));
        }

        // Plasma Additive Particle Pipeline
        VkPipeline plasmaPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, pVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, pFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(PlasmaVertex), VK_VERTEX_INPUT_RATE_VERTEX};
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &plasmaPipe));
        }

        const uint32_t TOTAL_FRAMES = static_cast<uint32_t>(std::round(durationSec * FPS));
        const int PERIOD_LOOPS = std::max(1, static_cast<int>(std::round(durationSec / 7.0f)));
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float u = static_cast<float>(f) / TOTAL_FRAMES;
            float phase = u * 2.0f * PI * PERIOD_LOOPS;

            // Camera flies PERIOD_LOOPS full periods (-PERIOD_L * PERIOD_LOOPS) per loop
            float camZ = -u * PERIOD_L * PERIOD_LOOPS;
            Vec3 camPos = vesselCenter(camZ) + Vec3{0.25f * std::sin(phase), 0.15f * std::cos(phase * 2.0f), 0.0f};
            Vec3 camTarget = vesselCenter(camZ - 4.8f);
            Mat4 vpMat = perspectiveVK(58.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 55.0f) *
                         lookAt(camPos, camTarget, {0, 1, 0});

            // Update all 245 cell instance transforms seamlessly
            for (uint32_t i = 0; i < TOTAL_CELLS; ++i) {
                const auto& s = sims[i];
                float zRel = -std::fmod(s.z0 + u * PERIOD_L * s.speedInt * PERIOD_LOOPS, PERIOD_L);
                float wz = camZ + zRel;
                Vec3 c = vesselCenter(wz);
                float ang = s.rAngle + 0.35f * std::sin(phase + s.rotOffset);
                Vec3 pos{c.x + s.rDist * std::cos(ang), c.y + s.rDist * std::sin(ang), wz};

                Mat4 m = translateM(pos) *
                         rotateY(phase * s.rotYInt + s.rotOffset) *
                         rotateX(phase * s.rotXInt + s.rotOffset * 0.7f) *
                         rotateZ(phase * s.rotZInt) *
                         scaleM(s.scale);
                instMapped[i] = {m, {s.tint.x, s.tint.y, s.tint.z, s.type}};
            }

            // Tile vessel mesh every PERIOD_L so the tunnel is infinite
            float camCycle = std::floor(-camZ / PERIOD_L);
            float vesselShiftZ = -camCycle * PERIOD_L;
            Push pcVessel{vpMat, {camPos.x, camPos.y, camPos.z, vesselShiftZ}};
            Push pc{vpMat, {camPos.x, camPos.y, camPos.z, phase}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.11f, 0.008f, 0.014f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 1. Blood Vessel Tunnel
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vesselPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vVB, &off);
            vkCmdBindIndexBuffer(ctx.cmd, vIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pcVessel);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(vInds.size()), 1, 0, 0, 0);

            // 2. Instanced Red Blood Cells & White Blood Cells
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cellPipe);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pc);
            VkBuffer rbcBufs[2]{rbcVB, instBuf};
            VkDeviceSize rbcOffs[2]{0, 0};
            vkCmdBindVertexBuffers(ctx.cmd, 0, 2, rbcBufs, rbcOffs);
            vkCmdBindIndexBuffer(ctx.cmd, rbcIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(rbcInds.size()), NUM_RBC, 0, 0, 0);

            VkBuffer wbcBufs[2]{wbcVB, instBuf};
            VkDeviceSize wbcOffs[2]{0, NUM_RBC * sizeof(CellInstance)};
            vkCmdBindVertexBuffers(ctx.cmd, 0, 2, wbcBufs, wbcOffs);
            vkCmdBindIndexBuffer(ctx.cmd, wbcIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(wbcInds.size()), NUM_WBC, 0, 0, 0);

            // 3. Plasma Particles
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plasmaPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &pVB, &off);
            vkCmdDraw(ctx.cmd, NUM_PLASMA, 1, 0, 0);

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkUnmapMemory(ctx.device, instMem);
        vkDestroyBuffer(ctx.device, vVB, nullptr); vkFreeMemory(ctx.device, vVBMem, nullptr);
        vkDestroyBuffer(ctx.device, vIB, nullptr); vkFreeMemory(ctx.device, vIBMem, nullptr);
        vkDestroyBuffer(ctx.device, rbcVB, nullptr); vkFreeMemory(ctx.device, rbcVBMem, nullptr);
        vkDestroyBuffer(ctx.device, rbcIB, nullptr); vkFreeMemory(ctx.device, rbcIBMem, nullptr);
        vkDestroyBuffer(ctx.device, wbcVB, nullptr); vkFreeMemory(ctx.device, wbcVBMem, nullptr);
        vkDestroyBuffer(ctx.device, wbcIB, nullptr); vkFreeMemory(ctx.device, wbcIBMem, nullptr);
        vkDestroyBuffer(ctx.device, instBuf, nullptr); vkFreeMemory(ctx.device, instMem, nullptr);
        vkDestroyBuffer(ctx.device, pVB, nullptr); vkFreeMemory(ctx.device, pVBMem, nullptr);
        vkDestroyPipeline(ctx.device, vesselPipe, nullptr);
        vkDestroyPipeline(ctx.device, cellPipe, nullptr);
        vkDestroyPipeline(ctx.device, plasmaPipe, nullptr);
        vkDestroyShaderModule(ctx.device, vVert, nullptr);
        vkDestroyShaderModule(ctx.device, vFrag, nullptr);
        vkDestroyShaderModule(ctx.device, rVert, nullptr);
        vkDestroyShaderModule(ctx.device, rFrag, nullptr);
        vkDestroyShaderModule(ctx.device, pVert, nullptr);
        vkDestroyShaderModule(ctx.device, pFrag, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

#include "vk_common.hpp"
#include <random>

struct NeuronVertex {
    Vec3 pos;
    Vec3 normal;
    Vec4 meta; // x = firePhase (-1 = resting), y = normDist (0..1), z = partType (0=soma,1=dendrite,2=axon/node,3=myelin,4=bouton), w = seed
};

struct SparkVertex {
    Vec4 posA;    // xyz = startPos, w = size
    Vec4 posB;    // xyz = endPos (or cleftDir), w = firePhase
    Vec4 colMode; // rgb = color, w = mode (0=ambient, 1=dendrite EPSP, 2=axon AP, -1=synaptic cleft burst)
};

struct Push {
    Mat4 viewProj;
    Vec4 camPosPhase;
    Vec4 sigPosGlow;
};

void addTaperedTube(std::vector<NeuronVertex>& verts, std::vector<uint32_t>& inds,
                    const Vec3& a, const Vec3& b, float rA, float rB,
                    float firePhase, float dA, float dB, float partType, float seed, int radialSegs = 8) {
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
        verts.push_back({a + n * rA, n, {firePhase, dA, partType, seed}});
        verts.push_back({b + n * rB, n, {firePhase, dB, partType, seed}});
    }
    for (int i = 0; i < radialSegs; ++i) {
        uint32_t a0 = base + i * 2;
        uint32_t b0 = a0 + 1;
        uint32_t a1 = a0 + 2;
        uint32_t b1 = a0 + 3;
        inds.insert(inds.end(), {a0, b0, a1, b0, b1, a1});
    }
}

void addOrganicSphere(std::vector<NeuronVertex>& verts, std::vector<uint32_t>& inds,
                      const Vec3& center, float radius, float firePhase, float normDist, float partType, float seed, bool organic = false) {
    constexpr int STACKS = 16, SLICES = 24;
    uint32_t base = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            float mod = organic ? (1.0f + 0.14f * std::sin(n.x * 4.0f + seed * 6.0f) * std::cos(n.y * 4.0f) * std::sin(n.z * 4.0f)) : 1.0f;
            verts.push_back({center + n * (radius * mod), n, {firePhase, normDist, partType, seed}});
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
        std::string outPath = (argc > 1) ? argv[1] : "08_neural_synapse_impulses.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";
        float durationSec = (argc > 3) ? std::max(5.0f, std::stof(argv[3])) : 30.0f;

        VkOffscreenContext ctx;
        ctx.init(true);

        std::mt19937 rng(9001);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u11(-1.0f, 1.0f);

        std::vector<NeuronVertex> nVerts;
        std::vector<uint32_t> nInds;
        std::vector<SparkVertex> spVerts;

        // 1. Place 5 Hero Circuit Neurons (distinct cells separated by real synaptic clefts!)
        struct Soma { Vec3 pos; float seed; float radius; float firePhase; };
        std::vector<Soma> somas;
        std::vector<Vec3> heroPts;
        constexpr int NUM_HERO = 5;
        for (int i = 0; i < NUM_HERO; ++i) {
            float a = (static_cast<float>(i) / NUM_HERO) * 2.0f * PI;
            float r = 3.8f + 0.7f * std::cos(a * 2.0f);
            Vec3 p{r * std::cos(a), 1.55f * std::sin(a * 2.0f), r * std::sin(a)};
            heroPts.push_back(p);
            somas.push_back({p, static_cast<float>(i) / NUM_HERO, 0.40f, static_cast<float>(i) / NUM_HERO});
        }

        auto evalCircuit = [&](float uIn) -> Vec3 {
            float u = uIn - std::floor(uIn);
            float f = u * NUM_HERO;
            int i1 = static_cast<int>(std::floor(f)) % NUM_HERO;
            float t = f - std::floor(f);
            int i0 = (i1 + NUM_HERO - 1) % NUM_HERO;
            int i2 = (i1 + 1) % NUM_HERO;
            int i3 = (i1 + 2) % NUM_HERO;
            const Vec3& p0 = heroPts[i0];
            const Vec3& p1 = heroPts[i1];
            const Vec3& p2 = heroPts[i2];
            const Vec3& p3 = heroPts[i3];
            float t2 = t * t, t3 = t2 * t;
            return (p1 * 2.0f +
                    (p2 - p0) * t +
                    (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                    (p0 * -1.0f + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
        };

        // Helper for exact camera tracking aligned with topological conduction timing
        auto evalActiveSignalPos = [&](float uIn) -> Vec3 {
            float u = uIn - std::floor(uIn);
            float f = u * NUM_HERO;
            int i = static_cast<int>(std::floor(f)) % NUM_HERO;
            float dt = (f - std::floor(f)) / NUM_HERO; // 0.0 .. 0.20
            float uStart = static_cast<float>(i) / NUM_HERO;
            if (dt < 0.05f) {
                // Dendritic EPSP converging into Soma i
                float t = dt / 0.05f;
                return evalCircuit(uStart - 0.014f * (1.0f - t));
            } else if (dt < 0.07f) {
                // Soma integration & Axon Hillock (AIS)
                return heroPts[i];
            } else if (dt < 0.16f) {
                // Saltatory conduction along Axon i (AIS -> Bouton)
                float t = (dt - 0.07f) / 0.09f;
                return evalCircuit(uStart + 0.018f + t * 0.145f);
            } else {
                // Synaptic delay & neurotransmitter release across cleft i
                return evalCircuit(uStart + 0.168f);
            }
        };

        // Build 5 Separate Hero Axons (AIS -> Myelin Internodes + Nodes of Ranvier -> Synaptic Bouton -> Cleft -> Postsynaptic Dendrite Spine)
        for (int i = 0; i < NUM_HERO; ++i) {
            float fireP = static_cast<float>(i) / NUM_HERO;
            float nextFireP = static_cast<float>((i + 1) % NUM_HERO) / NUM_HERO;
            float uStart = static_cast<float>(i) / NUM_HERO;
            float uEnd = uStart + 1.0f / NUM_HERO;

            // Axon starts at Axon Hillock (AIS) outside Soma i, ends at Synaptic Bouton before Soma i+1
            float uAIS = uStart + 0.016f;
            float uBouton = uEnd - 0.032f;
            float uPostSpine = uEnd - 0.018f; // Clear 0.014u (~0.25 unit) synaptic cleft!
            float uNextSoma = uEnd;

            constexpr int AXON_SEGS = 45; // 5 myelin internodes (7 segs each) separated by 4 Nodes of Ranvier (2 segs each)
            Vec3 prev = evalCircuit(uAIS);
            // Tapered Axon Hillock cone from Soma to AIS
            addTaperedTube(nVerts, nInds, heroPts[i] + normalize(prev - heroPts[i]) * 0.36f, prev,
                           0.13f, 0.055f, fireP, 0.0f, 0.02f, 2.0f, 0.25f, 10);

            for (int k = 1; k <= AXON_SEGS; ++k) {
                float tPrev = static_cast<float>(k - 1) / AXON_SEGS;
                float tCur  = static_cast<float>(k) / AXON_SEGS;
                Vec3 pt = evalCircuit(uAIS + (uBouton - uAIS) * tCur);

                // Inner axon / Node of Ranvier core (partType = 2.0)
                addTaperedTube(nVerts, nInds, prev, pt, 0.052f, 0.052f, fireP, tPrev, tCur, 2.0f, 0.25f, 10);

                // Myelin sheath internodes (5 segments, leaving Nodes of Ranvier exposed at k mod 9 == 7,8)
                int mod9 = (k - 1) % 9;
                if (mod9 < 7) {
                    float rA = (mod9 == 0) ? 0.058f : 0.092f;
                    float rB = (mod9 == 6) ? 0.058f : 0.092f;
                    addTaperedTube(nVerts, nInds, prev, pt, rA, rB, fireP, tPrev, tCur, 3.0f, 0.25f, 10);
                }

                // Saltatory action potential particles along axon
                if (k % 2 == 0) {
                    spVerts.push_back({
                        {prev.x, prev.y, prev.z, 1.35f},
                        {pt.x, pt.y, pt.z, fireP},
                        {0.96f, 0.58f, 0.05f, 2.0f}
                    });
                }
                prev = pt;
            }

            // Synaptic Bouton at uBouton (partType = 4.0)
            Vec3 boutonPos = evalCircuit(uBouton);
            addOrganicSphere(nVerts, nInds, boutonPos, 0.115f, fireP, 1.0f, 4.0f, 0.5f, false);

            // Postsynaptic Dendrite Spine + Dendrite trunk into Soma (i+1) (partType = 1.0, centripetal normDist 1.0 -> 0.0)
            Vec3 spinePos = evalCircuit(uPostSpine);
            Vec3 nextSomaEdge = evalCircuit(uNextSoma - 0.008f);
            addOrganicSphere(nVerts, nInds, spinePos, 0.082f, nextFireP, 1.0f, 1.0f, 0.7f, false);
            addTaperedTube(nVerts, nInds, spinePos, nextSomaEdge, 0.048f, 0.095f, nextFireP, 1.0f, 0.0f, 1.0f, 0.7f, 8);

            // Neurotransmitter bursts strictly across THIS synaptic cleft (boutonPos -> spinePos) during dt in [0.155, 0.20]
            Vec3 cleftVec = spinePos - boutonPos;
            for (int b = 0; b < 45; ++b) {
                Vec3 jitter = Vec3{u11(rng) * 0.07f, u11(rng) * 0.07f, u11(rng) * 0.07f};
                Vec3 dir = cleftVec + jitter;
                Vec3 col = (b % 2 == 0) ? Vec3{0.22f, 0.85f, 0.90f} : Vec3{0.95f, 0.60f, 0.12f};
                spVerts.push_back({
                    {boutonPos.x + jitter.x * 0.4f, boutonPos.y + jitter.y * 0.4f, boutonPos.z + jitter.z * 0.4f, 0.85f + u01(rng) * 0.65f},
                    {dir.x, dir.y, dir.z, fireP},
                    {col.x, col.y, col.z, -1.0f}
                });
            }

            // Centripetal EPSP particles moving from spinePos -> nextSomaEdge during next neuron's dt in [0.00, 0.05]
            for (int e = 0; e < 24; ++e) {
                spVerts.push_back({
                    {spinePos.x, spinePos.y, spinePos.z, 0.95f},
                    {nextSomaEdge.x, nextSomaEdge.y, nextSomaEdge.z, nextFireP},
                    {0.20f, 0.78f, 0.88f, 1.0f}
                });
            }
        }

        // 2. Surrounding 55 background neurons (calm resting state firePhase = -1.0, except 10 directly-connected cascade neurons)
        for (int attempt = 0; attempt < 2500 && somas.size() < 60; ++attempt) {
            Vec3 p{u11(rng) * 9.5f, u11(rng) * 5.2f, u11(rng) * 9.5f};
            bool ok = true;
            for (const auto& s : somas) {
                Vec3 d = p - s.pos;
                if (std::sqrt(dot(d, d)) < 1.55f) { ok = false; break; }
            }
            for (int k = 0; ok && k < 50; ++k) {
                Vec3 hp = evalCircuit(static_cast<float>(k) / 50.0f);
                Vec3 d = p - hp;
                if (std::sqrt(dot(d, d)) < 1.35f) { ok = false; break; }
            }
            if (ok) somas.push_back({p, u01(rng), 0.24f + u01(rng) * 0.12f, -1.0f});
        }

        // 3. Grow Dendritic Trees (centripetal: normDist 0.0 at soma -> 1.0 at tips)
        auto growDendrite = [&](auto& self, const Vec3& start, const Vec3& dirIn,
                                float len, float rad, int depth, float dNorm, float fireP, float seed) -> void {
            Vec3 cur = start;
            Vec3 dir = normalize(dirIn);
            int steps = 4;
            float stepLen = len / steps;
            float curR = rad;
            float curD = dNorm;
            for (int s = 0; s < steps; ++s) {
                dir = normalize(dir + Vec3{u11(rng) * 0.32f, u11(rng) * 0.28f, u11(rng) * 0.32f});
                Vec3 next = cur + dir * stepLen;
                float nextR = curR * 0.78f;
                float nextD = std::min(1.0f, curD + 0.08f);
                addTaperedTube(nVerts, nInds, cur, next, curR, nextR, fireP, curD, nextD, 1.0f, seed, depth == 0 ? 7 : 5);
                cur = next; curR = nextR; curD = nextD;
            }
            if (depth < 2) {
                for (int c = 0; c < 2; ++c) {
                    Vec3 cDir = normalize(dir + Vec3{u11(rng) * 0.85f, u11(rng) * 0.65f, u11(rng) * 0.85f});
                    self(self, cur, cDir, len * 0.70f, curR * 0.88f, depth + 1, curD, fireP, seed);
                }
            }
        };

        for (size_t si = 0; si < somas.size(); ++si) {
            const auto& s = somas[si];
            addOrganicSphere(nVerts, nInds, s.pos, s.radius, s.firePhase, 0.0f, 0.0f, s.seed, true);
            int numDendrites = (si < NUM_HERO) ? 7 : 8;
            for (int d = 0; d < numDendrites; ++d) {
                Vec3 dir = normalize(Vec3{u11(rng), u11(rng) * 0.85f, u11(rng)});
                growDendrite(growDendrite, s.pos + dir * (s.radius * 0.65f), dir, 1.05f + u01(rng) * 0.55f, 0.072f, 0, 0.05f, s.firePhase, s.seed);
            }
        }

        // 4. Connect Background Somas with Axons stopping at a Synaptic Cleft before target Soma!
        //    Only a few directly-connected downstream neurons from Hero Neurons get triggered!
        for (size_t i = 0; i < somas.size(); ++i) {
            int links = 0;
            int maxLinks = (i < NUM_HERO) ? 2 : 3;
            for (size_t j = 0; j < somas.size() && links < maxLinks; ++j) {
                if (i == j || (i < NUM_HERO && j < NUM_HERO)) continue;
                Vec3 d = somas[j].pos - somas[i].pos;
                float dist = std::sqrt(dot(d, d));
                if (dist < 5.8f && u01(rng) < 0.42f) {
                    links++;
                    Vec3 p0 = somas[i].pos + normalize(d) * somas[i].radius;
                    // Stop 0.25 units before target soma to preserve a real synaptic cleft!
                    Vec3 p3 = somas[j].pos - normalize(d) * (somas[j].radius + 0.25f);
                    Vec3 perp = normalize(cross(d, {u11(rng), 1.0f, u11(rng)}));
                    Vec3 p1 = p0 + (p3 - p0) * 0.33f + perp * (0.55f + u11(rng) * 0.45f);
                    Vec3 p2 = p0 + (p3 - p0) * 0.66f - perp * (0.45f + u11(rng) * 0.45f);

                    // If this axon originates from a Hero Neuron, it carries that Hero Neuron's firePhase!
                    float axonFireP = (i < NUM_HERO) ? somas[i].firePhase : -1.0f;

                    constexpr int AXON_SEGS = 14;
                    Vec3 prev = p0;
                    float seed = somas[i].seed;
                    for (int k = 1; k <= AXON_SEGS; ++k) {
                        float tPrev = static_cast<float>(k - 1) / AXON_SEGS;
                        float t = static_cast<float>(k) / AXON_SEGS;
                        float it = 1.0f - t;
                        Vec3 pt = p0*(it*it*it) + p1*(3*it*it*t) + p2*(3*it*t*t) + p3*(t*t*t);
                        float rA = (k == 1) ? 0.064f : 0.028f;
                        float rB = (k == AXON_SEGS) ? 0.045f : 0.028f;
                        addTaperedTube(nVerts, nInds, prev, pt, rA, rB, axonFireP, tPrev, t, 2.0f, seed, 6);
                        prev = pt;
                    }
                    addOrganicSphere(nVerts, nInds, p3, 0.075f, axonFireP, 1.0f, 4.0f, seed, false);

                    // If triggered by Hero Neuron, add synaptic cleft burst into background neuron j
                    if (axonFireP >= 0.0f) {
                        Vec3 cleftDir = (somas[j].pos - normalize(d) * somas[j].radius) - p3;
                        for (int b = 0; b < 16; ++b) {
                            Vec3 jit = Vec3{u11(rng)*0.04f, u11(rng)*0.04f, u11(rng)*0.04f};
                            Vec3 col = (b % 2 == 0) ? Vec3{0.20f, 0.80f, 0.86f} : Vec3{0.92f, 0.56f, 0.12f};
                            spVerts.push_back({
                                {p3.x + jit.x, p3.y + jit.y, p3.z + jit.z, 0.70f + u01(rng)*0.5f},
                                {cleftDir.x + jit.x, cleftDir.y + jit.y, cleftDir.z + jit.z, axonFireP},
                                {col.x, col.y, col.z, -1.0f}
                            });
                        }
                    }
                }
            }
        }

        // 5. Subtle ambient extracellular cerebrospinal fluid particles
        for (int i = 0; i < 900; ++i) {
            Vec3 p{u11(rng) * 5.8f, u11(rng) * 3.4f, u11(rng) * 5.8f};
            Vec3 amp{0.15f + u01(rng) * 0.22f, 0.15f + u01(rng) * 0.22f, 0.15f + u01(rng) * 0.22f};
            spVerts.push_back({
                {p.x, p.y, p.z, 0.40f + u01(rng) * 0.60f},
                {amp.x, amp.y, amp.z, u01(rng)},
                {0.08f, 0.24f, 0.34f, 0.0f}
            });
        }

        const uint32_t TOTAL_SPARKS = static_cast<uint32_t>(spVerts.size());
        std::cout << "[Neural] Built " << somas.size() << " neurons, " << nVerts.size() << " vertices, " << TOTAL_SPARKS << " sparks\n";

        VkBuffer nVB, nIB, spVB;
        VkDeviceMemory nVBMem, nIBMem, spVBMem;
        createBuffer(ctx.device, ctx.physDev, nVerts.size() * sizeof(NeuronVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, nVB, nVBMem);
        createBuffer(ctx.device, ctx.physDev, nInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, nIB, nIBMem);
        createBuffer(ctx.device, ctx.physDev, spVerts.size() * sizeof(SparkVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, spVB, spVBMem);

        void* ptr = nullptr;
        vkMapMemory(ctx.device, nVBMem, 0, nVerts.size() * sizeof(NeuronVertex), 0, &ptr); std::memcpy(ptr, nVerts.data(), nVerts.size() * sizeof(NeuronVertex)); vkUnmapMemory(ctx.device, nVBMem);
        vkMapMemory(ctx.device, nIBMem, 0, nInds.size() * sizeof(uint32_t), 0, &ptr); std::memcpy(ptr, nInds.data(), nInds.size() * sizeof(uint32_t)); vkUnmapMemory(ctx.device, nIBMem);
        vkMapMemory(ctx.device, spVBMem, 0, spVerts.size() * sizeof(SparkVertex), 0, &ptr); std::memcpy(ptr, spVerts.data(), spVerts.size() * sizeof(SparkVertex)); vkUnmapMemory(ctx.device, spVBMem);

        // Pipelines
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule bgVertMod = createShaderModule(ctx.device, shaderDir + "/fullscreen.vert.spv");
        VkShaderModule bgFragMod = createShaderModule(ctx.device, shaderDir + "/brain_bg.frag.spv");
        VkShaderModule nVertMod = createShaderModule(ctx.device, shaderDir + "/neuron.vert.spv");
        VkShaderModule nFragMod = createShaderModule(ctx.device, shaderDir + "/neuron.frag.spv");
        VkShaderModule sVertMod = createShaderModule(ctx.device, shaderDir + "/synapse_spark.vert.spv");
        VkShaderModule sFragMod = createShaderModule(ctx.device, shaderDir + "/plankton.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        VkPipeline bgPipe, neuronPipe, sparkPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, bgVertMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, bgFragMod, "main", nullptr}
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
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, nVertMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, nFragMod, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(NeuronVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(NeuronVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(NeuronVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(NeuronVertex, meta)}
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &neuronPipe));
        }
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, sVertMod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, sFragMod, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(SparkVertex), VK_VERTEX_INPUT_RATE_VERTEX};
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &sparkPipe));
        }

        const uint32_t TOTAL_FRAMES = static_cast<uint32_t>(std::round(durationSec * 60.0f));
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float u = static_cast<float>(f) / TOTAL_FRAMES;
            float phase = u * 2.0f * PI;

            Vec3 sigPos = evalActiveSignalPos(u);
            Vec3 camBase = evalCircuit(u - 0.062f);
            Vec3 radialOut = normalize(Vec3{camBase.x, 0.0f, camBase.z});
            Vec3 camUp{0.0f, 1.0f, 0.0f};
            Vec3 camPos = camBase + radialOut * (1.25f + 0.25f * std::cos(phase * 4.0f)) + camUp * (0.78f + 0.28f * std::sin(phase * 6.0f));
            Vec3 camTarget = evalCircuit(u + 0.015f);

            Mat4 vpMat = perspectiveVK(58.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 60.0f) *
                         lookAt(camPos, camTarget, {0, 1, 0});
            Push pc{vpMat, {camPos.x, camPos.y, camPos.z, phase}, {sigPos.x, sigPos.y, sigPos.z, 1.0f}};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            VkClearValue clears[2]{};
            clears[0].color = {{0.006f, 0.012f, 0.024f, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer, {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 0. Intracerebral Tissue Background
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bgPipe);
            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push), &pc);
            vkCmdDraw(ctx.cmd, 3, 1, 0, 0);

            // 1. 3D Neuron Network (with Synaptic Clefts, Myelin Sheaths, Nodes of Ranvier)
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, neuronPipe);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &nVB, &off);
            vkCmdBindIndexBuffer(ctx.cmd, nIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(nInds.size()), 1, 0, 0, 0);

            // 2. Causal Action Potential & Synaptic Cleft Sparks
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sparkPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &spVB, &off);
            vkCmdDraw(ctx.cmd, TOTAL_SPARKS, 1, 0, 0);

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg failed");
        vkDeviceWaitIdle(ctx.device);
        vkDestroyBuffer(ctx.device, nVB, nullptr); vkFreeMemory(ctx.device, nVBMem, nullptr);
        vkDestroyBuffer(ctx.device, nIB, nullptr); vkFreeMemory(ctx.device, nIBMem, nullptr);
        vkDestroyBuffer(ctx.device, spVB, nullptr); vkFreeMemory(ctx.device, spVBMem, nullptr);
        vkDestroyPipeline(ctx.device, bgPipe, nullptr);
        vkDestroyPipeline(ctx.device, neuronPipe, nullptr);
        vkDestroyPipeline(ctx.device, sparkPipe, nullptr);
        vkDestroyShaderModule(ctx.device, bgVertMod, nullptr);
        vkDestroyShaderModule(ctx.device, bgFragMod, nullptr);
        vkDestroyShaderModule(ctx.device, nVertMod, nullptr);
        vkDestroyShaderModule(ctx.device, nFragMod, nullptr);
        vkDestroyShaderModule(ctx.device, sVertMod, nullptr);
        vkDestroyShaderModule(ctx.device, sFragMod, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

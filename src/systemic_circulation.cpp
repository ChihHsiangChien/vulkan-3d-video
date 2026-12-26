#include "vk_common.hpp"
#include <algorithm>
#include <array>
#include <random>

// ============================================================================
// Vertex, Instance & Push Constant Structures (matched to sys_*.vert/frag)
// ============================================================================

struct SysVesselVertex {
    Vec3 pos;
    Vec4 centerMask; // xyz = centerline pos, w = radialAnimMask (0..1)
    Vec3 normal;
    Vec4 meta;       // x = u, y = arcS, z = zoneParam, w = localOxy
};

struct SysValveVertex {
    Vec3 pos;
    Vec3 normal;
    Vec4 meta;       // x = u, y = v, z = matType (0=leaflet, 1=chorda, 2=muscle), w = localOxy
};

struct CellVertex {
    Vec3 pos;
    Vec3 normal;
};

struct SysCellInstance {
    Mat4 model;
    Vec4 params;     // x = oxyLevel, y = deform, z = cellType (0=RBC, 0.5=Hero, 1=WBC, 2=Platelet) or extraType, w = seed
};

struct SysParticleVertex {
    Vec4 posSize;    // xyz = worldPos, w = size
    Vec4 colAlpha;   // rgb = color, a = alpha
};

struct ScenePush {
    Mat4 viewProj;
    Vec4 camPosTime;   // xyz = camPos, w = timeSec
    Vec4 envParams;    // x = oxyEnv, y = lvSystole, z = fadeAlpha, w = fogDensity
    Vec4 pulseParams;  // x = beatPhase, y = raSystole, z = sAortaStart, w = capGlow
};

// ============================================================================
// Math Helpers
// ============================================================================

inline float clampf(float x, float a, float b) { return std::max(a, std::min(b, x)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline Vec3 lerpV(const Vec3& a, const Vec3& b, float t) {
    return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t)};
}
inline float lengthV(const Vec3& v) { return std::sqrt(dot(v, v)); }

inline float wrapAngle(float a) {
    while (a > PI) a -= 2.0f * PI;
    while (a < -PI) a += 2.0f * PI;
    return a;
}

inline Mat4 makeBasisTransform(const Vec3& pos, const Vec3& X, const Vec3& Y, const Vec3& Z, float scale) {
    Mat4 r{};
    r.m[0] = X.x * scale; r.m[1] = X.y * scale; r.m[2] = X.z * scale;  r.m[3] = 0.0f;
    r.m[4] = Y.x * scale; r.m[5] = Y.y * scale; r.m[6] = Y.z * scale;  r.m[7] = 0.0f;
    r.m[8] = Z.x * scale; r.m[9] = Z.y * scale; r.m[10] = Z.z * scale; r.m[11] = 0.0f;
    r.m[12] = pos.x;      r.m[13] = pos.y;      r.m[14] = pos.z;       r.m[15] = 1.0f;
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

// ============================================================================
// Anatomical Landmark Constants (Arc-Length Coordinates s in [-8, 282])
// ============================================================================

constexpr float S_MIN          = -8.0f;   // Closed Left Ventricular apex
constexpr float S_AORTIC_VALVE = 24.0f;   // Aortic Semilunar Valve annulus
constexpr float S_AORTA_START  = 28.0f;
constexpr float S_CAP_START    = 152.0f;  // Single-file Capillary entrance
constexpr float S_CAP_END      = 168.0f;  // Single-file Capillary exit (16.0 units over 10.5s = 1.52 u/s!)
constexpr float S_RA_START     = 236.0f;  // Right Atrium entrance (68.0 units of spacious slow venous return over 14.0s!)
constexpr float S_TRICUSPID    = 252.0f;  // Tricuspid (AV) Valve annulus
constexpr float S_MAX          = 282.0f;  // Closed Right Ventricular apex

struct BranchSpec {
    float s;
    float theta;
    float radius;
    float length;
    bool isDiverging;
};

static const std::array<BranchSpec, 8> BRANCHES = {{
    // 4 Arterial Diverging Y-Bifurcations (main route turns ~34 deg in exact opposite direction!)
    {64.0f,   0.65f, 2.15f, 26.0f, true},
    {90.0f,  -2.45f, 1.72f, 24.0f, true},
    {116.0f,  2.35f, 1.32f, 22.0f, true},
    {138.0f, -0.78f, 0.96f, 20.0f, true},
    // 4 Spacious Venous Converging Tributaries (Venule -> Medium Vein -> Large Vein -> Vena Cava)
    {176.0f,  1.95f, 1.05f, 22.0f, false},
    {190.0f, -1.20f, 1.72f, 24.0f, false},
    {208.5f,  0.85f, 2.30f, 26.0f, false},
    {227.5f, -2.25f, 2.85f, 28.0f, false}
}};

constexpr float S_VENOUS_VALVE_1 = 199.0f;
constexpr float S_VENOUS_VALVE_2 = 218.5f;

// ============================================================================
// Arc-Length Parameterized 3D Centerline + Parallel-Transport (Bishop) Frame
// ============================================================================

struct SplineSample {
    float s;
    Vec3 pos;
    Vec3 T, N, B;
    float radius;
    float zone;
    float oxy;
};

float evalAnatomicalRadius(float s) {
    if (s < 0.0f) {
        float t = clampf((s - S_MIN) / (0.0f - S_MIN), 0.0f, 1.0f);
        return 8.4f * std::sqrt(t);
    }
    if (s < S_AORTIC_VALVE) {
        float t = smoothstepf(2.0f, S_AORTIC_VALVE - 1.2f, s);
        float sinus = 0.35f * std::exp(-std::pow((s - (S_AORTIC_VALVE + 1.5f)) / 2.2f, 2.0f));
        return lerpf(8.4f, 3.95f, t) + sinus;
    }
    if (s < S_CAP_START + 0.2f) {
        float r = 4.20f;
        r = lerpf(r, 3.45f, smoothstepf(62.0f, 72.0f, s));
        r = lerpf(r, 2.75f, smoothstepf(88.0f, 98.0f, s));
        r = lerpf(r, 2.10f, smoothstepf(114.0f, 124.0f, s));
        r = lerpf(r, 1.50f, smoothstepf(136.0f, 143.5f, s));
        r = lerpf(r, 0.52f, smoothstepf(145.5f, S_CAP_START + 0.2f, s));
        return r;
    }
    if (s <= S_CAP_END) {
        return 0.52f;
    }
    if (s < S_RA_START) {
        float r = 0.52f;
        r = lerpf(r, 2.05f, smoothstepf(S_CAP_END, 179.0f, s));
        r = lerpf(r, 3.40f, smoothstepf(184.0f, 194.5f, s));
        r = lerpf(r, 4.75f, smoothstepf(203.5f, 213.5f, s));
        r = lerpf(r, 6.10f, smoothstepf(222.5f, 232.0f, s));
        return r;
    }
    if (s < S_TRICUSPID) {
        float expandRA = smoothstepf(S_RA_START - 1.0f, S_RA_START + 5.0f, s);
        float toValve  = smoothstepf(S_TRICUSPID - 4.8f, S_TRICUSPID, s);
        float r = lerpf(6.10f, 7.80f, expandRA);
        return lerpf(r, 5.20f, toValve);
    }
    float expandRV = smoothstepf(S_TRICUSPID, S_TRICUSPID + 5.0f, s);
    float rRV = lerpf(5.20f, 8.30f, expandRV);
    if (s > S_MAX - 8.0f) {
        float tApex = clampf((S_MAX - s) / 8.0f, 0.0f, 1.0f);
        rRV *= std::sqrt(tApex);
    }
    return rRV;
}

float evalZoneParam(float s) {
    if (s < S_AORTIC_VALVE) return clampf((s - S_MIN) / (S_AORTIC_VALVE - S_MIN), 0.0f, 0.999f);
    if (s < S_CAP_START)    return 1.0f + clampf((s - S_AORTIC_VALVE) / (S_CAP_START - S_AORTIC_VALVE), 0.0f, 0.999f);
    if (s <= S_CAP_END)     return 2.0f + clampf((s - S_CAP_START) / (S_CAP_END - S_CAP_START), 0.0f, 0.999f);
    if (s < S_RA_START)     return 3.0f + clampf((s - S_CAP_END) / (S_RA_START - S_CAP_END), 0.0f, 0.999f);
    if (s < S_TRICUSPID)    return 4.0f + clampf((s - S_RA_START) / (S_TRICUSPID - S_RA_START), 0.0f, 0.999f);
    return 5.0f + clampf((s - S_TRICUSPID) / (S_MAX - S_TRICUSPID), 0.0f, 1.0f);
}

float evalOxygenLevel(float s) {
    return 1.0f - smoothstepf(S_CAP_START + 0.5f, S_CAP_END - 0.5f, s);
}

struct CirculationSpline {
    static constexpr float DS = 0.05f;
    std::vector<SplineSample> table;
    float sMin = S_MIN;
    float sMax = S_MAX;

    void build() {
        int nSamples = static_cast<int>(std::round((sMax - sMin) / DS)) + 1;
        table.resize(nSamples);

        Vec3 P{0.0f, 0.0f, -sMin};
        Vec3 T{0.0f, 0.0f, -1.0f};
        Vec3 N{0.0f, 1.0f, 0.0f};
        Vec3 B{1.0f, 0.0f, 0.0f};

        auto gauss = [](float x, float mu, float sig) {
            float d = (x - mu) / sig;
            return std::exp(-0.5f * d * d) / (2.50662827f * sig);
        };

        for (int i = 0; i < nSamples; ++i) {
            float s = sMin + i * DS;
            table[i].s = s;
            table[i].pos = P;
            table[i].T = T;
            table[i].N = N;
            table[i].B = B;
            table[i].radius = evalAnatomicalRadius(s);
            table[i].zone = evalZoneParam(s);
            table[i].oxy = evalOxygenLevel(s);

            float kN = 0.013f * std::sin(s * 0.055f + 0.4f);
            float kB = 0.015f * std::cos(s * 0.048f - 0.3f);

            kN +=  0.34f * gauss(s, 31.0f, 4.5f) - 0.30f * gauss(s, 44.0f, 5.0f);
            kB +=  0.26f * gauss(s, 38.0f, 5.0f);

            for (int b = 0; b < 4; ++b) {
                const auto& sp = BRANCHES[b];
                float g = 0.60f * gauss(s, sp.s + 2.2f, 3.0f);
                kN += -std::cos(sp.theta) * g;
                kB += -std::sin(sp.theta) * g;
            }

            float capMask = smoothstepf(S_CAP_START - 8.5f, S_CAP_START - 3.5f, s)
                          * (1.0f - smoothstepf(S_CAP_END - 2.0f, S_CAP_END + 3.0f, s));
            kB += 0.160f * std::sin((s - 146.5f) * 0.45f) * capMask;
            kN += 0.105f * std::cos((s - 146.5f) * 0.41f) * capMask;

            for (int b = 4; b < 8; ++b) {
                const auto& sp = BRANCHES[b];
                float g = 0.28f * gauss(s, sp.s + 2.0f, 4.0f);
                kN += -std::cos(sp.theta) * g;
                kB += -std::sin(sp.theta) * g;
            }

            kN += -0.30f * gauss(s, S_TRICUSPID - 4.0f, 5.5f);
            kB +=  0.22f * gauss(s, S_TRICUSPID + 2.0f, 5.5f);

            Vec3 dT = N * kN + B * kB;
            Vec3 T_mid = normalize(T + dT * (0.5f * DS));
            P = P + T_mid * DS;
            T = normalize(T + dT * DS);
            N = normalize(N - T * dot(N, T));
            B = normalize(cross(T, N));
        }
    }

    SplineSample eval(float s) const {
        float cl = clampf(s, sMin, sMax);
        float fIdx = (cl - sMin) / DS;
        int i0 = static_cast<int>(fIdx);
        int i1 = std::min(static_cast<int>(table.size()) - 1, i0 + 1);
        float t = fIdx - i0;
        const auto& a = table[i0];
        const auto& b = table[i1];
        SplineSample out;
        out.s = cl;
        out.pos = lerpV(a.pos, b.pos, t);
        out.T = normalize(lerpV(a.T, b.T, t));
        out.N = normalize(lerpV(a.N, b.N, t));
        out.B = normalize(cross(out.T, out.N));
        out.radius = lerpf(a.radius, b.radius, t);
        out.zone = lerpf(a.zone, b.zone, t);
        out.oxy = lerpf(a.oxy, b.oxy, t);
        return out;
    }
};

// ============================================================================
// Cardiac Cycle & Hero RBC 45-Second Trajectory (PCHIP + Arterial Pulsatility)
// ============================================================================

constexpr float BEAT_PERIOD  = 0.9375f; // 64 BPM -> 48 beats in 45.0s!
constexpr float EJECT_OFFSET = 2.80f;   // Major LV systolic ejection right at t = 2.80s!

struct CardiacState {
    float lvSystole;
    float openAortic;
    float raSystole;
    float openTricuspid;
    float beatPhase;
};

CardiacState evalCardiacState(float tSec) {
    float shifted = tSec - EJECT_OFFSET;
    float beatPhase = shifted / BEAT_PERIOD;
    float cyc = beatPhase - std::floor(beatPhase);

    float sysUp   = smoothstepf(0.00f, 0.11f, cyc);
    float sysDown = 1.0f - smoothstepf(0.26f, 0.40f, cyc);
    float lvSys = sysUp * sysDown;
    if (tSec < EJECT_OFFSET - 0.08f) {
        lvSys *= 0.15f;
    }

    float avOpen = smoothstepf(0.02f, 0.09f, cyc) * (1.0f - smoothstepf(0.29f, 0.37f, cyc));
    if (tSec < EJECT_OFFSET - 0.04f) avOpen = 0.02f;
    float heroCrossBoost = smoothstepf(2.82f, 3.08f, tSec) * (1.0f - smoothstepf(4.35f, 4.70f, tSec));
    avOpen = clampf(std::max(avOpen, 0.96f * heroCrossBoost), 0.03f, 0.97f);

    float raSys  = smoothstepf(0.78f, 0.88f, cyc) * (1.0f - smoothstepf(0.94f, 1.00f, cyc));
    float tvOpen = smoothstepf(0.40f, 0.52f, cyc) * (1.0f - smoothstepf(0.93f, 0.99f, cyc));

    if (tSec > 38.0f) {
        float act5Open = smoothstepf(39.30f, 40.30f, tSec) * (1.0f - smoothstepf(43.00f, 44.30f, tSec));
        tvOpen = lerpf(0.14f, 0.94f, act5Open);
        raSys  = smoothstepf(39.20f, 40.20f, tSec) * (1.0f - smoothstepf(41.80f, 42.90f, tSec));
    }

    return {lvSys, avOpen, raSys, tvOpen, beatPhase};
}

float evalHeroArcS(float t) {
    struct Knot { float t, s; };
    static const std::array<Knot, 11> K = {{
        {0.00f,   4.8f},
        {2.78f,  11.6f},
        {3.72f,  24.0f},
        {5.50f,  46.0f},
        {9.75f, 102.0f},
        {14.00f, 152.0f},
        {24.50f, 168.0f},
        {31.50f, 202.0f},
        {38.50f, 236.0f},
        {41.40f, 252.0f},
        {45.00f, 264.5f}
    }};

    constexpr int N = static_cast<int>(K.size());
    float d[N - 1], m[N];
    for (int i = 0; i < N - 1; ++i) d[i] = (K[i + 1].s - K[i].s) / (K[i + 1].t - K[i].t);
    m[0] = d[0];
    m[N - 1] = d[N - 2];
    for (int i = 1; i < N - 1; ++i) {
        if (d[i - 1] * d[i] <= 0.0f) m[i] = 0.0f;
        else m[i] = 2.0f * d[i - 1] * d[i] / (d[i - 1] + d[i]);
    }
    m[5] = d[5];
    m[6] = d[5];

    float tc = clampf(t, K.front().t, K.back().t);
    int seg = 0;
    while (seg + 2 < N && tc >= K[seg + 1].t) ++seg;
    float h = K[seg + 1].t - K[seg].t;
    float u = (tc - K[seg].t) / h;
    float u2 = u * u, u3 = u2 * u;
    float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
    float h10 = u3 - 2.0f * u2 + u;
    float h01 = -2.0f * u3 + 3.0f * u2;
    float h11 = u3 - u2;
    float sBase = h00 * K[seg].s + h10 * h * m[seg] + h01 * K[seg + 1].s + h11 * h * m[seg + 1];

    float artEnv = smoothstepf(4.4f, 5.8f, tc) * (1.0f - smoothstepf(12.2f, 13.8f, tc));
    float beatArg = (tc - EJECT_OFFSET) / BEAT_PERIOD;
    float pulseDisp = -0.78f * std::cos(2.0f * PI * beatArg) - 0.16f * std::cos(4.0f * PI * beatArg);
    return sBase + artEnv * pulseDisp;
}

// ============================================================================
// Branch Geometry Helper
// ============================================================================

struct BranchFrame {
    BranchSpec spec;
    SplineSample host;
    Vec3 U_out;
    Vec3 W_lat;
    Vec3 D_axis;
    Vec3 E1, E2;
    Vec3 ostiumPos;
    float deltaS;
    float deltaTh;

    Vec3 evalBranchCenter(float t) const {
        return ostiumPos + D_axis * t + U_out * (0.016f * t * t) + W_lat * (0.007f * t * t);
    }
};

std::vector<BranchFrame> buildBranchFrames(const CirculationSpline& spline) {
    std::vector<BranchFrame> out;
    out.reserve(BRANCHES.size());
    constexpr float ALPHA = 34.0f * PI / 180.0f;
    float ca = std::cos(ALPHA), sa = std::sin(ALPHA);

    for (const auto& sp : BRANCHES) {
        BranchFrame bf;
        bf.spec = sp;
        bf.host = spline.eval(sp.s);
        bf.U_out = normalize(bf.host.N * std::cos(sp.theta) + bf.host.B * std::sin(sp.theta));
        bf.W_lat = normalize(cross(bf.host.T, bf.U_out));
        if (sp.isDiverging) {
            bf.D_axis = normalize(bf.host.T * ca + bf.U_out * sa);
            bf.E1     = normalize(bf.host.T * sa - bf.U_out * ca);
        } else {
            bf.D_axis = normalize(bf.host.T * (-ca) + bf.U_out * sa);
            bf.E1     = normalize(bf.host.T * sa + bf.U_out * ca);
        }
        bf.E2 = bf.W_lat;
        bf.ostiumPos = bf.host.pos + bf.U_out * bf.host.radius;
        bf.deltaS  = (sp.radius / sa) * 1.05f;
        bf.deltaTh = std::asin(clampf(sp.radius / bf.host.radius, 0.15f, 0.74f)) * 1.05f;
        out.push_back(bf);
    }
    return out;
}

// ============================================================================
// Main Lumen + Chambers + Side Branches Mesh Builder
// Splits indices into opaqueInds (chambers, arteries, veins, branches) &
// capTransInds (semi-transparent single-layer capillary endothelial membrane!)
// ============================================================================

void buildSystemicVesselMesh(const CirculationSpline& spline,
                             const std::vector<BranchFrame>& bFrames,
                             std::vector<SysVesselVertex>& verts,
                             std::vector<uint32_t>& opaqueInds,
                             std::vector<uint32_t>& capTransInds) {
    constexpr int S_SEGS = 1850;
    constexpr int R_SEGS = 72;

    auto evalMainWallPoint = [&](float s, float theta, Vec3& outPos, Vec3& outCenter, Vec3& outInwardN, float& outAnimMask) {
        SplineSample smp = spline.eval(s);
        outCenter = smp.pos;
        Vec3 radial = smp.N * std::cos(theta) + smp.B * std::sin(theta);
        float R = smp.radius;

        float lvMask = smoothstepf(S_MIN + 1.5f, S_MIN + 4.0f, s) * (1.0f - smoothstepf(19.5f, 22.8f, s));
        float rvMask = smoothstepf(S_TRICUSPID + 2.5f, S_TRICUSPID + 6.0f, s) * (1.0f - smoothstepf(S_MAX - 5.0f, S_MAX - 1.0f, s));
        float raMask = smoothstepf(S_RA_START + 0.5f, S_RA_START + 3.0f, s) * (1.0f - smoothstepf(S_TRICUSPID - 3.5f, S_TRICUSPID - 1.0f, s));

        float trab = std::sin(theta * 7.0f + std::sin(s * 0.55f) * 1.4f) * std::cos(s * 0.72f + std::cos(theta * 5.0f));
        float trab2 = std::cos(theta * 11.0f - s * 0.9f) * 0.45f;
        float pect = std::sin(s * 1.9f + 0.3f * std::sin(theta * 4.0f));

        float disp = (lvMask + rvMask) * (-0.65f * std::max(0.0f, trab) - 0.25f * trab2)
                   + raMask * (-0.32f * std::max(0.0f, pect));

        float portalSuppress = 1.0f;
        Vec3 flareOffset{0, 0, 0};
        for (const auto& bf : bFrames) {
            float ds = (s - bf.spec.s) / bf.deltaS;
            float dth = wrapAngle(theta - bf.spec.theta) / bf.deltaTh;
            float d = std::sqrt(ds * ds + dth * dth);
            if (d < 2.2f) {
                portalSuppress = std::min(portalSuppress, smoothstepf(1.25f, 2.15f, d));
                float lip = std::exp(-std::pow((d - 1.02f) / 0.28f, 2.0f));
                flareOffset = flareOffset + bf.D_axis * (0.14f * bf.spec.radius * lip);
            }
        }

        float valveSuppress = smoothstepf(1.2f, 4.0f, std::abs(s - S_AORTIC_VALVE))
                            * smoothstepf(1.2f, 4.0f, std::abs(s - S_TRICUSPID))
                            * smoothstepf(0.8f, 2.5f, std::abs(s - S_VENOUS_VALVE_1))
                            * smoothstepf(0.8f, 2.5f, std::abs(s - S_VENOUS_VALVE_2))
                            * (1.0f - smoothstepf(S_CAP_START - 4.0f, S_CAP_START, s) * (1.0f - smoothstepf(S_CAP_END, S_CAP_END + 4.0f, s)));

        float apexMask = smoothstepf(S_MIN + 0.8f, S_MIN + 4.0f, s) * (1.0f - smoothstepf(S_MAX - 4.5f, S_MAX - 0.8f, s));
        outAnimMask = portalSuppress * valveSuppress * apexMask;
        outPos = smp.pos + radial * (R + disp) + flareOffset;
        outInwardN = radial * -1.0f;
    };

    uint32_t mainBase = static_cast<uint32_t>(verts.size());
    std::vector<uint8_t> vInsidePortal((S_SEGS + 1) * (R_SEGS + 1), 0);

    for (int is = 0; is <= S_SEGS; ++is) {
        float fs = static_cast<float>(is) / S_SEGS;
        float sOrig = S_MIN + fs * (S_MAX - S_MIN);

        for (int ir = 0; ir <= R_SEGS; ++ir) {
            float uOrig = static_cast<float>(ir) / R_SEGS;
            float thOrig = uOrig * 2.0f * PI;

            float sUse = sOrig;
            float thUse = thOrig;
            bool snappedInside = false;

            for (const auto& bf : bFrames) {
                float ds = (sOrig - bf.spec.s) / bf.deltaS;
                float dth = wrapAngle(thOrig - bf.spec.theta) / bf.deltaTh;
                float d = std::sqrt(ds * ds + dth * dth);
                if (d < 1.0f) {
                    snappedInside = true;
                    if (d > 1e-4f) {
                        sUse  = bf.spec.s + (ds / d) * bf.deltaS;
                        thUse = bf.spec.theta + (dth / d) * bf.deltaTh;
                    } else {
                        sUse  = bf.spec.s + bf.deltaS;
                        thUse = bf.spec.theta;
                    }
                    break;
                }
            }
            vInsidePortal[is * (R_SEGS + 1) + ir] = snappedInside ? 1 : 0;

            float zone = evalZoneParam(sUse);
            float oxy  = evalOxygenLevel(sUse);
            Vec3 pos, ctr, nrm;
            float animMask = 1.0f;
            evalMainWallPoint(sUse, thUse, pos, ctr, nrm, animMask);
            verts.push_back({pos, {ctr.x, ctr.y, ctr.z, animMask}, nrm, {uOrig, sUse, zone, oxy}});
        }
    }

    int stride = R_SEGS + 1;
    for (int is = 0; is < S_SEGS; ++is) {
        float sMid = S_MIN + ((is + 0.5f) / S_SEGS) * (S_MAX - S_MIN);
        bool isCapillaryWindow = (sMid >= S_CAP_START - 3.8f && sMid <= S_CAP_END + 3.8f);
        auto& targetInds = isCapillaryWindow ? capTransInds : opaqueInds;

        for (int ir = 0; ir < R_SEGS; ++ir) {
            uint32_t iA = is * stride + ir;
            uint32_t iB = iA + stride;
            uint32_t iC = iB + 1;
            uint32_t iD = iA + 1;

            if (!(vInsidePortal[iA] && vInsidePortal[iD] && vInsidePortal[iB])) {
                targetInds.insert(targetInds.end(), {mainBase + iA, mainBase + iD, mainBase + iB});
            }
            if (!(vInsidePortal[iD] && vInsidePortal[iC] && vInsidePortal[iB])) {
                targetInds.insert(targetInds.end(), {mainBase + iD, mainBase + iC, mainBase + iB});
            }
        }
    }

    // 8 Collared Side-Branch Tunnels (all opaque)
    constexpr int B_TSEGS = 48;
    constexpr int B_RSEGS = 56;
    for (const auto& bf : bFrames) {
        uint32_t brBase = static_cast<uint32_t>(verts.size());
        float brZone = bf.spec.isDiverging ? 1.5f : 3.5f;
        float brOxy  = bf.spec.isDiverging ? 1.0f : 0.0f;

        for (int it = 0; it <= B_TSEGS; ++it) {
            float ft = static_cast<float>(it) / B_TSEGS;
            float t = ft * bf.spec.length;
            float blend = smoothstepf(0.0f, 1.55f * bf.spec.radius, t);
            Vec3 cBr = bf.evalBranchCenter(t);
            float rCur = bf.spec.radius * (1.0f - 0.18f * ft);

            for (int ir = 0; ir <= B_RSEGS; ++ir) {
                float u = static_cast<float>(ir) / B_RSEGS;
                float phi = u * 2.0f * PI;

                float sRim  = bf.spec.s + 1.005f * bf.deltaS * std::cos(phi);
                float thRim = bf.spec.theta + 1.005f * bf.deltaTh * std::sin(phi);
                Vec3 pCollar, cMain, nMain;
                float dummyMask = 0.0f;
                evalMainWallPoint(sRim, thRim, pCollar, cMain, nMain, dummyMask);

                Vec3 radDir = bf.E1 * std::cos(phi) + bf.E2 * std::sin(phi);
                Vec3 pCyl = cBr + radDir * rCur;

                Vec3 pos = lerpV(pCollar, pCyl, blend);
                Vec3 inwardN = normalize(lerpV(nMain, (cBr - pCyl), blend));
                verts.push_back({pos, {cBr.x, cBr.y, cBr.z, 0.0f}, inwardN, {u, bf.spec.s + t, brZone, brOxy}});
            }
        }
        int bStride = B_RSEGS + 1;
        for (int it = 0; it < B_TSEGS; ++it) {
            for (int ir = 0; ir < B_RSEGS; ++ir) {
                uint32_t a = brBase + it * bStride + ir;
                uint32_t b = a + bStride;
                uint32_t c = b + 1;
                uint32_t d = a + 1;
                opaqueInds.insert(opaqueInds.end(), {a, d, b, d, c, b});
            }
        }
    }
}

// ============================================================================
// Dynamic Valves, Papillary Muscles, Trabecular Pillars & Chordae Tendineae
// ============================================================================

struct TrabecularBridgeSpec {
    float s0, th0;
    float s1, th1;
    float archDepth;
    float thickness;
    bool isLV;
};

void appendTubeSegment(std::vector<SysValveVertex>& verts, std::vector<uint32_t>& inds,
                       const std::vector<Vec3>& path, float r0, float r1,
                       int radialSegs, float matType, float oxy) {
    int nRings = static_cast<int>(path.size());
    if (nRings < 2) return;
    uint32_t base = static_cast<uint32_t>(verts.size());

    Vec3 prevN{0, 1, 0};
    for (int i = 0; i < nRings; ++i) {
        float v = static_cast<float>(i) / (nRings - 1);
        Vec3 T = (i == 0) ? normalize(path[1] - path[0]) :
                 (i == nRings - 1) ? normalize(path[nRings - 1] - path[nRings - 2]) :
                 normalize(path[i + 1] - path[i - 1]);
        if (i == 0) {
            Vec3 ref = (std::abs(T.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            prevN = normalize(ref - T * dot(ref, T));
        } else {
            prevN = normalize(prevN - T * dot(prevN, T));
        }
        Vec3 B = normalize(cross(T, prevN));
        float r = lerpf(r0, r1, v);

        for (int ir = 0; ir <= radialSegs; ++ir) {
            float u = static_cast<float>(ir) / radialSegs;
            float ang = u * 2.0f * PI;
            Vec3 nrm = prevN * std::cos(ang) + B * std::sin(ang);
            Vec3 p = path[i] + nrm * r;
            verts.push_back({p, nrm, {u, v, matType, oxy}});
        }
    }
    int stride = radialSegs + 1;
    for (int i = 0; i < nRings - 1; ++i) {
        for (int ir = 0; ir < radialSegs; ++ir) {
            uint32_t a = base + i * stride + ir;
            uint32_t b = a + stride;
            uint32_t c = b + 1;
            uint32_t d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

void buildDynamicCardiacStructures(const CirculationSpline& spline,
                                   const std::vector<TrabecularBridgeSpec>& bridges,
                                   const CardiacState& cs,
                                   float timeSec,
                                   std::vector<SysValveVertex>& verts,
                                   std::vector<uint32_t>& inds) {
    verts.clear();
    inds.clear();

    auto evalChamberWallPos = [&](float s, float th, bool isLV) -> Vec3 {
        SplineSample smp = spline.eval(s);
        float scale = isLV ? (1.0f - 0.32f * cs.lvSystole * smoothstepf(S_AORTIC_VALVE, 18.0f, s))
                           : (1.0f + 0.08f * cs.raSystole * smoothstepf(S_TRICUSPID, S_TRICUSPID + 5.0f, s));
        Vec3 rad = smp.N * std::cos(th) + smp.B * std::sin(th);
        return smp.pos + rad * (smp.radius * scale);
    };

    std::vector<Vec3> archPts(9);
    for (const auto& br : bridges) {
        SplineSample sMid = spline.eval(0.5f * (br.s0 + br.s1));
        float scale = br.isLV ? (1.0f - 0.32f * cs.lvSystole) : (1.0f + 0.08f * cs.raSystole);
        Vec3 p0 = evalChamberWallPos(br.s0, br.th0, br.isLV);
        Vec3 p1 = evalChamberWallPos(br.s1, br.th1, br.isLV);
        float thMid = br.th0 + 0.5f * wrapAngle(br.th1 - br.th0);
        Vec3 radMid = sMid.N * std::cos(thMid) + sMid.B * std::sin(thMid);
        Vec3 pApex = sMid.pos + radMid * (sMid.radius * scale * br.archDepth);

        for (int k = 0; k < 9; ++k) {
            float t = static_cast<float>(k) / 8.0f;
            float omt = 1.0f - t;
            archPts[k] = p0 * (omt * omt) + pApex * (2.0f * omt * t) + p1 * (t * t);
        }
        uint32_t base = static_cast<uint32_t>(verts.size());
        appendTubeSegment(verts, inds, archPts, br.thickness, br.thickness, 14, 2.0f, br.isLV ? 1.0f : 0.0f);
        for (size_t q = base; q < verts.size(); ++q) verts[q].meta.y *= 0.65f;
    }

    auto addPocketValve = [&](float sRing, int numCusps, float openAmt, float axialLen, float oxy) {
        SplineSample ring = spline.eval(sRing);
        float R = ring.radius * 1.02f;
        constexpr int U_SEGS = 28;
        constexpr int V_SEGS = 18;
        float cuspSpan = (2.0f * PI) / numCusps;

        for (int c = 0; c < numCusps; ++c) {
            float thStart = c * cuspSpan;
            uint32_t base = static_cast<uint32_t>(verts.size());

            for (int iv = 0; iv <= V_SEGS; ++iv) {
                float v = static_cast<float>(iv) / V_SEGS;
                for (int iu = 0; iu <= U_SEGS; ++iu) {
                    float u = static_cast<float>(iu) / U_SEGS;
                    float th = thStart + u * cuspSpan;
                    Vec3 radDir = ring.N * std::cos(th) + ring.B * std::sin(th);

                    float belly = std::sin(u * PI);
                    float crownS = v * axialLen * (0.35f + 0.65f * (1.0f - 0.35f * belly));
                    float rClosed = R * (1.0f - 0.96f * std::pow(v, 0.78f) * belly);
                    float rOpen   = R * (1.0f - 0.13f * v * belly);
                    float rCur    = lerpf(rClosed, rOpen, openAmt);
                    float pouchS  = -0.32f * axialLen * (1.0f - openAmt) * std::sin(v * PI) * belly;

                    Vec3 p = ring.pos + ring.T * (crownS + pouchS) + radDir * rCur;
                    verts.push_back({p, radDir * -1.0f, {u, v, 0.0f, oxy}});
                }
            }

            int stride = U_SEGS + 1;
            for (int iv = 0; iv <= V_SEGS; ++iv) {
                for (int iu = 0; iu <= U_SEGS; ++iu) {
                    int iu0 = std::max(0, iu - 1), iu1 = std::min(U_SEGS, iu + 1);
                    int iv0 = std::max(0, iv - 1), iv1 = std::min(V_SEGS, iv + 1);
                    Vec3 du = verts[base + iv * stride + iu1].pos - verts[base + iv * stride + iu0].pos;
                    Vec3 dv = verts[base + iv1 * stride + iu].pos - verts[base + iv0 * stride + iu].pos;
                    verts[base + iv * stride + iu].normal = normalize(cross(du, dv));
                }
            }
            for (int iv = 0; iv < V_SEGS; ++iv) {
                for (int iu = 0; iu < U_SEGS; ++iu) {
                    uint32_t a = base + iv * stride + iu;
                    uint32_t b = a + stride;
                    uint32_t cIdx = b + 1;
                    uint32_t d = a + 1;
                    inds.insert(inds.end(), {a, d, b, d, cIdx, b});
                }
            }
        }
    };

    addPocketValve(S_AORTIC_VALVE, 3, cs.openAortic, 3.4f, 1.0f);
    addPocketValve(S_VENOUS_VALVE_1, 2, 0.78f + 0.10f * std::sin(timeSec * 2.2f), 3.0f, 0.0f);
    addPocketValve(S_VENOUS_VALVE_2, 2, 0.80f + 0.10f * std::cos(timeSec * 2.0f + 1.0f), 3.8f, 0.0f);

    // LV Papillary Muscles + Chordae Tendineae
    {
        const float lvPapTh[2] = {2.15f, 4.15f};
        Vec3 papTips[2];
        for (int p = 0; p < 2; ++p) {
            Vec3 baseP = evalChamberWallPos(10.5f + p * 1.8f, lvPapTh[p], true);
            SplineSample smp = spline.eval(13.5f + p * 1.2f);
            float scale = 1.0f - 0.32f * cs.lvSystole;
            Vec3 rad = smp.N * std::cos(lvPapTh[p]) + smp.B * std::sin(lvPapTh[p]);
            Vec3 tipP = smp.pos + rad * (smp.radius * scale * 0.56f);
            papTips[p] = tipP;

            std::vector<Vec3> conePath(7);
            for (int k = 0; k < 7; ++k) conePath[k] = lerpV(baseP, tipP, k / 6.0f);
            appendTubeSegment(verts, inds, conePath, 1.15f * scale, 0.26f * scale, 12, 2.0f, 1.0f);
        }
        SplineSample mHost = spline.eval(16.8f);
        float mScale = 1.0f - 0.32f * cs.lvSystole;
        for (int c = 0; c < 18; ++c) {
            float f = static_cast<float>(c) / 17.0f;
            float th = 1.85f + f * 2.65f;
            int papIdx = (c < 9) ? 0 : 1;
            Vec3 rad = mHost.N * std::cos(th) + mHost.B * std::sin(th);
            Vec3 attach = mHost.pos + rad * (mHost.radius * mScale * 0.72f);
            Vec3 mid = lerpV(papTips[papIdx], attach, 0.5f) + rad * 0.12f;
            std::vector<Vec3> cord(6);
            for (int k = 0; k < 6; ++k) {
                float t = k / 5.0f, omt = 1.0f - t;
                cord[k] = papTips[papIdx] * (omt * omt) + mid * (2.0f * omt * t) + attach * (t * t);
            }
            appendTubeSegment(verts, inds, cord, 0.055f, 0.042f, 6, 1.0f, 1.0f);
        }
    }

    // Tricuspid Valve + 3 RV Papillary Muscles + 36 Dynamic White Chordae Tendineae
    {
        SplineSample tvRing = spline.eval(S_TRICUSPID);
        float R = tvRing.radius * 1.02f;
        constexpr int NUM_CUSPS = 3;
        constexpr int U_SEGS = 20;
        constexpr int V_SEGS = 14;
        float cuspSpan = (2.0f * PI) / NUM_CUSPS;
        float leafletLen = 4.6f;

        Vec3 rvPapTips[3];
        for (int p = 0; p < 3; ++p) {
            float thPap = (p + 1) * cuspSpan;
            Vec3 wallBase = evalChamberWallPos(S_TRICUSPID + 13.5f + (p % 2) * 1.4f, thPap, false);
            SplineSample tipHost = spline.eval(S_TRICUSPID + 9.2f + (p % 2) * 0.9f);
            float rvScale = 1.0f + 0.08f * cs.raSystole;
            Vec3 rad = tipHost.N * std::cos(thPap) + tipHost.B * std::sin(thPap);
            Vec3 tip = tipHost.pos + rad * (tipHost.radius * rvScale * 0.62f);
            rvPapTips[p] = tip;

            std::vector<Vec3> papAxis(8);
            for (int k = 0; k < 8; ++k) papAxis[k] = lerpV(wallBase, tip, k / 7.0f);
            appendTubeSegment(verts, inds, papAxis, 1.35f, 0.30f, 14, 2.0f, 0.0f);
        }

        struct ChordaLink { Vec3 leafletPt; int papIdx; float rad; };
        std::vector<ChordaLink> chordaLinks;

        for (int c = 0; c < NUM_CUSPS; ++c) {
            float thStart = c * cuspSpan;
            uint32_t base = static_cast<uint32_t>(verts.size());
            int stride = U_SEGS + 1;

            for (int iv = 0; iv <= V_SEGS; ++iv) {
                float v = static_cast<float>(iv) / V_SEGS;
                for (int iu = 0; iu <= U_SEGS; ++iu) {
                    float u = static_cast<float>(iu) / U_SEGS;
                    float th = thStart + u * cuspSpan;
                    Vec3 radDir = tvRing.N * std::cos(th) + tvRing.B * std::sin(th);

                    float belly = std::sin(u * PI);
                    float scallop = 1.0f + 0.10f * std::sin(u * 3.0f * PI) * v;
                    float rClosed = R * (1.0f - 0.94f * std::pow(v, 0.82f) * (0.35f + 0.65f * belly));
                    float rOpen   = R * (1.0f - 0.22f * v * (0.30f + 0.70f * belly));
                    float rCur    = lerpf(rClosed, rOpen, cs.openTricuspid);

                    float axialClosed = v * leafletLen * 0.42f * scallop;
                    float axialOpen   = v * leafletLen * 0.96f * scallop;
                    float axialS      = lerpf(axialClosed, axialOpen, cs.openTricuspid);

                    Vec3 p = tvRing.pos + tvRing.T * axialS + radDir * rCur;
                    verts.push_back({p, radDir * -1.0f, {u, v, 0.0f, 0.0f}});
                }
            }

            for (int iv = 0; iv <= V_SEGS; ++iv) {
                for (int iu = 0; iu <= U_SEGS; ++iu) {
                    int iu0 = std::max(0, iu - 1), iu1 = std::min(U_SEGS, iu + 1);
                    int iv0 = std::max(0, iv - 1), iv1 = std::min(V_SEGS, iv + 1);
                    Vec3 du = verts[base + iv * stride + iu1].pos - verts[base + iv * stride + iu0].pos;
                    Vec3 dv = verts[base + iv1 * stride + iu].pos - verts[base + iv0 * stride + iu].pos;
                    verts[base + iv * stride + iu].normal = normalize(cross(du, dv));
                }
            }
            for (int iv = 0; iv < V_SEGS; ++iv) {
                for (int iu = 0; iu < U_SEGS; ++iu) {
                    uint32_t a = base + iv * stride + iu;
                    uint32_t b = a + stride;
                    uint32_t cIdx = b + 1;
                    uint32_t d = a + 1;
                    inds.insert(inds.end(), {a, d, b, d, cIdx, b});
                }
            }

            const int uSamplesMarg[8] = {2, 4, 6, 8, 12, 14, 16, 18};
            for (int k = 0; k < 8; ++k) {
                int iu = uSamplesMarg[k];
                int papIdx = (iu < 10) ? ((c + 2) % 3) : (c % 3);
                chordaLinks.push_back({verts[base + V_SEGS * stride + iu].pos, papIdx, 0.052f});
            }
            const int uSamplesStrut[4] = {4, 7, 13, 16};
            int ivStrut = static_cast<int>(V_SEGS * 0.72f);
            for (int k = 0; k < 4; ++k) {
                int iu = uSamplesStrut[k];
                int papIdx = (iu < 10) ? ((c + 2) % 3) : (c % 3);
                chordaLinks.push_back({verts[base + ivStrut * stride + iu].pos, papIdx, 0.064f});
            }
        }

        std::vector<Vec3> cordPts(7);
        for (const auto& lk : chordaLinks) {
            Vec3 pStart = lk.leafletPt;
            Vec3 pEnd   = rvPapTips[lk.papIdx];
            Vec3 mid = lerpV(pStart, pEnd, 0.5f);
            Vec3 outDir = normalize(mid - tvRing.pos - tvRing.T * dot(mid - tvRing.pos, tvRing.T));
            mid = mid + outDir * (0.28f * (1.1f - 0.5f * cs.openTricuspid));

            for (int k = 0; k < 7; ++k) {
                float t = k / 6.0f, omt = 1.0f - t;
                cordPts[k] = pStart * (omt * omt) + mid * (2.0f * omt * t) + pEnd * (t * t);
            }
            appendTubeSegment(verts, inds, cordPts, lk.rad * 0.82f, lk.rad * 1.15f, 6, 1.0f, 0.0f);
        }
    }
}

// ============================================================================
// Base Meshes: RBC, WBC, Platelet & Smooth Sphere (for 3D Extravascular Tissue Cells!)
// ============================================================================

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

void buildWBCMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 40;
    constexpr int SLICES = 56;
    auto evalWBC = [](float phi, float th) -> Vec3 {
        Vec3 dir{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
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

void buildPlateletMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 26;
    constexpr int SLICES = 36;
    auto evalPlt = [](float phi, float th) -> Vec3 {
        Vec3 dir{std::sin(phi) * std::cos(th), std::cos(phi) * 0.46f, std::sin(phi) * std::sin(th)};
        float filopodia = 0.13f * std::pow(std::max(0.0f, std::sin(th * 5.0f + phi * 2.0f)), 2.5f) * std::sin(phi);
        float bump = 0.06f * std::sin(dir.x * 8.0f) * std::cos(dir.z * 8.0f);
        return dir * (1.0f + filopodia + bump);
    };
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 p = evalPlt(phi, th);
            float eps = 0.02f;
            Vec3 pPhi = evalPlt(std::min(phi + eps, PI), th);
            Vec3 pTh = evalPlt(phi, th + eps);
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

void buildUnitSphereMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 26;
    constexpr int SLICES = 36;
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            verts.push_back({n, n});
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

// ============================================================================
// Pop-Free Blood Cell Routing & Simulation
// (No mid-stream fmod wrapping, no mid-chamber cutoffs, smooth scale envelopes
//  at unseen far branch ends & camera-corridor clearance so cells NEVER pop!)
// ============================================================================

enum class CellRoute : int {
    HERO_RBC = 0,
    CAPILLARY_SINGLE_FILE = 1,
    DIVERGE_BR0 = 2,
    DIVERGE_BR1 = 3,
    DIVERGE_BR2 = 4,
    DIVERGE_BR3 = 5,
    CONVERGE_TR0 = 6,
    CONVERGE_TR1 = 7,
    CONVERGE_TR2 = 8,
    CONVERGE_TR3 = 9
};

struct BloodCellAgent {
    CellRoute route;
    int cellKind;   // 0 = RBC, 1 = WBC, 2 = Platelet
    float s0;       // Monotonic initial longitudinal position (NO fmod jump!)
    float rNorm;    // Normalized radial offset [0, 1)
    float theta;
    float scale;
    Vec3 rotFreq;
    Vec3 rotPhase;
    float seed;
};

bool evaluateCellTransform(const BloodCellAgent& ag,
                           float tSec,
                           float sHero,
                           float sCam,
                           const CardiacState& cs,
                           const CirculationSpline& spline,
                           const std::vector<BranchFrame>& bFrames,
                           SysCellInstance& outInst) {
    float oxy = 1.0f;
    float deform = 0.0f;
    float scaleMul = 1.0f;
    Vec3 worldPos{0, 0, 0};
    Vec3 flowDir{0, 0, -1};

    auto computeMainLumenPos = [&](float s, float rFrac, float ang, bool avoidCamAxis) -> Vec3 {
        SplineSample smp = spline.eval(s);
        float wallScale = 1.0f;
        if (s < S_AORTIC_VALVE) wallScale = 1.0f - 0.30f * cs.lvSystole * smoothstepf(S_AORTIC_VALVE, 18.0f, s);
        else if (s >= S_RA_START && s < S_TRICUSPID) wallScale = 1.0f - 0.14f * cs.raSystole;
        float safeR = std::max(0.0f, smp.radius * wallScale - ag.scale * 1.35f);
        float avPinch = 1.0f - 0.45f * (1.0f - cs.openAortic) * std::exp(-std::pow((s - S_AORTIC_VALVE) / 2.5f, 2.0f));
        float tvPinch = 1.0f - 0.45f * (1.0f - cs.openTricuspid) * std::exp(-std::pow((s - S_TRICUSPID) / 3.0f, 2.0f));

        // Keep peer cells outside a clean cylindrical corridor around the camera lens so no cell ever pops across zNear!
        float rActual = safeR * rFrac * avPinch * tvPinch;
        if (avoidCamAxis && smp.radius > 1.2f) {
            float camProx = std::exp(-std::pow((s - sCam) / 3.2f, 2.0f));
            float minCamCorridor = std::min(safeR * 0.85f, 1.05f + ag.scale);
            rActual = lerpf(rActual, std::max(rActual, minCamCorridor), camProx);
        }

        Vec3 rad = smp.N * std::cos(ang) + smp.B * std::sin(ang);
        flowDir = smp.T;
        oxy = smp.oxy;
        return smp.pos + rad * rActual;
    };

    if (ag.route == CellRoute::HERO_RBC) {
        SplineSample smp = spline.eval(sHero);
        deform = smoothstepf(S_CAP_START - 3.5f, S_CAP_START + 0.8f, sHero)
               * (1.0f - smoothstepf(S_CAP_END - 0.4f, S_CAP_END + 3.2f, sHero));
        float rDrift = 0.22f * (1.0f - deform) * std::min(smp.radius * 0.15f, 0.35f);
        float ang = tSec * 0.7f;
        worldPos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * rDrift;
        flowDir = smp.T;
        oxy = smp.oxy;
    } else if (ag.route == CellRoute::CAPILLARY_SINGLE_FILE) {
        float capTight = smoothstepf(125.0f, S_CAP_START, sHero) * (1.0f - smoothstepf(S_CAP_END, 188.0f, sHero));
        float spacing = lerpf(2.8f, 1.32f, capTight);
        float sCur = sHero + ag.s0 * spacing;
        if (sCur < S_MIN + 1.0f || sCur > S_MAX - 1.0f) return false;
        scaleMul = smoothstepf(S_MIN + 1.0f, S_MIN + 4.0f, sCur) * (1.0f - smoothstepf(S_MAX - 4.5f, S_MAX - 1.0f, sCur));

        deform = smoothstepf(S_CAP_START - 3.5f, S_CAP_START + 0.8f, sCur)
               * (1.0f - smoothstepf(S_CAP_END - 0.4f, S_CAP_END + 3.2f, sCur));
        float rFrac = ag.rNorm * (1.0f - deform);
        worldPos = computeMainLumenPos(sCur, rFrac, ag.theta + 0.35f * std::sin(tSec * 0.8f + ag.seed * 6.0f), false);
    } else if (ag.route >= CellRoute::DIVERGE_BR0 && ag.route <= CellRoute::DIVERGE_BR3) {
        int bIdx = static_cast<int>(ag.route) - static_cast<int>(CellRoute::DIVERGE_BR0);
        const auto& bf = bFrames[bIdx];

        // Strictly monotonic pop-free advection synchronized with Hero blood displacement (zero fmod, zero camera overtaking!)
        float disp = (sHero - 4.8f) + 0.35f * std::sin(tSec * 0.9f + ag.seed * 6.28f);
        float sProg = ag.s0 + disp;
        if (sProg < S_MIN + 0.8f) return false;

        // Smooth scale fade-in only at the closed LV apex far behind camera
        scaleMul = smoothstepf(S_MIN + 0.8f, S_MIN + 3.6f, sProg);

        // Before Aortic Valve opens at t = 2.80s, cells starting inside LV (< 22.8) swirl inside LV without clipping closed valve!
        if (tSec < EJECT_OFFSET && ag.s0 < S_AORTIC_VALVE - 1.5f) {
            sProg = std::min(sProg, S_AORTIC_VALVE - 1.3f);
        }

        float turnStart = bf.spec.s - 4.2f * bf.spec.radius;
        if (sProg <= turnStart) {
            float preAlign = smoothstepf(turnStart - 16.0f, turnStart, sProg);
            float churn = (sProg < 22.0f) ? (tSec * (0.45f + 0.3f * ag.seed)) : (0.25f * std::sin(tSec * 0.7f + ag.seed * 5.0f));
            float baseAng = ag.theta + churn * (1.0f - preAlign);
            float ang = baseAng + wrapAngle(bf.spec.theta - baseAng) * preAlign * 0.72f;
            float rF  = lerpf(ag.rNorm, 0.58f, preAlign);
            worldPos = computeMainLumenPos(sProg, rF, ang, true);
        } else {
            float tBr = sProg - turnStart;
            float transLen = 4.5f * bf.spec.radius;
            float maxTBr = transLen + bf.spec.length - 1.2f;
            if (tBr >= maxTBr) return false;

            // Smooth scale fade-out deep inside the unseen dark branch tunnel!
            scaleMul *= (1.0f - smoothstepf(maxTBr - 5.0f, maxTBr, tBr));

            float preAng = ag.theta + wrapAngle(bf.spec.theta - ag.theta) * 0.72f;
            Vec3 p0 = computeMainLumenPos(turnStart, 0.58f, preAng, false);
            Vec3 m0 = spline.eval(turnStart).T * transLen;

            float brRadOff = ag.rNorm * 0.52f * bf.spec.radius;
            Vec3 radBr = bf.E1 * std::cos(ag.theta * 2.0f) + bf.E2 * std::sin(ag.theta * 2.0f);

            if (tBr < transLen) {
                float u = tBr / transLen;
                float u2 = u * u, u3 = u2 * u;
                Vec3 p1 = bf.evalBranchCenter(1.2f * bf.spec.radius) + radBr * brRadOff;
                Vec3 m1 = bf.D_axis * transLen;
                worldPos = p0 * (2*u3 - 3*u2 + 1) + m0 * (u3 - 2*u2 + u) + p1 * (-2*u3 + 3*u2) + m1 * (u3 - u2);
                flowDir = normalize(lerpV(spline.eval(turnStart).T, bf.D_axis, u));
            } else {
                float distDown = 1.2f * bf.spec.radius + (tBr - transLen);
                worldPos = bf.evalBranchCenter(distDown) + radBr * (brRadOff * (1.0f - 0.15f * distDown / bf.spec.length));
                flowDir = bf.D_axis;
            }
            oxy = 1.0f;
        }
    } else {
        // CONVERGE_TR0..3: Strictly monotonic pop-free venous convergence -> Right Atrium -> Tricuspid -> Right Ventricle!
        int bIdx = 4 + (static_cast<int>(ag.route) - static_cast<int>(CellRoute::CONVERGE_TR0));
        const auto& bf = bFrames[bIdx];

        float venDisp = std::max(0.0f, sHero - 155.0f) + std::max(0.0f, tSec - 16.0f) * 1.45f;
        float sProg = ag.s0 + venDisp;
        if (sProg > S_MAX - 1.0f) return false;

        float mergeEnd = bf.spec.s + 4.5f * bf.spec.radius;
        float brRadOff = ag.rNorm * 0.52f * bf.spec.radius;
        Vec3 radBr = bf.E1 * std::cos(ag.theta * 2.0f) + bf.E2 * std::sin(ag.theta * 2.0f);
        oxy = 0.0f;

        if (sProg < bf.spec.s) {
            float tDist = (bf.spec.s - sProg) + 1.0f * bf.spec.radius;
            float maxTDist = bf.spec.length - 1.0f;
            if (tDist >= maxTDist) return false;
            // Smooth scale fade-in deep inside the dark unseen venous tributary!
            scaleMul = 1.0f - smoothstepf(maxTDist - 5.0f, maxTDist, tDist);
            worldPos = bf.evalBranchCenter(tDist) + radBr * brRadOff;
            flowDir = bf.D_axis * -1.0f;
        } else if (sProg < mergeEnd) {
            float transLen = mergeEnd - bf.spec.s;
            float u = (sProg - bf.spec.s) / transLen;
            float u2 = u * u, u3 = u2 * u;

            Vec3 p0 = bf.evalBranchCenter(1.0f * bf.spec.radius) + radBr * brRadOff;
            Vec3 m0 = (bf.D_axis * -1.0f) * transLen;

            float postAng = bf.spec.theta + wrapAngle(ag.theta - bf.spec.theta) * 0.45f;
            Vec3 p1 = computeMainLumenPos(mergeEnd, lerpf(0.62f, ag.rNorm, 0.5f), postAng, false);
            Vec3 m1 = spline.eval(mergeEnd).T * transLen;

            worldPos = p0 * (2*u3 - 3*u2 + 1) + m0 * (u3 - 2*u2 + u) + p1 * (-2*u3 + 3*u2) + m1 * (u3 - u2);
            flowDir = normalize(lerpV(bf.D_axis * -1.0f, spline.eval(mergeEnd).T, u));
            oxy = 0.0f;
        } else {
            scaleMul = 1.0f - smoothstepf(S_MAX - 4.5f, S_MAX - 1.0f, sProg);
            float postAng = bf.spec.theta + wrapAngle(ag.theta - bf.spec.theta) * (0.45f + 0.55f * smoothstepf(mergeEnd, mergeEnd + 16.0f, sProg));
            worldPos = computeMainLumenPos(sProg, ag.rNorm, postAng + 0.25f * std::sin(tSec * 0.55f + ag.seed * 5.0f), true);
            oxy = 0.0f;
        }
    }

    if (scaleMul < 0.005f) return false;
    float finalScale = ag.scale * scaleMul;

    Mat4 tumble = rotateY(tSec * ag.rotFreq.y + ag.rotPhase.y)
                * rotateX(tSec * ag.rotFreq.x + ag.rotPhase.x)
                * rotateZ(tSec * ag.rotFreq.z + ag.rotPhase.z);

    Vec3 tumbX{tumble.m[0], tumble.m[1], tumble.m[2]};
    Vec3 tumbY{tumble.m[4], tumble.m[5], tumble.m[6]};
    Vec3 tumbZ = normalize(cross(tumbX, tumbY));

    if (deform > 0.001f && ag.cellKind == 0) {
        Vec3 F = normalize(flowDir);
        Vec3 ref = (std::abs(F.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 U0 = normalize(cross(ref, F));
        Vec3 V0 = cross(F, U0);

        float roll = ag.rotPhase.y + tSec * 0.42f;
        Vec3 Ur = U0 * std::cos(roll) + V0 * std::sin(roll);
        Vec3 Vr = V0 * std::cos(roll) - U0 * std::sin(roll);

        constexpr float TILT = 0.32f;
        Vec3 Z_cap = normalize(F * std::cos(TILT) + Vr * std::sin(TILT));
        Vec3 X_cap = Ur;
        Vec3 Z_mix = normalize(lerpV(tumbZ, Z_cap, deform));
        Vec3 X_mix = normalize(lerpV(tumbX, X_cap, deform));
        X_mix = normalize(X_mix - Z_mix * dot(X_mix, Z_mix));
        Vec3 Y_mix = normalize(cross(Z_mix, X_mix));
        outInst.model = makeBasisTransform(worldPos, X_mix, Y_mix, Z_mix, finalScale);
    } else {
        outInst.model = makeBasisTransform(worldPos, tumbX, tumbY, tumbZ, finalScale);
    }

    float typeCode = (ag.route == CellRoute::HERO_RBC) ? 0.5f : static_cast<float>(ag.cellKind);
    outInst.params = {oxy, deform, typeCode, ag.seed};
    return true;
}

// ============================================================================
// Main Vulkan Offscreen Renderer (45.0s @ 1920x1080 60fps -> FFmpeg H.264)
// ============================================================================

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "12_systemic_blood_circulation_raw.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";
        float durationSec = (argc > 3) ? std::stof(argv[3]) : 45.0f;

        VkOffscreenContext ctx;
        ctx.init(true);

        // 1. Build 3D Systemic Circulation Spline & 8 Branch Frames
        CirculationSpline spline;
        spline.build();
        auto bFrames = buildBranchFrames(spline);

        // 2. Build Vessel Mesh (Split into Opaque Vessels/Chambers + Semi-Transparent Capillary Endothelium!)
        std::vector<SysVesselVertex> vVerts;
        std::vector<uint32_t> opaqueInds, capTransInds;
        buildSystemicVesselMesh(spline, bFrames, vVerts, opaqueInds, capTransInds);
        std::vector<uint32_t> allVesselInds = opaqueInds;
        uint32_t capIndexOffset = static_cast<uint32_t>(allVesselInds.size());
        allVesselInds.insert(allVesselInds.end(), capTransInds.begin(), capTransInds.end());

        std::cout << "[Mesh] Vessel & Chambers: " << vVerts.size() << " verts ("
                  << opaqueInds.size() / 3 << " opaque tris + " << capTransInds.size() / 3 << " translucent capillary tris)\n";

        VkBuffer vVB, vIB;
        VkDeviceMemory vVBMem, vIBMem;
        createBuffer(ctx.device, ctx.physDev, vVerts.size() * sizeof(SysVesselVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vVB, vVBMem);
        createBuffer(ctx.device, ctx.physDev, allVesselInds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vIB, vIBMem);
        void* ptr = nullptr;
        vkMapMemory(ctx.device, vVBMem, 0, vVerts.size() * sizeof(SysVesselVertex), 0, &ptr);
        std::memcpy(ptr, vVerts.data(), vVerts.size() * sizeof(SysVesselVertex));
        vkUnmapMemory(ctx.device, vVBMem);
        vkMapMemory(ctx.device, vIBMem, 0, allVesselInds.size() * sizeof(uint32_t), 0, &ptr);
        std::memcpy(ptr, allVesselInds.data(), allVesselInds.size() * sizeof(uint32_t));
        vkUnmapMemory(ctx.device, vIBMem);

        // 3. Dynamic Valves, Papillary Muscles, Trabecular Bridges & Chordae Tendineae
        std::mt19937 rng(20261225);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        std::vector<TrabecularBridgeSpec> bridges;
        for (int i = 0; i < 14; ++i) {
            float s0 = -1.5f + (i % 7) * 2.6f + u01(rng) * 0.8f;
            float s1 = s0 + 2.8f + u01(rng) * 1.8f;
            float th0 = (i * 2.39996f) + u01(rng) * 0.3f;
            float th1 = th0 + (0.45f + 0.35f * u01(rng)) * ((i % 2 == 0) ? 1.0f : -1.0f);
            bridges.push_back({s0, th0, s1, th1, 0.77f + 0.08f * u01(rng), 0.34f + 0.14f * u01(rng), true});
        }
        for (int i = 0; i < 14; ++i) {
            float s0 = (S_TRICUSPID + 4.5f) + (i % 7) * 2.8f + u01(rng) * 0.7f;
            float s1 = s0 + 3.0f + u01(rng) * 1.6f;
            float th0 = (i * 2.39996f) + 0.5f;
            float th1 = th0 + (0.45f + 0.35f * u01(rng)) * ((i % 2 == 0) ? 1.0f : -1.0f);
            bridges.push_back({s0, th0, s1, th1, 0.78f + 0.08f * u01(rng), 0.32f + 0.14f * u01(rng), false});
        }

        std::vector<SysValveVertex> valveVerts;
        std::vector<uint32_t> valveInds;
        buildDynamicCardiacStructures(spline, bridges, evalCardiacState(0.0f), 0.0f, valveVerts, valveInds);
        const size_t MAX_VALVE_VERTS = valveVerts.size() + 256;
        const size_t MAX_VALVE_INDS  = valveInds.size() + 512;

        VkBuffer valveVB, valveIB;
        VkDeviceMemory valveVBMem, valveIBMem;
        createBuffer(ctx.device, ctx.physDev, MAX_VALVE_VERTS * sizeof(SysValveVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, valveVB, valveVBMem);
        createBuffer(ctx.device, ctx.physDev, MAX_VALVE_INDS * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, valveIB, valveIBMem);
        SysValveVertex* valveVBMapped = nullptr;
        vkMapMemory(ctx.device, valveVBMem, 0, MAX_VALVE_VERTS * sizeof(SysValveVertex), 0, reinterpret_cast<void**>(&valveVBMapped));
        vkMapMemory(ctx.device, valveIBMem, 0, valveInds.size() * sizeof(uint32_t), 0, &ptr);
        std::memcpy(ptr, valveInds.data(), valveInds.size() * sizeof(uint32_t));
        vkUnmapMemory(ctx.device, valveIBMem);

        // 4. Build RBC, WBC, Platelet & Extravascular Tissue-Cell Sphere Base Meshes
        std::vector<CellVertex> rbcVerts, wbcVerts, pltVerts, sphVerts;
        std::vector<uint32_t> rbcInds, wbcInds, pltInds, sphInds;
        buildRBCMesh(rbcVerts, rbcInds);
        buildWBCMesh(wbcVerts, wbcInds);
        buildPlateletMesh(pltVerts, pltInds);
        buildUnitSphereMesh(sphVerts, sphInds);

        auto uploadCellMesh = [&](const std::vector<CellVertex>& cv, const std::vector<uint32_t>& ci,
                                  VkBuffer& vb, VkDeviceMemory& vbm, VkBuffer& ib, VkDeviceMemory& ibm) {
            createBuffer(ctx.device, ctx.physDev, cv.size() * sizeof(CellVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vb, vbm);
            createBuffer(ctx.device, ctx.physDev, ci.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ib, ibm);
            vkMapMemory(ctx.device, vbm, 0, cv.size() * sizeof(CellVertex), 0, &ptr);
            std::memcpy(ptr, cv.data(), cv.size() * sizeof(CellVertex));
            vkUnmapMemory(ctx.device, vbm);
            vkMapMemory(ctx.device, ibm, 0, ci.size() * sizeof(uint32_t), 0, &ptr);
            std::memcpy(ptr, ci.data(), ci.size() * sizeof(uint32_t));
            vkUnmapMemory(ctx.device, ibm);
        };

        VkBuffer rbcVB, rbcIB, wbcVB, wbcIB, pltVB, pltIB, sphVB, sphIB;
        VkDeviceMemory rbcVBMem, rbcIBMem, wbcVBMem, wbcIBMem, pltVBMem, pltIBMem, sphVBMem, sphIBMem;
        uploadCellMesh(rbcVerts, rbcInds, rbcVB, rbcVBMem, rbcIB, rbcIBMem);
        uploadCellMesh(wbcVerts, wbcInds, wbcVB, wbcVBMem, wbcIB, wbcIBMem);
        uploadCellMesh(pltVerts, pltInds, pltVB, pltVBMem, pltIB, pltIBMem);
        uploadCellMesh(sphVerts, sphInds, sphVB, sphVBMem, sphIB, sphIBMem);

        // 5. Build 3D Extravascular Parenchymal Tissue Cells (with volumetric 3D Nuclei inside!)
        //    Spaced organically outside the translucent Systemic Capillary!
        std::vector<SysCellInstance> tissueCellsInst;
        for (int ring = 0; ring < 24; ++ring) {
            float sC = (S_CAP_START + 0.4f) + (ring / 23.0f) * (S_CAP_END - S_CAP_START - 1.6f);
            SplineSample smp = spline.eval(sC);
            for (int layer = 0; layer < 2; ++layer) {
                int nAround = (layer == 0) ? 7 : 10;
                for (int k = 0; k < nAround; ++k) {
                    float ang = (k + 0.5f * (ring % 2) + 0.22f * (u01(rng) - 0.5f)) * (2.0f * PI / nAround);
                    float cellScale = (layer == 0) ? (0.58f + 0.16f * u01(rng)) : (0.85f + 0.28f * u01(rng));
                    float rCenter = smp.radius + cellScale + ((layer == 0) ? (0.22f + 0.18f * u01(rng)) : (1.15f + 0.55f * u01(rng)));
                    Vec3 radial = smp.N * std::cos(ang) + smp.B * std::sin(ang);
                    Vec3 cPos = smp.pos + radial * rCenter + smp.T * ((u01(rng) - 0.5f) * 0.35f);

                    Mat4 rot = rotateY(u01(rng) * 6.28f) * rotateX(u01(rng) * 6.28f);
                    Vec3 X{rot.m[0], rot.m[1], rot.m[2]};
                    Vec3 Y{rot.m[4], rot.m[5], rot.m[6]};
                    Vec3 Z = normalize(cross(X, Y));
                    float seed = u01(rng);

                    tissueCellsInst.push_back({makeBasisTransform(cPos, X, Y * 0.90f, Z, cellScale), {1.0f, 0.0f, smp.oxy, seed}});
                }
            }
        }
        const uint32_t numTissueCells = static_cast<uint32_t>(tissueCellsInst.size());

        VkBuffer extraInstBuf;
        VkDeviceMemory extraInstMem;
        createBuffer(ctx.device, ctx.physDev, tissueCellsInst.size() * sizeof(SysCellInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, extraInstBuf, extraInstMem);
        vkMapMemory(ctx.device, extraInstMem, 0, tissueCellsInst.size() * sizeof(SysCellInstance), 0, &ptr);
        std::memcpy(ptr, tissueCellsInst.data(), tissueCellsInst.size() * sizeof(SysCellInstance));
        vkUnmapMemory(ctx.device, extraInstMem);

        // 6. Populate Pop-Free Blood Cell Ecosystem
        std::vector<BloodCellAgent> rbcAgents, wbcAgents, pltAgents;
        auto randRot = [&]() -> Vec3 { return {0.6f + u01(rng) * 1.3f, 0.6f + u01(rng) * 1.3f, 0.5f + u01(rng) * 1.1f}; };
        auto randPhs = [&]() -> Vec3 { return {u01(rng) * 6.28f, u01(rng) * 6.28f, u01(rng) * 6.28f}; };

        // Hero RBC (#0)
        rbcAgents.push_back({CellRoute::HERO_RBC, 0, 0.0f, 0.0f, 0.0f, 0.42f, {0.85f, 1.10f, 0.70f}, {0.3f, 0.65f, 0.5f}, 0.5f});

        // 20 Single-File Capillary Companion RBCs
        for (int k = 1; k <= 11; ++k) {
            rbcAgents.push_back({CellRoute::CAPILLARY_SINGLE_FILE, 0, static_cast<float>(k),
                                 0.15f + 0.55f * u01(rng), u01(rng) * 6.283f, 0.41f + 0.02f * u01(rng),
                                 randRot(), randPhs(), u01(rng)});
        }
        for (int k = 2; k <= 10; ++k) {
            rbcAgents.push_back({CellRoute::CAPILLARY_SINGLE_FILE, 0, -static_cast<float>(k) - 0.5f,
                                 0.15f + 0.55f * u01(rng), u01(rng) * 6.283f, 0.39f + 0.02f * u01(rng),
                                 randRot(), randPhs(), u01(rng)});
        }

        // 520 Pop-Free Arterial Diverging RBCs (130 per Branch 0..3, spanning [-155, s_b + 16] monotonically!)
        for (int b = 0; b < 4; ++b) {
            CellRoute rt = static_cast<CellRoute>(static_cast<int>(CellRoute::DIVERGE_BR0) + b);
            float sSpanMin = -155.0f;
            float sSpanMax = BRANCHES[b].s + 14.0f;
            for (int i = 0; i < 130; ++i) {
                float s0 = sSpanMin + ((i + u01(rng)) / 130.0f) * (sSpanMax - sSpanMin);
                rbcAgents.push_back({rt, 0, s0, 0.20f + 0.74f * std::sqrt(u01(rng)),
                                     u01(rng) * 6.283f, 0.36f + 0.08f * u01(rng),
                                     randRot(), randPhs(), u01(rng)});
            }
        }

        // 480 Pop-Free Venous Converging RBCs (120 per Tributary 0..3, spanning deep tributary to Right Ventricle!)
        for (int b = 0; b < 4; ++b) {
            CellRoute rt = static_cast<CellRoute>(static_cast<int>(CellRoute::CONVERGE_TR0) + b);
            float sSpanMin = BRANCHES[4 + b].s - BRANCHES[4 + b].length - 125.0f;
            float sSpanMax = S_MAX - 5.0f;
            for (int i = 0; i < 120; ++i) {
                float s0 = sSpanMin + ((i + u01(rng)) / 120.0f) * (sSpanMax - sSpanMin);
                rbcAgents.push_back({rt, 0, s0, 0.18f + 0.76f * std::sqrt(u01(rng)),
                                     u01(rng) * 6.283f, 0.36f + 0.08f * u01(rng),
                                     randRot(), randPhs(), u01(rng)});
            }
        }

        // 44 Pop-Free Sculpted White Blood Cells (24 diverging into Arterial Branches 0..3, 20 converging from Venous Tributaries 1..3)
        for (int b = 0; b < 4; ++b) {
            CellRoute rt = static_cast<CellRoute>(static_cast<int>(CellRoute::DIVERGE_BR0) + b);
            float sSpanMin = -150.0f, sSpanMax = BRANCHES[b].s + 10.0f;
            for (int i = 0; i < 6; ++i) {
                float s0 = sSpanMin + ((i + 0.5f * u01(rng)) / 6.0f) * (sSpanMax - sSpanMin);
                wbcAgents.push_back({rt, 1, s0, 0.30f + 0.54f * u01(rng),
                                     u01(rng) * 6.283f, 0.56f + 0.10f * u01(rng),
                                     randRot() * 0.45f, randPhs(), u01(rng)});
            }
        }
        for (int b = 1; b < 4; ++b) {
            CellRoute rt = static_cast<CellRoute>(static_cast<int>(CellRoute::CONVERGE_TR0) + b);
            float sSpanMin = BRANCHES[4 + b].s - BRANCHES[4 + b].length - 120.0f, sSpanMax = S_MAX - 8.0f;
            for (int i = 0; i < 7; ++i) {
                float s0 = sSpanMin + ((i + 0.5f * u01(rng)) / 7.0f) * (sSpanMax - sSpanMin);
                wbcAgents.push_back({rt, 1, s0, 0.28f + 0.55f * u01(rng),
                                     u01(rng) * 6.283f, 0.56f + 0.10f * u01(rng),
                                     randRot() * 0.45f, randPhs(), u01(rng)});
            }
        }

        // 192 Pop-Free Platelets
        for (int b = 0; b < 4; ++b) {
            CellRoute rtA = static_cast<CellRoute>(static_cast<int>(CellRoute::DIVERGE_BR0) + b);
            CellRoute rtV = static_cast<CellRoute>(static_cast<int>(CellRoute::CONVERGE_TR0) + b);
            for (int i = 0; i < 24; ++i) {
                float s0A = -155.0f + ((i + u01(rng)) / 24.0f) * (BRANCHES[b].s + 167.0f);
                float s0V = (BRANCHES[4 + b].s - 145.0f) + ((i + u01(rng)) / 24.0f) * (S_MAX - BRANCHES[4 + b].s + 140.0f);
                pltAgents.push_back({rtA, 2, s0A, 0.28f + 0.65f * u01(rng),
                                     u01(rng) * 6.283f, 0.12f + 0.04f * u01(rng), randRot() * 1.5f, randPhs(), u01(rng)});
                pltAgents.push_back({rtV, 2, s0V, 0.25f + 0.68f * u01(rng),
                                     u01(rng) * 6.283f, 0.12f + 0.04f * u01(rng), randRot() * 1.5f, randPhs(), u01(rng)});
            }
        }

        const size_t MAX_INSTANCES = rbcAgents.size() + wbcAgents.size() + pltAgents.size();
        VkBuffer instBuf;
        VkDeviceMemory instMem;
        createBuffer(ctx.device, ctx.physDev, MAX_INSTANCES * sizeof(SysCellInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, instBuf, instMem);
        SysCellInstance* instMapped = nullptr;
        vkMapMemory(ctx.device, instMem, 0, MAX_INSTANCES * sizeof(SysCellInstance), 0, reinterpret_cast<void**>(&instMapped));

        // 7. Dynamic Particles Buffer (2,000 Plasma Motes + 1,000 Capillary O2 Gas-Exchange Diffusion Particles)
        constexpr uint32_t NUM_PLASMA = 2000;
        constexpr uint32_t NUM_O2     = 1000;
        constexpr uint32_t MAX_PARTICLES = NUM_PLASMA + NUM_O2;

        struct ParticleSeed { float sRel, rFrac, theta, size, speed, phase; };
        std::vector<ParticleSeed> plasmaSeeds(NUM_PLASMA), o2Seeds(NUM_O2);
        for (uint32_t i = 0; i < NUM_PLASMA; ++i) {
            plasmaSeeds[i] = {u01(rng) * 56.0f - 14.0f, std::sqrt(u01(rng)) * 0.92f,
                              u01(rng) * 2.0f * PI, 0.25f + 0.55f * u01(rng), 0.7f + 0.7f * u01(rng), u01(rng)};
        }
        for (uint32_t i = 0; i < NUM_O2; ++i) {
            o2Seeds[i] = {S_CAP_START - 0.5f + u01(rng) * (S_CAP_END - S_CAP_START + 1.0f),
                          u01(rng), u01(rng) * 2.0f * PI, 0.14f + 0.18f * u01(rng),
                          0.35f + 0.45f * u01(rng), u01(rng)};
        }

        VkBuffer partVB;
        VkDeviceMemory partVBMem;
        createBuffer(ctx.device, ctx.physDev, MAX_PARTICLES * sizeof(SysParticleVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, partVB, partVBMem);
        SysParticleVertex* partMapped = nullptr;
        vkMapMemory(ctx.device, partVBMem, 0, MAX_PARTICLES * sizeof(SysParticleVertex), 0, reinterpret_cast<void**>(&partMapped));

        // 8. Pipelines
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ScenePush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VkPipelineLayout layout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout));

        VkShaderModule modVesselVert = createShaderModule(ctx.device, shaderDir + "/sys_vessel.vert.spv");
        VkShaderModule modVesselFrag = createShaderModule(ctx.device, shaderDir + "/sys_vessel.frag.spv");
        VkShaderModule modValveVert  = createShaderModule(ctx.device, shaderDir + "/sys_valve.vert.spv");
        VkShaderModule modValveFrag  = createShaderModule(ctx.device, shaderDir + "/sys_valve.frag.spv");
        VkShaderModule modCellVert   = createShaderModule(ctx.device, shaderDir + "/sys_cell.vert.spv");
        VkShaderModule modCellFrag   = createShaderModule(ctx.device, shaderDir + "/sys_cell.frag.spv");
        VkShaderModule modExtraVert  = createShaderModule(ctx.device, shaderDir + "/sys_extra.vert.spv");
        VkShaderModule modExtraFrag  = createShaderModule(ctx.device, shaderDir + "/sys_extra.frag.spv");
        VkShaderModule modPartVert   = createShaderModule(ctx.device, shaderDir + "/sys_particle.vert.spv");
        VkShaderModule modPartFrag   = createShaderModule(ctx.device, shaderDir + "/sys_particle.frag.spv");

        VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0, 1};
        VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};

        // Vessel Opaque & Translucent Capillary Endothelium Pipelines
        VkPipeline vesselPipe, capTransPipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modVesselVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modVesselFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(SysVesselVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[4]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SysVesselVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SysVesselVertex, centerMask)},
                {2, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SysVesselVertex, normal)},
                {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SysVesselVertex, meta)}
            };
            VkPipelineVertexInputStateCreateInfo vis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vib, 4, via};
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

            // Semi-transparent capillary membrane pipeline (alpha blend over 3D extravascular tissue cells!)
            ds.depthWriteEnable = VK_FALSE;
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &capTransPipe));
        }

        // Valve Pipeline
        VkPipeline valvePipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modValveVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modValveFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(SysValveVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription via[3]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SysValveVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SysValveVertex, normal)},
                {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SysValveVertex, meta)}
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
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &valvePipe));
        }

        // Instanced Blood Cells & Extravascular Tissue-Cell (Opaque Nuclei + Translucent Cytoplasm) Pipelines
        VkPipeline cellPipe, extraOpaquePipe, extraTransPipe;
        {
            VkPipelineShaderStageCreateInfo stCell[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modCellVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modCellFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib[2]{
                {0, sizeof(CellVertex), VK_VERTEX_INPUT_RATE_VERTEX},
                {1, sizeof(SysCellInstance), VK_VERTEX_INPUT_RATE_INSTANCE}
            };
            VkVertexInputAttributeDescription via[7]{
                {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CellVertex, pos)},
                {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(CellVertex, normal)},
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
            gpci.stageCount = 2; gpci.pStages = stCell; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &cellPipe));

            VkPipelineShaderStageCreateInfo stExtra[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modExtraVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modExtraFrag, "main", nullptr}
            };
            gpci.pStages = stExtra;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &extraOpaquePipe));

            ds.depthWriteEnable = VK_FALSE;
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &extraTransPipe));
        }

        // Particle Pipeline
        VkPipeline particlePipe;
        {
            VkPipelineShaderStageCreateInfo st[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, modPartVert, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, modPartFrag, "main", nullptr}
            };
            VkVertexInputBindingDescription vib{0, sizeof(SysParticleVertex), VK_VERTEX_INPUT_RATE_VERTEX};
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
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.alphaBlendOp = VK_BLEND_OP_ADD; cba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cba};
            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 2; gpci.pStages = st; gpci.pVertexInputState = &vis; gpci.pInputAssemblyState = &ias;
            gpci.pViewportState = &vps; gpci.pRasterizationState = &rs; gpci.pMultisampleState = &ms;
            gpci.pDepthStencilState = &ds; gpci.pColorBlendState = &cb; gpci.layout = layout; gpci.renderPass = ctx.renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &particlePipe));
        }

        // 9. Render Loop (2,700 frames @ 60fps = 45.0s)
        const uint32_t TOTAL_FRAMES = static_cast<uint32_t>(std::round(durationSec * FPS));
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float tSec = (static_cast<float>(f) / FPS) * (45.0f / durationSec);
            CardiacState cs = evalCardiacState(tSec);
            float sHero = evalHeroArcS(tSec);
            SplineSample heroSmp = spline.eval(sHero);

            float capFactor = smoothstepf(S_CAP_START - 6.5f, S_CAP_START + 0.5f, sHero)
                            * (1.0f - smoothstepf(S_CAP_END - 0.5f, S_CAP_END + 6.0f, sHero));
            float followDist = lerpf(clampf(1.55f + 0.25f * heroSmp.radius, 1.85f, 3.40f), 1.32f, capFactor);
            float sCam = std::max(S_MIN + 1.2f, sHero - followDist);
            SplineSample camSmp = spline.eval(sCam);

            Vec3 floatOff = (camSmp.B * (0.26f * std::sin(tSec * 0.65f)) + camSmp.N * (0.20f * std::cos(tSec * 0.50f) + 0.14f))
                          * clampf((camSmp.radius - 0.55f) / 3.0f, 0.0f, 1.0f);
            Vec3 capOff   = (camSmp.N * 0.15f + camSmp.B * -0.14f) * capFactor;
            Vec3 camPos   = camSmp.pos + floatOff + capOff;

            float baseLook = clampf(3.6f + 1.20f * heroSmp.radius, 4.2f, 8.2f);
            float lookAhead = lerpf(baseLook, 3.20f, capFactor);
            SplineSample tgtSmp = spline.eval(std::min(S_MAX - 0.5f, sHero + lookAhead));
            Vec3 camTarget = lerpV(heroSmp.pos, tgtSmp.pos, lerpf(0.76f, 0.88f, capFactor));

            float fovDeg = lerpf(64.0f, 69.0f, capFactor);
            Mat4 vpMat = perspectiveVK(fovDeg * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.06f, 80.0f)
                       * lookAt(camPos, camTarget, camSmp.N);

            buildDynamicCardiacStructures(spline, bridges, cs, tSec, valveVerts, valveInds);
            std::memcpy(valveVBMapped, valveVerts.data(), valveVerts.size() * sizeof(SysValveVertex));

            uint32_t rbcCount = 0, wbcCount = 0, pltCount = 0;
            uint32_t rbcOffset = 0;
            for (const auto& ag : rbcAgents) {
                if (evaluateCellTransform(ag, tSec, sHero, sCam, cs, spline, bFrames, instMapped[rbcOffset + rbcCount])) {
                    ++rbcCount;
                }
            }
            uint32_t wbcOffset = rbcOffset + rbcCount;
            for (const auto& ag : wbcAgents) {
                if (evaluateCellTransform(ag, tSec, sHero, sCam, cs, spline, bFrames, instMapped[wbcOffset + wbcCount])) {
                    ++wbcCount;
                }
            }
            uint32_t pltOffset = wbcOffset + wbcCount;
            for (const auto& ag : pltAgents) {
                if (evaluateCellTransform(ag, tSec, sHero, sCam, cs, spline, bFrames, instMapped[pltOffset + pltCount])) {
                    ++pltCount;
                }
            }

            uint32_t activeParticles = 0;
            float oxyEnv = heroSmp.oxy;
            for (uint32_t i = 0; i < NUM_PLASMA; ++i) {
                const auto& ps = plasmaSeeds[i];
                float sRel = std::fmod(ps.sRel + tSec * 3.5f * ps.speed + 112.0f, 56.0f) - 14.0f;
                float sP = sCam + sRel;
                if (sP < S_MIN + 0.5f || sP > S_MAX - 0.5f) continue;
                SplineSample smp = spline.eval(sP);
                float r = ps.rFrac * smp.radius * 0.90f;
                float ang = ps.theta + 0.25f * std::sin(tSec + ps.phase * 6.28f);
                Vec3 pos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * r;

                Vec3 artCol = (i % 3 == 0) ? Vec3{1.0f, 0.72f, 0.35f} : Vec3{1.0f, 0.32f, 0.26f};
                Vec3 venCol = (i % 3 == 0) ? Vec3{0.52f, 0.38f, 0.78f} : Vec3{0.48f, 0.14f, 0.36f};
                Vec3 c = lerpV(venCol, artCol, smp.oxy);
                partMapped[activeParticles++] = {{pos.x, pos.y, pos.z, ps.size}, {c.x, c.y, c.z, 0.48f}};
            }

            // O2 Diffusion Particles: lift off folded RBCs (r ~ 0.18) and penetrate through translucent endothelium into 3D Tissue Cells (r -> 1.85)!
            if (sHero > S_CAP_START - 12.0f && sHero < S_CAP_END + 10.0f) {
                for (uint32_t i = 0; i < NUM_O2; ++i) {
                    const auto& os = o2Seeds[i];
                    float life = std::fmod(os.phase + tSec * os.speed * 0.55f, 1.0f);
                    float sP = os.sRel + 0.45f * life;
                    SplineSample smp = spline.eval(sP);
                    float rDiff = lerpf(0.18f, 1.85f, life);
                    float ang = os.theta + 0.35f * life;
                    Vec3 pos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * rDiff;

                    float alpha = std::sin(life * PI) * 0.95f;
                    Vec3 o2Col = lerpV(Vec3{1.0f, 0.95f, 0.65f}, Vec3{0.42f, 0.95f, 1.0f}, life) * 1.35f;
                    partMapped[activeParticles++] = {{pos.x, pos.y, pos.z, os.size * (1.8f + 0.8f * life)},
                                                     {o2Col.x, o2Col.y, o2Col.z, alpha}};
                }
            }

            float fadeAlpha = smoothstepf(0.0f, 0.50f, tSec) * (1.0f - smoothstepf(44.00f, 44.98f, tSec));
            float chamberClear = (1.0f - smoothstepf(16.0f, 34.0f, sHero)) + smoothstepf(S_RA_START - 4.0f, S_RA_START + 6.0f, sHero);
            float fogDensity = lerpf(0.0055f, 0.0020f, clampf(chamberClear, 0.0f, 1.0f));
            fogDensity = lerpf(fogDensity, 0.018f, capFactor);

            ScenePush pc{};
            pc.viewProj    = vpMat;
            pc.camPosTime  = {camPos.x, camPos.y, camPos.z, tSec};
            pc.envParams   = {oxyEnv, cs.lvSystole, fadeAlpha, fogDensity};
            pc.pulseParams = {cs.beatPhase, cs.raSystole, S_AORTA_START, 0.5f + 0.5f * std::sin(tSec * 3.2f)};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            Vec3 rawFog = lerpV(Vec3{0.0045f, 0.0005f, 0.0035f}, Vec3{0.0110f, 0.0007f, 0.0014f}, oxyEnv);
            auto aces1 = [](float x) { return clampf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f); };
            Vec3 clearRGB{
                std::pow(aces1(rawFog.x), 1.0f / 2.2f) * fadeAlpha,
                std::pow(aces1(rawFog.y), 1.0f / 2.2f) * fadeAlpha,
                std::pow(aces1(rawFog.z), 1.0f / 2.2f) * fadeAlpha
            };

            VkClearValue clears[2]{};
            clears[0].color = {{clearRGB.x, clearRGB.y, clearRGB.z, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer,
                                       {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ScenePush), &pc);
            VkDeviceSize zeroOff = 0;

            // Pass 1: Opaque Vessel Lumen + Chambers + 8 Side Branches
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vesselPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, vIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(opaqueInds.size()), 1, 0, 0, 0);

            // Pass 2: 3D Extravascular Tissue Cells Outside Capillary (with volumetric 3D Nuclei & crisp depth occlusion!)
            if (sHero > S_CAP_START - 12.0f && sHero < S_CAP_END + 12.0f) {
                VkBuffer eBufs[2]{sphVB, extraInstBuf};
                VkDeviceSize eOffs[2]{0, 0};
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, extraOpaquePipe);
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, eBufs, eOffs);
                vkCmdBindIndexBuffer(ctx.cmd, sphIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(sphInds.size()), numTissueCells, 0, 0, 0);
            }

            // Pass 3: Opaque Valves, Trabeculae & Chordae
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, valvePipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &valveVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, valveIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(valveInds.size()), 1, 0, 0, 0);

            // Pass 4: Opaque Instanced Blood Cells (RBCs, WBCs, Platelets)
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cellPipe);
            if (rbcCount > 0) {
                VkBuffer bufs[2]{rbcVB, instBuf};
                VkDeviceSize offs[2]{0, rbcOffset * sizeof(SysCellInstance)};
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, bufs, offs);
                vkCmdBindIndexBuffer(ctx.cmd, rbcIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(rbcInds.size()), rbcCount, 0, 0, 0);
            }
            if (wbcCount > 0) {
                VkBuffer bufs[2]{wbcVB, instBuf};
                VkDeviceSize offs[2]{0, wbcOffset * sizeof(SysCellInstance)};
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, bufs, offs);
                vkCmdBindIndexBuffer(ctx.cmd, wbcIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(wbcInds.size()), wbcCount, 0, 0, 0);
            }
            if (pltCount > 0) {
                VkBuffer bufs[2]{pltVB, instBuf};
                VkDeviceSize offs[2]{0, pltOffset * sizeof(SysCellInstance)};
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, bufs, offs);
                vkCmdBindIndexBuffer(ctx.cmd, pltIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(pltInds.size()), pltCount, 0, 0, 0);
            }

            // Pass 5: Semi-Transparent Capillary Endothelial Wall (blends cleanly over Tissue Cells outside & occluded by foreground RBCs!)
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, capTransPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, vIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(capTransInds.size()), 1, capIndexOffset, 0, 0);

            // Pass 6: Additive O2 Gas-Exchange & Plasma Particles
            if (activeParticles > 0) {
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particlePipe);
                vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &partVB, &zeroOff);
                vkCmdDraw(ctx.cmd, activeParticles, 1, 0, 0);
            }

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);

            if ((f + 1) % 450 == 0 || f == TOTAL_FRAMES - 1) {
                std::cout << "[Render 12] Frame " << (f + 1) << " / " << TOTAL_FRAMES
                          << " (t=" << tSec << "s, sHero=" << sHero << ")\n";
            }
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg encoding failed");
        vkDeviceWaitIdle(ctx.device);

        vkUnmapMemory(ctx.device, valveVBMem);
        vkUnmapMemory(ctx.device, instMem);
        vkUnmapMemory(ctx.device, partVBMem);

        vkDestroyBuffer(ctx.device, vVB, nullptr);          vkFreeMemory(ctx.device, vVBMem, nullptr);
        vkDestroyBuffer(ctx.device, vIB, nullptr);          vkFreeMemory(ctx.device, vIBMem, nullptr);
        vkDestroyBuffer(ctx.device, valveVB, nullptr);      vkFreeMemory(ctx.device, valveVBMem, nullptr);
        vkDestroyBuffer(ctx.device, valveIB, nullptr);      vkFreeMemory(ctx.device, valveIBMem, nullptr);
        vkDestroyBuffer(ctx.device, rbcVB, nullptr);        vkFreeMemory(ctx.device, rbcVBMem, nullptr);
        vkDestroyBuffer(ctx.device, rbcIB, nullptr);        vkFreeMemory(ctx.device, rbcIBMem, nullptr);
        vkDestroyBuffer(ctx.device, wbcVB, nullptr);        vkFreeMemory(ctx.device, wbcVBMem, nullptr);
        vkDestroyBuffer(ctx.device, wbcIB, nullptr);        vkFreeMemory(ctx.device, wbcIBMem, nullptr);
        vkDestroyBuffer(ctx.device, pltVB, nullptr);        vkFreeMemory(ctx.device, pltVBMem, nullptr);
        vkDestroyBuffer(ctx.device, pltIB, nullptr);        vkFreeMemory(ctx.device, pltIBMem, nullptr);
        vkDestroyBuffer(ctx.device, sphVB, nullptr);        vkFreeMemory(ctx.device, sphVBMem, nullptr);
        vkDestroyBuffer(ctx.device, sphIB, nullptr);        vkFreeMemory(ctx.device, sphIBMem, nullptr);
        vkDestroyBuffer(ctx.device, extraInstBuf, nullptr); vkFreeMemory(ctx.device, extraInstMem, nullptr);
        vkDestroyBuffer(ctx.device, instBuf, nullptr);      vkFreeMemory(ctx.device, instMem, nullptr);
        vkDestroyBuffer(ctx.device, partVB, nullptr);       vkFreeMemory(ctx.device, partVBMem, nullptr);

        vkDestroyPipeline(ctx.device, vesselPipe, nullptr);
        vkDestroyPipeline(ctx.device, capTransPipe, nullptr);
        vkDestroyPipeline(ctx.device, valvePipe, nullptr);
        vkDestroyPipeline(ctx.device, cellPipe, nullptr);
        vkDestroyPipeline(ctx.device, extraOpaquePipe, nullptr);
        vkDestroyPipeline(ctx.device, extraTransPipe, nullptr);
        vkDestroyPipeline(ctx.device, particlePipe, nullptr);

        vkDestroyShaderModule(ctx.device, modVesselVert, nullptr);
        vkDestroyShaderModule(ctx.device, modVesselFrag, nullptr);
        vkDestroyShaderModule(ctx.device, modValveVert, nullptr);
        vkDestroyShaderModule(ctx.device, modValveFrag, nullptr);
        vkDestroyShaderModule(ctx.device, modCellVert, nullptr);
        vkDestroyShaderModule(ctx.device, modCellFrag, nullptr);
        vkDestroyShaderModule(ctx.device, modExtraVert, nullptr);
        vkDestroyShaderModule(ctx.device, modExtraFrag, nullptr);
        vkDestroyShaderModule(ctx.device, modPartVert, nullptr);
        vkDestroyShaderModule(ctx.device, modPartFrag, nullptr);

        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        ctx.destroy();
        std::cout << "[Done] Rendered " << TOTAL_FRAMES << " frames -> " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

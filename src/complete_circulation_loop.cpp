#include "vk_common.hpp"
#include <algorithm>
#include <array>
#include <random>

// ============================================================================
// 13_complete_blood_circulation_loop.cpp
// 75.0s (4,500 frames @ 1080p60) Frame-Exact Seamless Double Circulation:
// Left Ventricle -> Aortic Valve -> Systemic Arteries (4 Y-Forks)
// -> Systemic Capillary (Translucent Endothelium + 3D Parenchymal Tissue Cells & Nuclei outside, O2 out)
// -> Systemic Veins (4 Tributaries + 2 Bicuspid Venous Valves)
// -> Right Atrium -> Tricuspid Valve (+36 Chordae) -> Right Ventricle
// -> Pulmonary Valve -> Pulmonary Arteries (Deoxygenated Pulsatile + 3 Y-Forks)
// -> Pulmonary Capillary (Translucent Endothelium + 3D Breathing Pulmonary Alveoli outside, O2 in / CO2 out)
// -> Pulmonary Veins (Oxygenated Slow Return + 3 Tributaries)
// -> Left Atrium -> Mitral Bicuspid Valve (+24 Chordae) -> Seamlessly back to Frame 0 Left Ventricle!
// ============================================================================

struct SysVesselVertex {
    Vec3 pos;
    Vec4 centerMask;
    Vec3 normal;
    Vec4 meta; // x = u, y = arcS, z = zoneParam, w = localOxy
};

struct SysValveVertex {
    Vec3 pos;
    Vec3 normal;
    Vec4 meta; // x = u, y = v, z = matType (0=leaflet, 1=chorda, 2=muscle), w = localOxy
};

struct CellVertex {
    Vec3 pos;
    Vec3 normal;
};

struct SysCellInstance {
    Mat4 model;
    Vec4 params;
};

struct SysParticleVertex {
    Vec4 posSize;
    Vec4 colAlpha;
};

struct ScenePush {
    Mat4 viewProj;
    Vec4 camPosTime;
    Vec4 envParams;
    Vec4 pulseParams;
};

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

inline float wrapPeriod(float s, float L) {
    float r = std::fmod(s, L);
    if (r < 0.0f) r += L;
    return r;
}

inline float signedPeriodicDelta(float a, float b, float L) {
    float d = std::fmod(a - b, L);
    if (d >  0.5f * L) d -= L;
    if (d < -0.5f * L) d += L;
    return d;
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
// Normalized Loop Landmarks (fraction f = s / L in [0, 1))
// ============================================================================

constexpr float F_HERO_START      = 0.008f; // Inside Left Ventricle (Frame 0 == Frame 4500!)
constexpr float F_AORTIC_VALVE    = 0.048f; // 3-cusp Aortic Semilunar Valve
constexpr float F_SCAP_START      = 0.258f; // Systemic Capillary entrance
constexpr float F_SCAP_END        = 0.292f; // Systemic Capillary exit
constexpr float F_RA_START        = 0.432f; // Right Atrium entrance
constexpr float F_TRICUSPID       = 0.468f; // 3-leaflet Tricuspid Valve (+36 Chordae)
constexpr float F_PULM_VALVE      = 0.524f; // 3-cusp Pulmonary Semilunar Valve
constexpr float F_PCAP_START      = 0.682f; // Pulmonary Capillary entrance (surrounded by 3D Alveoli!)
constexpr float F_PCAP_END        = 0.718f; // Pulmonary Capillary exit
constexpr float F_LA_START        = 0.922f; // Left Atrium entrance
constexpr float F_MITRAL          = 0.962f; // 2-leaflet Mitral Bicuspid Valve (+24 Chordae) -> enters LV [0.962..1.048]

constexpr float F_VENOUS_VALVE_1  = 0.355f;
constexpr float F_VENOUS_VALVE_2  = 0.395f;

struct BranchFracSpec {
    float fPos;
    float theta;
    float radius;
    float length;
    bool isDiverging;
    bool isPulmonary; // determines blood oxygenation color inside branch!
};

static const std::array<BranchFracSpec, 14> BRANCH_SPECS = {{
    // 0..3: 4 Systemic Arterial Diverging Y-Forks (oxy = 1.0)
    {0.098f,  0.65f, 2.15f, 25.0f, true,  false},
    {0.145f, -2.45f, 1.72f, 23.0f, true,  false},
    {0.190f,  2.35f, 1.32f, 21.0f, true,  false},
    {0.230f, -0.78f, 0.96f, 19.0f, true,  false},
    // 4..7: 4 Systemic Venous Converging Tributaries (oxy = 0.0)
    {0.312f,  1.95f, 1.05f, 22.0f, false, false},
    {0.340f, -1.20f, 1.72f, 24.0f, false, false},
    {0.376f,  0.85f, 2.30f, 26.0f, false, false},
    {0.412f, -2.25f, 2.85f, 28.0f, false, false},
    // 8..10: 3 Pulmonary Arterial Diverging Y-Forks (deoxygenated oxy = 0.0!)
    {0.568f,  0.72f, 2.05f, 24.0f, true,  true},
    {0.612f, -2.35f, 1.55f, 22.0f, true,  true},
    {0.654f,  2.15f, 1.05f, 19.0f, true,  true},
    // 11..13: 3 Pulmonary Venous Converging Tributaries (oxygenated oxy = 1.0!)
    {0.745f, -1.85f, 1.25f, 22.0f, false, true},
    {0.812f,  1.10f, 2.05f, 25.0f, false, true},
    {0.880f, -0.85f, 2.70f, 27.0f, false, true}
}};

// ============================================================================
// Anatomical Radius, Zone & Oxygenation Functions Around Closed Loop f in [0, 1)
// ============================================================================

float evalLoopRadius(float f) {
    // Wrap LV region [0.962, 1.048) cleanly
    if (f >= F_MITRAL || f < F_AORTIC_VALVE) {
        float uLV = (f >= F_MITRAL) ? (f - F_MITRAL) : (f + 1.0f - F_MITRAL);
        float spanLV = (1.0f - F_MITRAL) + F_AORTIC_VALVE; // 0.086
        float belly = smoothstepf(0.0f, 0.018f, uLV) * (1.0f - smoothstepf(spanLV - 0.024f, spanLV, uLV));
        float rAnnulus = (uLV < 0.5f * spanLV) ? 5.10f : 3.95f;
        return lerpf(rAnnulus, 8.40f, belly);
    }
    // Systemic Arteries (0.048 .. 0.258)
    if (f < F_SCAP_START) {
        float r = 4.15f;
        r = lerpf(r, 3.45f, smoothstepf(0.092f, 0.112f, f));
        r = lerpf(r, 2.75f, smoothstepf(0.139f, 0.159f, f));
        r = lerpf(r, 2.10f, smoothstepf(0.184f, 0.204f, f));
        r = lerpf(r, 1.50f, smoothstepf(0.224f, 0.240f, f));
        r = lerpf(r, 0.52f, smoothstepf(0.244f, F_SCAP_START, f));
        return r;
    }
    // Systemic Capillary (0.258 .. 0.292)
    if (f <= F_SCAP_END) return 0.52f;
    // Systemic Veins -> Vena Cava (0.292 .. 0.432)
    if (f < F_RA_START) {
        float r = 0.52f;
        r = lerpf(r, 2.05f, smoothstepf(F_SCAP_END, 0.318f, f));
        r = lerpf(r, 3.40f, smoothstepf(0.332f, 0.350f, f));
        r = lerpf(r, 4.75f, smoothstepf(0.368f, 0.386f, f));
        r = lerpf(r, 6.10f, smoothstepf(0.404f, 0.424f, f));
        return r;
    }
    // Right Atrium (0.432 .. 0.468)
    if (f < F_TRICUSPID) {
        float expandRA = smoothstepf(F_RA_START - 0.004f, F_RA_START + 0.012f, f);
        float toTV     = smoothstepf(F_TRICUSPID - 0.012f, F_TRICUSPID, f);
        return lerpf(lerpf(6.10f, 7.80f, expandRA), 5.20f, toTV);
    }
    // Right Ventricle (0.468 .. 0.524) -> tapers to Pulmonary Semilunar Valve (3.85)
    if (f < F_PULM_VALVE) {
        float uRV = f - F_TRICUSPID;
        float spanRV = F_PULM_VALVE - F_TRICUSPID; // 0.056
        float belly = smoothstepf(0.0f, 0.014f, uRV) * (1.0f - smoothstepf(spanRV - 0.018f, spanRV, uRV));
        float rAnn = (uRV < 0.5f * spanRV) ? 5.20f : 3.85f;
        return lerpf(rAnn, 8.20f, belly);
    }
    // Pulmonary Arteries (0.524 .. 0.682)
    if (f < F_PCAP_START) {
        float r = 3.95f;
        r = lerpf(r, 3.10f, smoothstepf(0.562f, 0.582f, f));
        r = lerpf(r, 2.30f, smoothstepf(0.606f, 0.626f, f));
        r = lerpf(r, 1.52f, smoothstepf(0.648f, 0.664f, f));
        r = lerpf(r, 0.52f, smoothstepf(0.668f, F_PCAP_START, f));
        return r;
    }
    // Pulmonary Capillary (0.682 .. 0.718)
    if (f <= F_PCAP_END) return 0.52f;
    // Pulmonary Veins (0.718 .. 0.922)
    if (f < F_LA_START) {
        float r = 0.52f;
        r = lerpf(r, 2.20f, smoothstepf(F_PCAP_END, 0.755f, f));
        r = lerpf(r, 3.95f, smoothstepf(0.798f, 0.828f, f));
        r = lerpf(r, 5.65f, smoothstepf(0.868f, 0.900f, f));
        return r;
    }
    // Left Atrium (0.922 .. 0.962) -> tapers to Mitral Bicuspid Valve (5.10)
    float expandLA = smoothstepf(F_LA_START - 0.004f, F_LA_START + 0.012f, f);
    float toMV     = smoothstepf(F_MITRAL - 0.012f, F_MITRAL, f);
    return lerpf(lerpf(5.65f, 7.60f, expandLA), 5.10f, toMV);
}

// Maps both Systemic & Pulmonary segments to histological shader zones:
// [0..1) Ventricle (LV/RV contraction), [1..2) Artery (pulse), [2..3) Capillary (translucent endothelium),
// [3..4) Vein (wide smooth), [4..5) Atrium (pectinate/atrial kick)
float evalLoopZone(float f) {
    if (f >= F_MITRAL || f < F_AORTIC_VALVE) {
        float uLV = (f >= F_MITRAL) ? (f - F_MITRAL) : (f + 1.0f - F_MITRAL);
        return clampf(uLV / ((1.0f - F_MITRAL) + F_AORTIC_VALVE), 0.02f, 0.98f);
    }
    if (f < F_SCAP_START) return 1.0f + clampf((f - F_AORTIC_VALVE) / (F_SCAP_START - F_AORTIC_VALVE), 0.0f, 0.999f);
    if (f <= F_SCAP_END)  return 2.0f + clampf((f - F_SCAP_START) / (F_SCAP_END - F_SCAP_START), 0.0f, 0.999f);
    if (f < F_RA_START)   return 3.0f + clampf((f - F_SCAP_END) / (F_RA_START - F_SCAP_END), 0.0f, 0.999f);
    if (f < F_TRICUSPID)  return 4.0f + clampf((f - F_RA_START) / (F_TRICUSPID - F_RA_START), 0.0f, 0.999f);
    if (f < F_PULM_VALVE) return clampf((f - F_TRICUSPID) / (F_PULM_VALVE - F_TRICUSPID), 0.02f, 0.98f); // RV also contracts on systole!
    if (f < F_PCAP_START) return 1.0f + clampf((f - F_PULM_VALVE) / (F_PCAP_START - F_PULM_VALVE), 0.0f, 0.999f);
    if (f <= F_PCAP_END)  return 2.0f + clampf((f - F_PCAP_START) / (F_PCAP_END - F_PCAP_START), 0.0f, 0.999f);
    if (f < F_LA_START)   return 3.0f + clampf((f - F_PCAP_END) / (F_LA_START - F_PCAP_END), 0.0f, 0.999f);
    return 4.0f + clampf((f - F_LA_START) / (F_MITRAL - F_LA_START), 0.0f, 0.999f);
}

// 1.0 = Oxygenated Bright Scarlet (LV, Systemic Arteries, Pulmonary Veins, LA)
// 0.0 = Deoxygenated Dark Claret-Plum (Systemic Veins, RA, RV, Pulmonary Arteries)
float evalLoopOxygen(float f) {
    if (f >= F_MITRAL || f < F_SCAP_START) return 1.0f;
    if (f <= F_SCAP_END) return 1.0f - smoothstepf(F_SCAP_START + 0.002f, F_SCAP_END - 0.002f, f);
    if (f < F_PCAP_START) return 0.0f;
    if (f <= F_PCAP_END) return smoothstepf(F_PCAP_START + 0.002f, F_PCAP_END - 0.002f, f);
    return 1.0f;
}

// ============================================================================
// Exact C^2 Closed 3D Periodic Spline Loop with Y-Bifurcation Turns & Zero Twist Seam
// ============================================================================

struct SplineSample {
    float s;
    Vec3 pos;
    Vec3 T, N, B;
    float radius;
    float zone;
    float oxy;
};

struct ClosedCirculationSpline {
    static constexpr int N_TABLE = 10000;
    std::vector<SplineSample> table;
    float loopLen = 500.0f;
    float ds = 0.05f;

    // Smooth non-self-intersecting 3D closed Jordan curve + Y-fork opposite chicane turns + capillary micro-curves
    static Vec3 evalClosedCurvePhi(float phi) {
        // Base smooth 3D ring (radius ~72, circumference ~485 units, polar angle strictly monotone -> zero self-intersection!)
        Vec3 base{
            72.0f * std::cos(phi) + 12.0f * std::cos(2.0f * phi),
            15.0f * std::sin(2.0f * phi) + 6.5f * std::cos(3.0f * phi),
            72.0f * std::sin(phi) - 10.0f * std::sin(2.0f * phi)
        };

        // Approximate local tangent & radial frame of base curve for adding Y-bifurcation opposite turns!
        Vec3 dBase{
            -72.0f * std::sin(phi) - 24.0f * std::sin(2.0f * phi),
             30.0f * std::cos(2.0f * phi) - 19.5f * std::sin(3.0f * phi),
             72.0f * std::cos(phi) - 20.0f * std::cos(2.0f * phi)
        };
        Vec3 T0 = normalize(dBase);
        Vec3 up{0.0f, 1.0f, 0.0f};
        Vec3 N0 = normalize(up - T0 * dot(up, T0));
        Vec3 B0 = normalize(cross(T0, N0));

        Vec3 offset{0.0f, 0.0f, 0.0f};

        // Add explicit Y-bifurcation opposite turns at all 7 arterial forks (indices 0..3 and 8..10)
        // & gentle confluence bends at the 7 venous tributaries!
        for (const auto& sp : BRANCH_SPECS) {
            float phiB = sp.fPos * 2.0f * PI;
            float dPhi = wrapAngle(phi - (phiB + 0.022f));
            float sig  = sp.isDiverging ? 0.032f : 0.038f;
            float amp  = sp.isDiverging ? 4.4f : 2.1f;
            // Smooth localized asymmetric S-chicane bending decisively away from +U(theta) right across phiB!
            float pulse = (0.5f + 0.5f * std::tanh(dPhi / 0.018f)) * std::exp(-0.5f * (dPhi * dPhi) / (sig * sig));
            Vec3 U = N0 * std::cos(sp.theta) + B0 * std::sin(sp.theta);
            offset = offset - U * (amp * pulse);
        }

        // Gentle micro-S-curves inside Systemic Capillary & Pulmonary Capillary so single-file folded RBC queue fans across view!
        auto capWave = [&](float fStart, float fEnd) {
            float fCur = wrapPeriod(phi / (2.0f * PI), 1.0f);
            float w = smoothstepf(fStart - 0.008f, fStart + 0.003f, fCur)
                    * (1.0f - smoothstepf(fEnd - 0.003f, fEnd + 0.008f, fCur));
            if (w > 0.0f) {
                float loc = (fCur - fStart) / (fEnd - fStart) * 4.0f * PI;
                offset = offset + B0 * (0.95f * std::sin(loc) * w) + N0 * (0.65f * std::cos(loc) * w);
            }
        };
        capWave(F_SCAP_START, F_SCAP_END);
        capWave(F_PCAP_START, F_PCAP_END);

        return base + offset;
    }

    void build() {
        constexpr int RAW_N = 20000;
        std::vector<Vec3> rawPts(RAW_N + 1);
        std::vector<float> cumS(RAW_N + 1, 0.0f);
        for (int i = 0; i <= RAW_N; ++i) {
            float phi = (static_cast<float>(i) / RAW_N) * 2.0f * PI;
            rawPts[i] = evalClosedCurvePhi(phi);
            if (i > 0) cumS[i] = cumS[i - 1] + lengthV(rawPts[i] - rawPts[i - 1]);
        }
        loopLen = cumS[RAW_N];
        ds = loopLen / N_TABLE;
        table.resize(N_TABLE);

        size_t j = 0;
        for (int i = 0; i < N_TABLE; ++i) {
            float targetS = i * ds;
            while (j + 1 < RAW_N && cumS[j + 1] < targetS) ++j;
            float t = (targetS - cumS[j]) / std::max(cumS[j + 1] - cumS[j], 1e-6f);
            float f = static_cast<float>(i) / N_TABLE;
            table[i].s = targetS;
            table[i].pos = lerpV(rawPts[j], rawPts[j + 1], clampf(t, 0.0f, 1.0f));
            table[i].radius = evalLoopRadius(f);
            table[i].zone = evalLoopZone(f);
            table[i].oxy = evalLoopOxygen(f);
        }

        // Periodic central-difference tangents
        for (int i = 0; i < N_TABLE; ++i) {
            int im = (i + N_TABLE - 1) % N_TABLE;
            int ip = (i + 1) % N_TABLE;
            table[i].T = normalize(table[ip].pos - table[im].pos);
        }

        // Parallel-Transport Bishop Frame + Holonomy Twist Closure so N(L) == N(0) & B(L) == B(0) to 1e-7!
        Vec3 up{0.0f, 1.0f, 0.0f};
        Vec3 N0 = normalize(up - table[0].T * dot(up, table[0].T));
        std::vector<Vec3> rawN(N_TABLE), rawB(N_TABLE);
        rawN[0] = N0;
        rawB[0] = normalize(cross(table[0].T, rawN[0]));
        for (int i = 1; i < N_TABLE; ++i) {
            Vec3 pN = rawN[i - 1];
            Vec3 T  = table[i].T;
            rawN[i] = normalize(pN - T * dot(pN, T));
            rawB[i] = normalize(cross(T, rawN[i]));
        }
        // Transport step from N_TABLE-1 back to 0 to measure loop holonomy angle
        Vec3 endN = normalize(rawN[N_TABLE - 1] - table[0].T * dot(rawN[N_TABLE - 1], table[0].T));
        float holonomy = std::atan2(dot(endN, rawB[0]), dot(endN, rawN[0]));

        for (int i = 0; i < N_TABLE; ++i) {
            float corr = -holonomy * (static_cast<float>(i) / N_TABLE);
            float c = std::cos(corr), s = std::sin(corr);
            table[i].N = normalize(rawN[i] * c + rawB[i] * s);
            table[i].B = normalize(cross(table[i].T, table[i].N));
        }
    }

    SplineSample eval(float sAny) const {
        float sw = wrapPeriod(sAny, loopLen);
        float fIdx = sw / ds;
        int i0 = static_cast<int>(fIdx) % N_TABLE;
        int i1 = (i0 + 1) % N_TABLE;
        float t = fIdx - std::floor(fIdx);
        const auto& a = table[i0];
        const auto& b = table[i1];
        SplineSample out;
        out.s = sw;
        out.pos = lerpV(a.pos, b.pos, t);
        out.T = normalize(lerpV(a.T, b.T, t));
        out.N = normalize(lerpV(a.N, b.N, t));
        out.B = normalize(cross(out.T, out.N));
        out.radius = lerpf(a.radius, b.radius, t);
        // Handle zone wrap around F_MITRAL / F_AORTIC_VALVE cleanly
        out.zone = (std::abs(a.zone - b.zone) > 2.5f) ? a.zone : lerpf(a.zone, b.zone, t);
        out.oxy  = lerpf(a.oxy, b.oxy, t);
        return out;
    }
};

// ============================================================================
// Periodic Seamless Cardiac Cycle & Hero RBC 75.0s Loop (80 Exact Heartbeats!)
// ============================================================================

constexpr float LOOP_DURATION = 75.0f;
constexpr int   NUM_HEARTBEATS = 80; // 75.0s / 80 = 0.9375s (64 BPM) -> exact integer beats per loop!
constexpr float BEAT_PERIOD = LOOP_DURATION / NUM_HEARTBEATS;
constexpr float EJECT_PHASE_SHIFT = 2.25f; // Beat #2 LV ejection at t = 2.25s

struct LoopCardiacState {
    float ventSystole;    // Synchronous LV & RV systolic contraction
    float openAortic;     // Aortic semilunar valve
    float openPulmonary;  // Pulmonary semilunar valve
    float atrialSystole;  // Synchronous RA & LA atrial kick
    float openTricuspid;  // Right AV valve
    float openMitral;     // Left AV (Bicuspid) valve
    float beatPhase;      // Continuous beat counter (exact integer +80 over 75s!)
    float breathGlow;     // 20 respiratory cycles over 75s for 3D Pulmonary Alveoli!
};

LoopCardiacState evalLoopCardiacState(float uLoop) {
    // uLoop in [0, 1), strictly periodic!
    float tSec = uLoop * LOOP_DURATION;
    float beatPhase = (tSec - EJECT_PHASE_SHIFT) / BEAT_PERIOD;
    float cyc = beatPhase - std::floor(beatPhase);

    float ventSys = smoothstepf(0.00f, 0.11f, cyc) * (1.0f - smoothstepf(0.26f, 0.40f, cyc));
    float semiOpen = smoothstepf(0.02f, 0.09f, cyc) * (1.0f - smoothstepf(0.29f, 0.37f, cyc));
    float atrSys  = smoothstepf(0.78f, 0.88f, cyc) * (1.0f - smoothstepf(0.94f, 1.00f, cyc));
    float avBase  = smoothstepf(0.40f, 0.52f, cyc) * (1.0f - smoothstepf(0.93f, 0.99f, cyc));

    // Periodic boosts when Hero crosses each of the 4 cardiac valves (all strictly 0 at t=0 & t=75 -> 100% seamless!):
    // 1. Aortic Valve crossing (~t = 3.1s)
    float avBoost = smoothstepf(2.25f, 2.55f, tSec) * (1.0f - smoothstepf(3.95f, 4.35f, tSec));
    // 2. Tricuspid Valve crossing (~t = 38.8s)
    float tvWin   = smoothstepf(36.0f, 37.0f, tSec) * (1.0f - smoothstepf(40.2f, 41.0f, tSec));
    // 3. Pulmonary Semilunar Valve crossing (~t = 42.1s)
    float pvBoost = smoothstepf(41.1f, 41.45f, tSec) * (1.0f - smoothstepf(42.9f, 43.35f, tSec));
    // 4. Mitral Bicuspid Valve crossing (~t = 72.8s, returning to baseline before t = 74.85s so t=75 == t=0!)
    float mvWin   = smoothstepf(70.8f, 71.6f, tSec) * (1.0f - smoothstepf(74.1f, 74.82f, tSec));

    float openAO = clampf(std::max(semiOpen, 0.96f * avBoost), 0.03f, 0.97f);
    float openPV = clampf(std::max(semiOpen, 0.96f * pvBoost), 0.03f, 0.97f);
    float openTV = clampf(lerpf(avBase, 0.94f, tvWin), 0.05f, 0.95f);
    float openMV = clampf(lerpf(avBase, 0.94f, mvWin), 0.05f, 0.95f);
    ventSys = std::max(ventSys, 0.85f * pvBoost);

    // 20 exact breaths over 75.0s (16 breaths/min) -> periodic!
    float breath = 0.5f + 0.5f * std::sin(2.0f * PI * 20.0f * uLoop);

    return {ventSys, openAO, openPV, atrSys, openTV, openMV, beatPhase, breath};
}

// Periodic C^1 Monotone PCHIP Curve for Hero Normalized Loop Fraction fHero(uLoop) in [F_HERO_START, F_HERO_START + 1.0)
float evalHeroLoopFraction(float uLoop, float L) {
    float t = uLoop * LOOP_DURATION;
    struct Knot { float t, f; };
    static const std::array<Knot, 14> K = {{
        { 0.00f, 0.008f}, // Start inside Left Ventricle (matched C^1 slope with t = 75.00s!)
        { 2.22f, 0.022f}, // Pre-ejection LV diastolic drift
        { 3.12f, 0.048f}, // Blasting through Aortic Semilunar Valve!
        { 5.00f, 0.088f}, // Entering Aorta (Act 2: 5.0s .. 13.0s)
        {13.00f, 0.258f}, // Entering Systemic Capillary (Act 3: 13.0s .. 23.0s = 10.0s slowest creep!)
        {23.00f, 0.292f}, // Exiting Systemic Capillary into Venules (Act 4: 23.0s .. 36.0s = 13.0s slow wide veins!)
        {36.00f, 0.432f}, // Entering Right Atrium
        {38.80f, 0.468f}, // Passing through open Tricuspid Valve + 36 Chordae into Right Ventricle!
        {41.15f, 0.498f}, // Pre-ejection inside Right Ventricle
        {42.15f, 0.524f}, // RV Systole blasting through Pulmonary Semilunar Valve!
        {50.00f, 0.682f}, // Entering Pulmonary Capillary after fast pulsatile deoxygenated Pulmonary Arteries!
        {60.50f, 0.718f}, // Exiting Pulmonary Capillary (after 10.5s alveolar re-oxygenation!) into Pulmonary Veins
        {70.50f, 0.922f}, // Entering Left Atrium after 10.0s oxygenated slow Pulmonary Venous return
        {75.00f, 1.008f}  // Crossing Mitral Bicuspid Valve (~72.8s) & returning seamlessly to 0.008 (mod 1.0) in LV!
    }};

    constexpr int N = static_cast<int>(K.size());
    float d[N - 1], m[N];
    for (int i = 0; i < N - 1; ++i) d[i] = (K[i + 1].f - K[i].f) / (K[i + 1].t - K[i].t);

    // Periodic C^1 slope matching at t = 0.00s and t = 75.00s!
    float endSlope = 2.0f * d[0] * d[N - 2] / (d[0] + d[N - 2]);
    // Gentle diastolic LV drift slope so loop seam inside LV is ultra-smooth
    m[0] = std::min(endSlope, d[0] * 1.15f);
    m[N - 1] = m[0];

    for (int i = 1; i < N - 1; ++i) {
        if (d[i - 1] * d[i] <= 0.0f) m[i] = 0.0f;
        else m[i] = 2.0f * d[i - 1] * d[i] / (d[i - 1] + d[i]);
    }
    // Steady laminar creep inside Systemic Capillary (seg 4) & Pulmonary Capillary (seg 10)
    m[4] = d[4]; m[5] = d[4];
    m[10] = d[10]; m[11] = d[10];

    float tc = clampf(t, 0.0f, LOOP_DURATION);
    int seg = 0;
    while (seg + 2 < N && tc >= K[seg + 1].t) ++seg;
    float h = K[seg + 1].t - K[seg].t;
    float u = (tc - K[seg].t) / h;
    float u2 = u * u, u3 = u2 * u;
    float fBase = (2*u3 - 3*u2 + 1) * K[seg].f + (u3 - 2*u2 + u) * h * m[seg]
                + (-2*u3 + 3*u2) * K[seg + 1].f + (u3 - u2) * h * m[seg + 1];

    // Pulsatile 64 BPM arterial surges in BOTH Systemic Arteries (4.2..12.6s) & Pulmonary Arteries (42.8..49.6s)!
    float sysArtEnv  = smoothstepf(4.0f, 5.4f, tc) * (1.0f - smoothstepf(11.4f, 12.8f, tc));
    float pulmArtEnv = smoothstepf(42.5f, 43.8f, tc) * (1.0f - smoothstepf(48.5f, 49.8f, tc));
    float beatArg = (tc - EJECT_PHASE_SHIFT) / BEAT_PERIOD;
    float pulseDisp = (-0.75f * std::cos(2.0f * PI * beatArg) - 0.15f * std::cos(4.0f * PI * beatArg)) / L;

    return fBase + (sysArtEnv + pulmArtEnv) * pulseDisp;
}

// ============================================================================
// Branch Geometry & Closed Loop Vessel Mesh Builder
// ============================================================================

struct BranchFrame {
    BranchFracSpec spec;
    float sCenter;
    SplineSample host;
    Vec3 U_out, W_lat, D_axis, E1, E2, ostiumPos;
    float deltaS, deltaTh;

    Vec3 evalBranchCenter(float t) const {
        return ostiumPos + D_axis * t + U_out * (0.016f * t * t) + W_lat * (0.007f * t * t);
    }
};

std::vector<BranchFrame> buildLoopBranchFrames(const ClosedCirculationSpline& spline) {
    std::vector<BranchFrame> out;
    out.reserve(BRANCH_SPECS.size());
    constexpr float ALPHA = 34.0f * PI / 180.0f;
    float ca = std::cos(ALPHA), sa = std::sin(ALPHA);

    for (const auto& sp : BRANCH_SPECS) {
        BranchFrame bf;
        bf.spec = sp;
        bf.sCenter = sp.fPos * spline.loopLen;
        bf.host = spline.eval(bf.sCenter);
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

void buildLoopVesselMesh(const ClosedCirculationSpline& spline,
                         const std::vector<BranchFrame>& bFrames,
                         std::vector<SysVesselVertex>& verts,
                         std::vector<uint32_t>& opaqueInds,
                         std::vector<uint32_t>& capTransInds) {
    constexpr int S_SEGS = 3200;
    constexpr int R_SEGS = 72;
    const float L = spline.loopLen;

    const std::array<float, 6> valveS = {
        F_AORTIC_VALVE * L, F_TRICUSPID * L, F_PULM_VALVE * L, F_MITRAL * L,
        F_VENOUS_VALVE_1 * L, F_VENOUS_VALVE_2 * L
    };

    auto evalMainWallPoint = [&](float sAny, float theta, Vec3& outPos, Vec3& outCenter, Vec3& outInwardN, float& outAnimMask) {
        float sw = wrapPeriod(sAny, L);
        float f  = sw / L;
        SplineSample smp = spline.eval(sw);
        outCenter = smp.pos;
        Vec3 radial = smp.N * std::cos(theta) + smp.B * std::sin(theta);
        float R = smp.radius;

        // Trabeculae in LV & RV; Pectinate muscles in RA & LA
        float lvMask = (f >= F_MITRAL + 0.005f || f <= F_AORTIC_VALVE - 0.005f) ? 1.0f : 0.0f;
        if (f >= F_MITRAL) lvMask = smoothstepf(F_MITRAL + 0.004f, F_MITRAL + 0.012f, f);
        else if (f < F_AORTIC_VALVE) lvMask = 1.0f - smoothstepf(F_AORTIC_VALVE - 0.012f, F_AORTIC_VALVE - 0.003f, f);

        float rvMask = smoothstepf(F_TRICUSPID + 0.004f, F_TRICUSPID + 0.012f, f)
                     * (1.0f - smoothstepf(F_PULM_VALVE - 0.012f, F_PULM_VALVE - 0.003f, f));
        float atrMask= smoothstepf(F_RA_START + 0.003f, F_RA_START + 0.010f, f) * (1.0f - smoothstepf(F_TRICUSPID - 0.010f, F_TRICUSPID - 0.003f, f))
                     + smoothstepf(F_LA_START + 0.003f, F_LA_START + 0.010f, f) * (1.0f - smoothstepf(F_MITRAL - 0.010f, F_MITRAL - 0.003f, f));

        // Periodic longitudinal spatial frequency (integer cycles around L!) so wall bump wraps seamlessly at s = 0/L!
        float phaseS = (sw / L) * 2.0f * PI;
        float trab  = std::sin(theta * 7.0f + std::sin(phaseS * 44.0f) * 1.4f) * std::cos(phaseS * 58.0f + std::cos(theta * 5.0f));
        float trab2 = std::cos(theta * 11.0f - phaseS * 72.0f) * 0.45f;
        float pect  = std::sin(phaseS * 148.0f + 0.3f * std::sin(theta * 4.0f));

        float disp = (lvMask + rvMask) * (-0.65f * std::max(0.0f, trab) - 0.25f * trab2)
                   + atrMask * (-0.30f * std::max(0.0f, pect));

        float portalSuppress = 1.0f;
        Vec3 flareOffset{0, 0, 0};
        for (const auto& bf : bFrames) {
            float ds = signedPeriodicDelta(sw, bf.sCenter, L) / bf.deltaS;
            float dth = wrapAngle(theta - bf.spec.theta) / bf.deltaTh;
            float d = std::sqrt(ds * ds + dth * dth);
            if (d < 2.2f) {
                portalSuppress = std::min(portalSuppress, smoothstepf(1.25f, 2.15f, d));
                float lip = std::exp(-std::pow((d - 1.02f) / 0.28f, 2.0f));
                flareOffset = flareOffset + bf.D_axis * (0.14f * bf.spec.radius * lip);
            }
        }

        float valveSuppress = 1.0f;
        for (float vs : valveS) {
            valveSuppress *= smoothstepf(1.2f, 4.2f, std::abs(signedPeriodicDelta(sw, vs, L)));
        }
        float capSuppress = (1.0f - smoothstepf(F_SCAP_START - 0.010f, F_SCAP_START, f) * (1.0f - smoothstepf(F_SCAP_END, F_SCAP_END + 0.010f, f)))
                          * (1.0f - smoothstepf(F_PCAP_START - 0.010f, F_PCAP_START, f) * (1.0f - smoothstepf(F_PCAP_END, F_PCAP_END + 0.010f, f)));

        outAnimMask = portalSuppress * valveSuppress * capSuppress;
        outPos = smp.pos + radial * (R + disp) + flareOffset;
        outInwardN = radial * -1.0f;
    };

    uint32_t mainBase = static_cast<uint32_t>(verts.size());
    std::vector<uint8_t> vInsidePortal((S_SEGS + 1) * (R_SEGS + 1), 0);

    for (int is = 0; is <= S_SEGS; ++is) {
        float sOrig = (static_cast<float>(is) / S_SEGS) * L;

        for (int ir = 0; ir <= R_SEGS; ++ir) {
            float uOrig = static_cast<float>(ir) / R_SEGS;
            float thOrig = uOrig * 2.0f * PI;

            float sUse = sOrig;
            float thUse = thOrig;
            bool snappedInside = false;

            for (const auto& bf : bFrames) {
                float ds = signedPeriodicDelta(sOrig, bf.sCenter, L) / bf.deltaS;
                float dth = wrapAngle(thOrig - bf.spec.theta) / bf.deltaTh;
                float d = std::sqrt(ds * ds + dth * dth);
                if (d < 1.0f) {
                    snappedInside = true;
                    if (d > 1e-4f) {
                        sUse  = wrapPeriod(bf.sCenter + (ds / d) * bf.deltaS, L);
                        thUse = bf.spec.theta + (dth / d) * bf.deltaTh;
                    } else {
                        sUse  = wrapPeriod(bf.sCenter + bf.deltaS, L);
                        thUse = bf.spec.theta;
                    }
                    break;
                }
            }
            vInsidePortal[is * (R_SEGS + 1) + ir] = snappedInside ? 1 : 0;

            float fUse = wrapPeriod(sUse, L) / L;
            float zone = evalLoopZone(fUse);
            float oxy  = evalLoopOxygen(fUse);
            Vec3 pos, ctr, nrm;
            float animMask = 1.0f;
            evalMainWallPoint(sUse, thUse, pos, ctr, nrm, animMask);
            // Keep continuous sOrig-near arc coordinate for smooth hexagonal capillary tiling
            verts.push_back({pos, {ctr.x, ctr.y, ctr.z, animMask}, nrm, {uOrig, sOrig, zone, oxy}});
        }
    }

    int stride = R_SEGS + 1;
    for (int is = 0; is < S_SEGS; ++is) {
        float fMid = (is + 0.5f) / S_SEGS;
        bool inSysCap  = (fMid >= F_SCAP_START - 0.008f && fMid <= F_SCAP_END + 0.008f);
        bool inPulmCap = (fMid >= F_PCAP_START - 0.008f && fMid <= F_PCAP_END + 0.008f);
        auto& targetInds = (inSysCap || inPulmCap) ? capTransInds : opaqueInds;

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

    // All 14 Collared Side-Branch Tunnels (7 arterial forks + 7 venous tributaries)
    constexpr int B_TSEGS = 44;
    constexpr int B_RSEGS = 52;
    for (const auto& bf : bFrames) {
        uint32_t brBase = static_cast<uint32_t>(verts.size());
        float brZone = bf.spec.isDiverging ? 1.5f : 3.5f;
        // Systemic Artery = 1.0, Systemic Vein = 0.0, Pulmonary Artery = 0.0, Pulmonary Vein = 1.0!
        float brOxy  = (bf.spec.isDiverging != bf.spec.isPulmonary) ? 1.0f : 0.0f;

        for (int it = 0; it <= B_TSEGS; ++it) {
            float ft = static_cast<float>(it) / B_TSEGS;
            float t = ft * bf.spec.length;
            float blend = smoothstepf(0.0f, 1.55f * bf.spec.radius, t);
            Vec3 cBr = bf.evalBranchCenter(t);
            float rCur = bf.spec.radius * (1.0f - 0.18f * ft);

            for (int ir = 0; ir <= B_RSEGS; ++ir) {
                float u = static_cast<float>(ir) / B_RSEGS;
                float phi = u * 2.0f * PI;

                float sRim  = wrapPeriod(bf.sCenter + 1.005f * bf.deltaS * std::cos(phi), L);
                float thRim = bf.spec.theta + 1.005f * bf.deltaTh * std::sin(phi);
                Vec3 pCollar, cMain, nMain;
                float dummyMask = 0.0f;
                evalMainWallPoint(sRim, thRim, pCollar, cMain, nMain, dummyMask);

                Vec3 radDir = bf.E1 * std::cos(phi) + bf.E2 * std::sin(phi);
                Vec3 pCyl = cBr + radDir * rCur;

                Vec3 pos = lerpV(pCollar, pCyl, blend);
                Vec3 inwardN = normalize(lerpV(nMain, (cBr - pCyl), blend));
                verts.push_back({pos, {cBr.x, cBr.y, cBr.z, 0.0f}, inwardN, {u, bf.sCenter + t, brZone, brOxy}});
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
// All 4 Dynamic Cardiac Valves + 2 Systemic Venous Valves + Trabeculae + Chordae!
// (Aortic 3-cusp, Pulmonary 3-cusp, Tricuspid 3-leaflet + 36 Chordae, Mitral 2-leaflet + 24 Chordae)
// ============================================================================

struct TrabecularBridgeSpec {
    float s0, th0, s1, th1, archDepth, thickness, oxy;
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

void buildLoopCardiacStructures(const ClosedCirculationSpline& spline,
                                const std::vector<TrabecularBridgeSpec>& bridges,
                                const LoopCardiacState& cs,
                                float uLoop,
                                std::vector<SysValveVertex>& verts,
                                std::vector<uint32_t>& inds) {
    verts.clear();
    inds.clear();
    const float L = spline.loopLen;

    auto evalVentricleWallPos = [&](float s, float th) -> Vec3 {
        SplineSample smp = spline.eval(s);
        float scale = 1.0f - 0.30f * cs.ventSystole;
        Vec3 rad = smp.N * std::cos(th) + smp.B * std::sin(th);
        return smp.pos + rad * (smp.radius * scale);
    };

    // 1. 3D Muscular Trabecular Bridges in Left Ventricle & Right Ventricle
    std::vector<Vec3> archPts(9);
    for (const auto& br : bridges) {
        float sMidVal = wrapPeriod(br.s0 + 0.5f * signedPeriodicDelta(br.s1, br.s0, L), L);
        SplineSample sMid = spline.eval(sMidVal);
        float scale = 1.0f - 0.30f * cs.ventSystole;
        Vec3 p0 = evalVentricleWallPos(br.s0, br.th0);
        Vec3 p1 = evalVentricleWallPos(br.s1, br.th1);
        float thMid = br.th0 + 0.5f * wrapAngle(br.th1 - br.th0);
        Vec3 radMid = sMid.N * std::cos(thMid) + sMid.B * std::sin(thMid);
        Vec3 pApex = sMid.pos + radMid * (sMid.radius * scale * br.archDepth);

        for (int k = 0; k < 9; ++k) {
            float t = k / 8.0f, omt = 1.0f - t;
            archPts[k] = p0 * (omt * omt) + pApex * (2.0f * omt * t) + p1 * (t * t);
        }
        uint32_t base = static_cast<uint32_t>(verts.size());
        appendTubeSegment(verts, inds, archPts, br.thickness, br.thickness, 12, 2.0f, br.oxy);
        for (size_t q = base; q < verts.size(); ++q) verts[q].meta.y *= 0.65f;
    }

    // Helper 1: Semilunar / Bicuspid Pocket Valves (Aortic, Pulmonary, and 2 Systemic Venous Valves)
    auto addPocketValve = [&](float sRing, int numCusps, float openAmt, float axialLen, float oxy) {
        SplineSample ring = spline.eval(sRing);
        float R = ring.radius * 1.02f;
        constexpr int U_SEGS = 26;
        constexpr int V_SEGS = 16;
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

    // Helper 2: Atrioventricular Valve + Papillary Muscles + Chordae Tendineae
    // (Used for BOTH 3-leaflet Tricuspid Valve in RV AND 2-leaflet Mitral Bicuspid Valve in LV!)
    auto addAVValveWithChordae = [&](float sRing, int numLeaflets, float openAmt, float oxy) {
        SplineSample avRing = spline.eval(sRing);
        float R = avRing.radius * 1.02f;
        constexpr int U_SEGS = 20;
        constexpr int V_SEGS = 14;
        float cuspSpan = (2.0f * PI) / numLeaflets;
        float leafletLen = 4.5f;

        std::vector<Vec3> papTips(numLeaflets);
        float vScale = 1.0f - 0.24f * cs.ventSystole;
        for (int p = 0; p < numLeaflets; ++p) {
            float thPap = (p + 1) * cuspSpan;
            Vec3 wallBase = evalVentricleWallPos(wrapPeriod(sRing + 12.8f + (p % 2) * 1.2f, L), thPap);
            SplineSample tipHost = spline.eval(wrapPeriod(sRing + 8.8f + (p % 2) * 0.8f, L));
            Vec3 rad = tipHost.N * std::cos(thPap) + tipHost.B * std::sin(thPap);
            Vec3 tip = tipHost.pos + rad * (tipHost.radius * vScale * 0.62f);
            papTips[p] = tip;

            std::vector<Vec3> papAxis(8);
            for (int k = 0; k < 8; ++k) papAxis[k] = lerpV(wallBase, tip, k / 7.0f);
            appendTubeSegment(verts, inds, papAxis, 1.30f, 0.28f, 14, 2.0f, oxy);
        }

        struct ChordaLink { Vec3 leafletPt; int papIdx; float rad; };
        std::vector<ChordaLink> chordaLinks;

        for (int c = 0; c < numLeaflets; ++c) {
            float thStart = c * cuspSpan;
            uint32_t base = static_cast<uint32_t>(verts.size());
            int stride = U_SEGS + 1;

            for (int iv = 0; iv <= V_SEGS; ++iv) {
                float v = static_cast<float>(iv) / V_SEGS;
                for (int iu = 0; iu <= U_SEGS; ++iu) {
                    float u = static_cast<float>(iu) / U_SEGS;
                    float th = thStart + u * cuspSpan;
                    Vec3 radDir = avRing.N * std::cos(th) + avRing.B * std::sin(th);

                    float belly = std::sin(u * PI);
                    float scallop = 1.0f + 0.10f * std::sin(u * 3.0f * PI) * v;
                    float rClosed = R * (1.0f - 0.94f * std::pow(v, 0.82f) * (0.35f + 0.65f * belly));
                    float rOpen   = R * (1.0f - 0.22f * v * (0.30f + 0.70f * belly));
                    float rCur    = lerpf(rClosed, rOpen, openAmt);
                    float axialS  = lerpf(v * leafletLen * 0.42f * scallop, v * leafletLen * 0.96f * scallop, openAmt);

                    Vec3 p = avRing.pos + avRing.T * axialS + radDir * rCur;
                    verts.push_back({p, radDir * -1.0f, {u, v, 0.0f, oxy}});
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
                int papIdx = (iu < 10) ? ((c + numLeaflets - 1) % numLeaflets) : (c % numLeaflets);
                chordaLinks.push_back({verts[base + V_SEGS * stride + iu].pos, papIdx, 0.052f});
            }
            const int uSamplesStrut[4] = {4, 7, 13, 16};
            int ivStrut = static_cast<int>(V_SEGS * 0.72f);
            for (int k = 0; k < 4; ++k) {
                int iu = uSamplesStrut[k];
                int papIdx = (iu < 10) ? ((c + numLeaflets - 1) % numLeaflets) : (c % numLeaflets);
                chordaLinks.push_back({verts[base + ivStrut * stride + iu].pos, papIdx, 0.064f});
            }
        }

        std::vector<Vec3> cordPts(7);
        for (const auto& lk : chordaLinks) {
            Vec3 pStart = lk.leafletPt;
            Vec3 pEnd   = papTips[lk.papIdx];
            Vec3 mid = lerpV(pStart, pEnd, 0.5f);
            Vec3 outDir = normalize(mid - avRing.pos - avRing.T * dot(mid - avRing.pos, avRing.T));
            mid = mid + outDir * (0.28f * (1.1f - 0.5f * openAmt));
            for (int k = 0; k < 7; ++k) {
                float t = k / 6.0f, omt = 1.0f - t;
                cordPts[k] = pStart * (omt * omt) + mid * (2.0f * omt * t) + pEnd * (t * t);
            }
            appendTubeSegment(verts, inds, cordPts, lk.rad * 0.82f, lk.rad * 1.15f, 6, 1.0f, oxy);
        }
    };

    // 2. All 4 Cardiac Valves + 2 Systemic Venous Valves (all 100% periodic over uLoop in [0, 1)!)
    addPocketValve(F_AORTIC_VALVE * L, 3, cs.openAortic, 3.4f, 1.0f);
    addPocketValve(F_PULM_VALVE * L,   3, cs.openPulmonary, 3.3f, 0.0f);
    addPocketValve(F_VENOUS_VALVE_1 * L, 2, 0.78f + 0.10f * std::sin(2.0f * PI * 24.0f * uLoop), 3.0f, 0.0f);
    addPocketValve(F_VENOUS_VALVE_2 * L, 2, 0.80f + 0.10f * std::cos(2.0f * PI * 22.0f * uLoop + 1.0f), 3.8f, 0.0f);

    addAVValveWithChordae(F_TRICUSPID * L, 3, cs.openTricuspid, 0.0f); // Tricuspid (3 leaflets + 36 chordae)
    addAVValveWithChordae(F_MITRAL * L,    2, cs.openMitral,    1.0f); // Mitral Bicuspid (2 leaflets + 24 chordae)
}

// ============================================================================
// Base Meshes
// ============================================================================

void buildRBCMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int R_SEGS = 24, A_SEGS = 40;
    auto evalRBC = [](float rNorm, float theta, float side) -> Vec3 {
        float r2 = rNorm * rNorm, r4 = r2 * r2;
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
                Vec3 pr = evalRBC(std::min(r + 0.01f, 1.0f), th, side);
                Vec3 pa = evalRBC(r, th + 0.01f, side);
                Vec3 n = (r < 0.02f) ? Vec3{0, side, 0} :
                         (r > 0.99f) ? normalize(Vec3{std::cos(th), 0.0f, std::sin(th)}) :
                         normalize(cross(pa - p, pr - p) * side);
                verts.push_back({p, n});
            }
        }
        int stride = A_SEGS + 1;
        for (int ir = 0; ir < R_SEGS; ++ir) {
            for (int ia = 0; ia < A_SEGS; ++ia) {
                uint32_t a = base + ir * stride + ia, b = a + stride, c = b + 1, d = a + 1;
                if (side > 0) inds.insert(inds.end(), {a, d, b, d, c, b});
                else          inds.insert(inds.end(), {a, b, d, d, b, c});
            }
        }
    };
    addHalf(1.0f); addHalf(-1.0f);
}

void buildWBCMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 40, SLICES = 56;
    auto evalWBC = [](float phi, float th) -> Vec3 {
        Vec3 dir{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
        float b1 = std::sin(dir.x * 7.5f + 0.4f) * std::cos(dir.y * 7.5f - 0.3f) * std::sin(dir.z * 7.5f + 0.9f);
        float b2 = std::cos(dir.x * 13.0f - dir.z * 11.0f) * std::sin(dir.y * 12.0f + 0.5f);
        return dir * (0.94f + 0.14f * std::abs(b1) + 0.06f * b2);
    };
    for (int i = 0; i <= STACKS; ++i) {
        float phi = (static_cast<float>(i) / STACKS) * PI;
        for (int j = 0; j <= SLICES; ++j) {
            float th = (static_cast<float>(j) / SLICES) * 2.0f * PI;
            Vec3 p = evalWBC(phi, th);
            Vec3 pPhi = evalWBC(std::min(phi + 0.015f, PI), th);
            Vec3 pTh = evalWBC(phi, th + 0.015f);
            Vec3 n = (i == 0) ? Vec3{0, 1, 0} : (i == STACKS) ? Vec3{0, -1, 0} : normalize(cross(pTh - p, pPhi - p));
            verts.push_back({p, n});
        }
    }
    int stride = SLICES + 1;
    for (int i = 0; i < STACKS; ++i) {
        for (int j = 0; j < SLICES; ++j) {
            uint32_t a = i * stride + j, b = a + stride, c = b + 1, d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

void buildPlateletMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 26, SLICES = 36;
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
            Vec3 pPhi = evalPlt(std::min(phi + 0.02f, PI), th);
            Vec3 pTh = evalPlt(phi, th + 0.02f);
            Vec3 n = (i == 0) ? Vec3{0, 1, 0} : (i == STACKS) ? Vec3{0, -1, 0} : normalize(cross(pTh - p, pPhi - p));
            verts.push_back({p, n});
        }
    }
    int stride = SLICES + 1;
    for (int i = 0; i < STACKS; ++i) {
        for (int j = 0; j < SLICES; ++j) {
            uint32_t a = i * stride + j, b = a + stride, c = b + 1, d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

void buildUnitSphereMesh(std::vector<CellVertex>& verts, std::vector<uint32_t>& inds) {
    constexpr int STACKS = 26, SLICES = 36;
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
            uint32_t a = i * stride + j, b = a + stride, c = b + 1, d = a + 1;
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
}

// ============================================================================
// 100% Pop-Free & 100% Frame-Exact Periodic Blood Cell Routing!
// Every peer cell enters deep inside a Venous Tributary (scale: 0 -> 1),
// traverses Veins -> Atrium -> AV Valve -> Ventricle -> Semilunar Valve -> Arteries,
// and exits deep inside an Arterial Bifurcation Branch (scale: 1 -> 0) over integer cycles!
// ============================================================================

struct PeriodicCellAgent {
    int mode;       // 0 = Hero RBC, 1 = Single-File Companion, 2 = Paired Tributary->Heart->Branch Stream
    int cellKind;   // 0 = RBC, 1 = WBC, 2 = Platelet
    int enterBranchIdx; // Index in BRANCH_SPECS (converging tributary)
    int exitBranchIdx;  // Index in BRANCH_SPECS (diverging arterial branch)
    int cyclesPerLoop;  // Exact integer cycles per 75s loop -> Frame 4500 == Frame 0!
    float u0;           // Phase offset in [0, 1) or index offset for companions
    float rNorm;
    float theta;
    float scale;
    int rotIntX, rotIntY, rotIntZ; // Exact integer rotation cycles per 75s loop!
    Vec3 rotPhase;
    float seed;
};

bool evaluatePeriodicCell(const PeriodicCellAgent& ag,
                          float uLoop,
                          float sHero,
                          float sCam,
                          const LoopCardiacState& cs,
                          const ClosedCirculationSpline& spline,
                          const std::vector<BranchFrame>& bFrames,
                          SysCellInstance& outInst) {
    const float L = spline.loopLen;
    float oxy = 1.0f;
    float deform = 0.0f;
    float scaleMul = 1.0f;
    Vec3 worldPos{0, 0, 0};
    Vec3 flowDir{0, 0, -1};

    auto evalCapDeform = [&](float sVal) -> float {
        float f = wrapPeriod(sVal, L) / L;
        float dSys  = smoothstepf(F_SCAP_START - 0.007f, F_SCAP_START + 0.002f, f)
                    * (1.0f - smoothstepf(F_SCAP_END - 0.002f, F_SCAP_END + 0.007f, f));
        float dPulm = smoothstepf(F_PCAP_START - 0.007f, F_PCAP_START + 0.002f, f)
                    * (1.0f - smoothstepf(F_PCAP_END - 0.002f, F_PCAP_END + 0.007f, f));
        return clampf(dSys + dPulm, 0.0f, 1.0f);
    };

    auto computeMainPos = [&](float sVal, float rFrac, float ang, bool avoidCam) -> Vec3 {
        float sw = wrapPeriod(sVal, L);
        SplineSample smp = spline.eval(sw);
        float wallScale = 1.0f;
        if (smp.zone < 1.0f) wallScale = 1.0f - 0.28f * cs.ventSystole;
        else if (smp.zone >= 4.0f) wallScale = 1.0f - 0.14f * cs.atrialSystole;
        float safeR = std::max(0.0f, smp.radius * wallScale - ag.scale * 1.35f);

        float rActual = safeR * rFrac;
        if (avoidCam && smp.radius > 1.2f) {
            float dsCam = signedPeriodicDelta(sw, sCam, L);
            float camProx = std::exp(-std::pow(dsCam / 3.2f, 2.0f));
            float minCorridor = std::min(safeR * 0.85f, 1.05f + ag.scale);
            rActual = lerpf(rActual, std::max(rActual, minCorridor), camProx);
        }
        Vec3 rad = smp.N * std::cos(ang) + smp.B * std::sin(ang);
        flowDir = smp.T;
        oxy = smp.oxy;
        return smp.pos + rad * rActual;
    };

    if (ag.mode == 0) {
        // Hero RBC: 1 exact seamless revolution around L!
        SplineSample smp = spline.eval(sHero);
        deform = evalCapDeform(sHero);
        float rDrift = 0.22f * (1.0f - deform) * std::min(smp.radius * 0.15f, 0.35f);
        float ang = 2.0f * PI * 9.0f * uLoop;
        worldPos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * rDrift;
        flowDir = smp.T;
        oxy = smp.oxy;
    } else if (ag.mode == 1) {
        // Single-File Companions marching with Hero through BOTH Systemic Capillary & Pulmonary Capillary!
        float fH = wrapPeriod(sHero, L) / L;
        float tightSys  = smoothstepf(F_SCAP_START - 0.045f, F_SCAP_START, fH) * (1.0f - smoothstepf(F_SCAP_END, F_SCAP_END + 0.045f, fH));
        float tightPulm = smoothstepf(F_PCAP_START - 0.045f, F_PCAP_START, fH) * (1.0f - smoothstepf(F_PCAP_END, F_PCAP_END + 0.045f, fH));
        float spacing = lerpf(2.8f, 1.32f, clampf(tightSys + tightPulm, 0.0f, 1.0f));
        float sCur = wrapPeriod(sHero + ag.u0 * spacing, L);

        deform = evalCapDeform(sCur);
        float rFrac = ag.rNorm * (1.0f - deform);
        worldPos = computeMainPos(sCur, rFrac, ag.theta + 0.35f * std::sin(2.0f * PI * 10.0f * uLoop + ag.seed * 6.0f), false);
    } else {
        // Paired Tributary -> Heart Chambers -> Arterial Bifurcation Stream (100% periodic & pop-free!)
        const auto& bfIn  = bFrames[ag.enterBranchIdx];
        const auto& bfOut = bFrames[ag.exitBranchIdx];

        float prog = std::fmod(ag.u0 + static_cast<float>(ag.cyclesPerLoop) * uLoop, 1.0f);
        float inTunnelLen  = bfIn.spec.length - 1.5f;
        float mainSpan     = wrapPeriod(bfOut.sCenter - bfIn.sCenter, L);
        float turnLead     = 4.2f * bfOut.spec.radius;
        float outTunnelLen = 4.5f * bfOut.spec.radius + bfOut.spec.length - 1.5f;
        float totalPath    = inTunnelLen + (mainSpan - turnLead) + outTunnelLen;

        float x = prog * totalPath;
        float streamOxy = (bfIn.spec.isPulmonary) ? 1.0f : 0.0f; // Pulm Vein -> Left Heart -> Sys Art = 1.0; Sys Vein -> Right Heart -> Pulm Art = 0.0!
        oxy = streamOxy;

        if (x < inTunnelLen) {
            // Swimming up the converging venous tributary from deep unseen tip (tDist = inTunnelLen -> 0)
            float tDist = (inTunnelLen - x) + 1.0f * bfIn.spec.radius;
            scaleMul = smoothstepf(0.0f, 5.0f, x); // Smoothly grows 0->1 deep inside unseen tributary!
            float brRadOff = ag.rNorm * 0.52f * bfIn.spec.radius;
            Vec3 radBr = bfIn.E1 * std::cos(ag.theta * 2.0f) + bfIn.E2 * std::sin(ag.theta * 2.0f);
            worldPos = bfIn.evalBranchCenter(tDist) + radBr * brRadOff;
            flowDir = bfIn.D_axis * -1.0f;
        } else if (x < inTunnelLen + (mainSpan - turnLead)) {
            float sRel = x - inTunnelLen;
            float sCur = wrapPeriod(bfIn.sCenter + sRel, L);
            float mergeSpan = 4.5f * bfIn.spec.radius;
            if (sRel < mergeSpan) {
                float u = sRel / mergeSpan;
                float u2 = u * u, u3 = u2 * u;
                float brRadOff = ag.rNorm * 0.52f * bfIn.spec.radius;
                Vec3 radBr = bfIn.E1 * std::cos(ag.theta * 2.0f) + bfIn.E2 * std::sin(ag.theta * 2.0f);
                Vec3 p0 = bfIn.evalBranchCenter(1.0f * bfIn.spec.radius) + radBr * brRadOff;
                Vec3 m0 = (bfIn.D_axis * -1.0f) * mergeSpan;
                float postAng = bfIn.spec.theta + wrapAngle(ag.theta - bfIn.spec.theta) * 0.45f;
                Vec3 p1 = computeMainPos(bfIn.sCenter + mergeSpan, lerpf(0.62f, ag.rNorm, 0.5f), postAng, false);
                Vec3 m1 = spline.eval(bfIn.sCenter + mergeSpan).T * mergeSpan;
                worldPos = p0 * (2*u3 - 3*u2 + 1) + m0 * (u3 - 2*u2 + u) + p1 * (-2*u3 + 3*u2) + m1 * (u3 - u2);
                flowDir = normalize(lerpV(bfIn.D_axis * -1.0f, spline.eval(bfIn.sCenter + mergeSpan).T, u));
            } else {
                float remToTurn = (mainSpan - turnLead) - sRel;
                float preAlign = 1.0f - smoothstepf(0.0f, 16.0f, remToTurn);
                float baseAng = ag.theta + 0.30f * std::sin(2.0f * PI * 8.0f * uLoop + ag.seed * 6.28f);
                float ang = baseAng + wrapAngle(bfOut.spec.theta - baseAng) * preAlign * 0.72f;
                float rF  = lerpf(ag.rNorm, 0.58f, preAlign);
                worldPos = computeMainPos(sCur, rF, ang, true);
            }
            oxy = streamOxy;
        } else {
            // Turning smoothly into the diverging arterial branch & fading 1->0 deep inside the dark branch tunnel!
            float tBr = x - (inTunnelLen + mainSpan - turnLead);
            scaleMul = 1.0f - smoothstepf(outTunnelLen - 5.0f, outTunnelLen, tBr);

            float turnStart = wrapPeriod(bfOut.sCenter - turnLead, L);
            float transLen  = 4.5f * bfOut.spec.radius;
            float preAng    = ag.theta + wrapAngle(bfOut.spec.theta - ag.theta) * 0.72f;
            Vec3 p0 = computeMainPos(turnStart, 0.58f, preAng, false);
            Vec3 m0 = spline.eval(turnStart).T * transLen;

            float brRadOff = ag.rNorm * 0.52f * bfOut.spec.radius;
            Vec3 radBr = bfOut.E1 * std::cos(ag.theta * 2.0f) + bfOut.E2 * std::sin(ag.theta * 2.0f);

            if (tBr < transLen) {
                float u = tBr / transLen;
                float u2 = u * u, u3 = u2 * u;
                Vec3 p1 = bfOut.evalBranchCenter(1.2f * bfOut.spec.radius) + radBr * brRadOff;
                Vec3 m1 = bfOut.D_axis * transLen;
                worldPos = p0 * (2*u3 - 3*u2 + 1) + m0 * (u3 - 2*u2 + u) + p1 * (-2*u3 + 3*u2) + m1 * (u3 - u2);
                flowDir = normalize(lerpV(spline.eval(turnStart).T, bfOut.D_axis, u));
            } else {
                float distDown = 1.2f * bfOut.spec.radius + (tBr - transLen);
                worldPos = bfOut.evalBranchCenter(distDown) + radBr * (brRadOff * (1.0f - 0.15f * distDown / bfOut.spec.length));
                flowDir = bfOut.D_axis;
            }
            oxy = streamOxy;
        }
    }

    if (scaleMul < 0.005f) return false;
    float finalScale = ag.scale * scaleMul;

    // Integer-frequency periodic rotations so orientation at uLoop = 1.0 matches uLoop = 0.0 to 1e-7!
    float angX = 2.0f * PI * ag.rotIntX * uLoop + ag.rotPhase.x;
    float angY = 2.0f * PI * ag.rotIntY * uLoop + ag.rotPhase.y;
    float angZ = 2.0f * PI * ag.rotIntZ * uLoop + ag.rotPhase.z;
    Mat4 tumble = rotateY(angY) * rotateX(angX) * rotateZ(angZ);

    Vec3 tumbX{tumble.m[0], tumble.m[1], tumble.m[2]};
    Vec3 tumbY{tumble.m[4], tumble.m[5], tumble.m[6]};
    Vec3 tumbZ = normalize(cross(tumbX, tumbY));

    if (deform > 0.001f && ag.cellKind == 0) {
        Vec3 F = normalize(flowDir);
        Vec3 ref = (std::abs(F.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 U0 = normalize(cross(ref, F));
        Vec3 V0 = cross(F, U0);

        float roll = ag.rotPhase.y + 2.0f * PI * 5.0f * uLoop;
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

    float typeCode = (ag.mode == 0) ? 0.5f : static_cast<float>(ag.cellKind);
    outInst.params = {oxy, deform, typeCode, ag.seed};
    return true;
}

// ============================================================================
// Main Vulkan Offscreen Renderer (75.0s Seamless Complete Circulation Loop)
// ============================================================================

int main(int argc, char** argv) {
    try {
        std::string outPath = (argc > 1) ? argv[1] : "13_complete_blood_circulation_loop_raw.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";
        float durationSec = (argc > 3) ? std::stof(argv[3]) : LOOP_DURATION;

        VkOffscreenContext ctx;
        ctx.init(true);

        ClosedCirculationSpline spline;
        spline.build();
        const float L = spline.loopLen;
        auto bFrames = buildLoopBranchFrames(spline);

        std::vector<SysVesselVertex> vVerts;
        std::vector<uint32_t> opaqueInds, capTransInds;
        buildLoopVesselMesh(spline, bFrames, vVerts, opaqueInds, capTransInds);
        std::vector<uint32_t> allVesselInds = opaqueInds;
        uint32_t capIndexOffset = static_cast<uint32_t>(allVesselInds.size());
        allVesselInds.insert(allVesselInds.end(), capTransInds.begin(), capTransInds.end());

        std::cout << "[Loop 13] Loop circumference L = " << L << " (" << vVerts.size() << " verts, "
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

        std::mt19937 rng(20261226);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        // 3D Trabecular Bridges in LV (around s = 0) & RV (around 0.48..0.52 L)
        std::vector<TrabecularBridgeSpec> bridges;
        for (int i = 0; i < 14; ++i) {
            float s0 = wrapPeriod((F_MITRAL + 0.008f) * L + (i % 7) * 4.2f + u01(rng), L);
            float s1 = wrapPeriod(s0 + 3.2f + u01(rng) * 1.6f, L);
            float th0 = i * 2.39996f + u01(rng) * 0.3f;
            float th1 = th0 + (0.45f + 0.35f * u01(rng)) * ((i % 2 == 0) ? 1.0f : -1.0f);
            bridges.push_back({s0, th0, s1, th1, 0.77f + 0.08f * u01(rng), 0.34f + 0.12f * u01(rng), 1.0f});
        }
        for (int i = 0; i < 14; ++i) {
            float s0 = (F_TRICUSPID + 0.008f) * L + (i % 7) * 2.8f + u01(rng);
            float s1 = s0 + 3.0f + u01(rng) * 1.5f;
            float th0 = i * 2.39996f + 0.5f;
            float th1 = th0 + (0.45f + 0.35f * u01(rng)) * ((i % 2 == 0) ? 1.0f : -1.0f);
            bridges.push_back({s0, th0, s1, th1, 0.78f + 0.08f * u01(rng), 0.32f + 0.12f * u01(rng), 0.0f});
        }

        std::vector<SysValveVertex> valveVerts;
        std::vector<uint32_t> valveInds;
        buildLoopCardiacStructures(spline, bridges, evalLoopCardiacState(0.0f), 0.0f, valveVerts, valveInds);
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

        // 5. Build Extravascular 3D Worlds Outside BOTH Translucent Capillaries:
        //    (A) Systemic Capillary: 3D Parenchymal Tissue Cells with Volumetric Inner Nuclei!
        //    (B) Pulmonary Capillary: 3D Grape-Cluster Breathing Pulmonary Alveolar Air Sacs!
        std::vector<SysCellInstance> tissueCellsInst, alveoliBaseInst;

        // (A) Systemic Tissue Cells + Volumetric Nuclei
        for (int ring = 0; ring < 24; ++ring) {
            float sC = (F_SCAP_START * L + 0.4f) + (ring / 23.0f) * ((F_SCAP_END - F_SCAP_START) * L - 1.6f);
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

        // (B) Pulmonary Alveoli (distinct rounded grape-like 3D Alveolar Air Sacs with dark inter-alveolar recesses!)
        for (int ring = 0; ring < 22; ++ring) {
            float sC = (F_PCAP_START * L + 0.4f) + (ring / 21.0f) * ((F_PCAP_END - F_PCAP_START) * L - 1.6f);
            SplineSample smp = spline.eval(sC);
            for (int layer = 0; layer < 2; ++layer) {
                int nAround = (layer == 0) ? 7 : 10;
                for (int k = 0; k < nAround; ++k) {
                    float ang = (k + 0.5f * (ring % 2) + 0.20f * (u01(rng) - 0.5f)) * (2.0f * PI / nAround);
                    float alvScale = (layer == 0) ? (0.76f + 0.20f * u01(rng)) : (1.05f + 0.32f * u01(rng));
                    float rCenter = smp.radius + alvScale * 1.12f + ((layer == 0) ? (0.24f + 0.20f * u01(rng)) : (1.35f + 0.65f * u01(rng)));
                    Vec3 radial = smp.N * std::cos(ang) + smp.B * std::sin(ang);
                    Vec3 aPos = smp.pos + radial * rCenter + smp.T * ((u01(rng) - 0.5f) * 0.40f);

                    Mat4 rot = rotateY(u01(rng) * 6.28f) * rotateX(u01(rng) * 6.28f);
                    Vec3 X{rot.m[0], rot.m[1], rot.m[2]};
                    Vec3 Y{rot.m[4], rot.m[5], rot.m[6]};
                    Vec3 Z = normalize(cross(X, Y));
                    float seed = u01(rng);

                    alveoliBaseInst.push_back({makeBasisTransform(aPos, X, Y, Z, alvScale), {2.0f, 0.5f, smp.oxy, seed}});
                }
            }
        }

        const uint32_t numTissue  = static_cast<uint32_t>(tissueCellsInst.size());
        const uint32_t numAlveoli = static_cast<uint32_t>(alveoliBaseInst.size());
        const uint32_t totalExtra = numTissue + numAlveoli;

        VkBuffer extraInstBuf;
        VkDeviceMemory extraInstMem;
        createBuffer(ctx.device, ctx.physDev, totalExtra * sizeof(SysCellInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, extraInstBuf, extraInstMem);
        SysCellInstance* extraMapped = nullptr;
        vkMapMemory(ctx.device, extraInstMem, 0, totalExtra * sizeof(SysCellInstance), 0, reinterpret_cast<void**>(&extraMapped));
        std::memcpy(extraMapped, tissueCellsInst.data(), numTissue * sizeof(SysCellInstance));
        std::memcpy(extraMapped + numTissue, alveoliBaseInst.data(), numAlveoli * sizeof(SysCellInstance));

        // 6. Populate 100% Periodic & Pop-Free Blood Cell Ecosystem
        std::vector<PeriodicCellAgent> rbcAgents, wbcAgents, pltAgents;
        auto rInt = [&]() -> int { return 8 + static_cast<int>(u01(rng) * 14.0f); };
        auto rPhs = [&]() -> Vec3 { return {u01(rng) * 6.28f, u01(rng) * 6.28f, u01(rng) * 6.28f}; };

        // Hero RBC
        rbcAgents.push_back({0, 0, 0, 0, 1, 0.0f, 0.0f, 0.0f, 0.42f, 11, 14, 9, {0.3f, 0.65f, 0.5f}, 0.5f});

        // 22 Single-File Companions (accompanying Hero around the entire closed double circulation!)
        for (int k = 1; k <= 12; ++k) {
            rbcAgents.push_back({1, 0, 0, 0, 1, static_cast<float>(k), 0.15f + 0.55f * u01(rng), u01(rng) * 6.283f,
                                 0.41f + 0.02f * u01(rng), rInt(), rInt(), rInt(), rPhs(), u01(rng)});
        }
        for (int k = 2; k <= 11; ++k) {
            rbcAgents.push_back({1, 0, 0, 0, 1, -static_cast<float>(k) - 0.5f, 0.15f + 0.55f * u01(rng), u01(rng) * 6.283f,
                                 0.39f + 0.02f * u01(rng), rInt(), rInt(), rInt(), rPhs(), u01(rng)});
        }

        // Paired Oxygenated Left-Heart Streams: Pulmonary Venous Tributaries (11..13) -> LA -> Mitral -> LV -> Aorta -> Systemic Arterial Branches (0..3)
        for (int bOut = 0; bOut < 4; ++bOut) {
            for (int i = 0; i < 120; ++i) {
                int bIn = 11 + (i % 3);
                float u0 = (i + u01(rng)) / 120.0f;
                rbcAgents.push_back({2, 0, bIn, bOut, 3, u0, 0.18f + 0.76f * std::sqrt(u01(rng)), u01(rng) * 6.283f,
                                     0.36f + 0.08f * u01(rng), rInt(), rInt(), rInt(), rPhs(), u01(rng)});
            }
            for (int i = 0; i < 6; ++i) {
                int bIn = 11 + ((i + bOut) % 3);
                wbcAgents.push_back({2, 1, bIn, bOut, 3, (i + 0.4f * u01(rng)) / 6.0f, 0.28f + 0.55f * u01(rng), u01(rng) * 6.283f,
                                     0.56f + 0.10f * u01(rng), 5, 6, 4, rPhs(), u01(rng)});
            }
            for (int i = 0; i < 22; ++i) {
                int bIn = 11 + (i % 3);
                pltAgents.push_back({2, 2, bIn, bOut, 3, (i + u01(rng)) / 22.0f, 0.25f + 0.68f * u01(rng), u01(rng) * 6.283f,
                                     0.12f + 0.04f * u01(rng), rInt() * 2, rInt() * 2, rInt() * 2, rPhs(), u01(rng)});
            }
        }

        // Paired Deoxygenated Right-Heart Streams: Systemic Venous Tributaries (4..7) -> RA -> Tricuspid -> RV -> Pulm Artery -> Pulmonary Arterial Branches (8..10)
        for (int bIn = 4; bIn < 8; ++bIn) {
            for (int i = 0; i < 120; ++i) {
                int bOut = 8 + (i % 3);
                float u0 = (i + u01(rng)) / 120.0f;
                rbcAgents.push_back({2, 0, bIn, bOut, 3, u0, 0.18f + 0.76f * std::sqrt(u01(rng)), u01(rng) * 6.283f,
                                     0.36f + 0.08f * u01(rng), rInt(), rInt(), rInt(), rPhs(), u01(rng)});
            }
            if (bIn >= 5) { // Wider venous tributaries carry returning WBCs!
                for (int i = 0; i < 7; ++i) {
                    int bOut = 8 + ((i + bIn) % 3);
                    wbcAgents.push_back({2, 1, bIn, bOut, 3, (i + 0.4f * u01(rng)) / 7.0f, 0.28f + 0.55f * u01(rng), u01(rng) * 6.283f,
                                         0.56f + 0.10f * u01(rng), 5, 6, 4, rPhs(), u01(rng)});
                }
            }
            for (int i = 0; i < 22; ++i) {
                int bOut = 8 + (i % 3);
                pltAgents.push_back({2, 2, bIn, bOut, 3, (i + u01(rng)) / 22.0f, 0.25f + 0.68f * u01(rng), u01(rng) * 6.283f,
                                     0.12f + 0.04f * u01(rng), rInt() * 2, rInt() * 2, rInt() * 2, rPhs(), u01(rng)});
            }
        }

        const size_t MAX_INSTANCES = rbcAgents.size() + wbcAgents.size() + pltAgents.size();
        VkBuffer instBuf;
        VkDeviceMemory instMem;
        createBuffer(ctx.device, ctx.physDev, MAX_INSTANCES * sizeof(SysCellInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, instBuf, instMem);
        SysCellInstance* instMapped = nullptr;
        vkMapMemory(ctx.device, instMem, 0, MAX_INSTANCES * sizeof(SysCellInstance), 0, reinterpret_cast<void**>(&instMapped));

        // 7. Periodic Gas-Exchange & Plasma Particles
        constexpr uint32_t NUM_PLASMA   = 1800;
        constexpr uint32_t NUM_SYS_O2   = 900;
        constexpr uint32_t NUM_PULM_GAS = 1100; // 800 O2 inward from Alveoli + 300 CO2 outward into Alveoli!
        constexpr uint32_t MAX_PARTICLES = NUM_PLASMA + NUM_SYS_O2 + NUM_PULM_GAS;

        struct ParticleSeed { float sRel, rFrac, theta, size, phase; int cycles; };
        std::vector<ParticleSeed> plasmaSeeds(NUM_PLASMA), sysO2Seeds(NUM_SYS_O2), pulmGasSeeds(NUM_PULM_GAS);
        for (uint32_t i = 0; i < NUM_PLASMA; ++i) {
            plasmaSeeds[i] = {u01(rng) * 56.0f - 14.0f, std::sqrt(u01(rng)) * 0.90f, u01(rng) * 6.283f,
                              0.25f + 0.55f * u01(rng), u01(rng), 3 + static_cast<int>(i % 4)};
        }
        for (uint32_t i = 0; i < NUM_SYS_O2; ++i) {
            sysO2Seeds[i] = {(F_SCAP_START * L - 0.5f) + u01(rng) * ((F_SCAP_END - F_SCAP_START) * L + 1.0f),
                             u01(rng), u01(rng) * 6.283f, 0.14f + 0.18f * u01(rng), u01(rng), 14 + static_cast<int>(i % 10)};
        }
        for (uint32_t i = 0; i < NUM_PULM_GAS; ++i) {
            pulmGasSeeds[i] = {(F_PCAP_START * L - 0.5f) + u01(rng) * ((F_PCAP_END - F_PCAP_START) * L + 1.0f),
                               u01(rng), u01(rng) * 6.283f, 0.15f + 0.19f * u01(rng), u01(rng), 16 + static_cast<int>(i % 10)};
        }

        VkBuffer partVB;
        VkDeviceMemory partVBMem;
        createBuffer(ctx.device, ctx.physDev, MAX_PARTICLES * sizeof(SysParticleVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, partVB, partVBMem);
        SysParticleVertex* partMapped = nullptr;
        vkMapMemory(ctx.device, partVBMem, 0, MAX_PARTICLES * sizeof(SysParticleVertex), 0, reinterpret_cast<void**>(&partMapped));

        // 8. Graphics Pipelines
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

        // 9. Frame-Exact Seamless Render Loop (4,500 frames @ 60fps = 75.0s)
        const uint32_t TOTAL_FRAMES = static_cast<uint32_t>(std::round(durationSec * FPS));
        FILE* pipe = openFFmpegPipe(outPath);

        for (uint32_t f = 0; f < TOTAL_FRAMES; ++f) {
            float uLoop = static_cast<float>(f) / TOTAL_FRAMES; // [0, 1) -> frame TOTAL_FRAMES == frame 0!
            float tSec  = uLoop * LOOP_DURATION;

            LoopCardiacState cs = evalLoopCardiacState(uLoop);
            float fHero = evalHeroLoopFraction(uLoop, L);
            float sHero = wrapPeriod(fHero * L, L);
            float fHeroWrap = sHero / L;
            SplineSample heroSmp = spline.eval(sHero);

            float sysCapFactor  = smoothstepf(F_SCAP_START - 0.013f, F_SCAP_START + 0.002f, fHeroWrap)
                                * (1.0f - smoothstepf(F_SCAP_END - 0.002f, F_SCAP_END + 0.013f, fHeroWrap));
            float pulmCapFactor = smoothstepf(F_PCAP_START - 0.013f, F_PCAP_START + 0.002f, fHeroWrap)
                                * (1.0f - smoothstepf(F_PCAP_END - 0.002f, F_PCAP_END + 0.013f, fHeroWrap));
            float capFactor     = clampf(sysCapFactor + pulmCapFactor, 0.0f, 1.0f);

            float followDist = lerpf(clampf(1.55f + 0.25f * heroSmp.radius, 1.85f, 3.40f), 1.32f, capFactor);
            float sCam = wrapPeriod(sHero - followDist, L);
            SplineSample camSmp = spline.eval(sCam);

            // Integer-frequency periodic camera float so camera at frame 4500 matches frame 0 identically!
            Vec3 floatOff = (camSmp.B * (0.26f * std::sin(2.0f * PI * 8.0f * uLoop))
                           + camSmp.N * (0.20f * std::cos(2.0f * PI * 6.0f * uLoop) + 0.14f))
                          * clampf((camSmp.radius - 0.55f) / 3.0f, 0.0f, 1.0f);
            Vec3 capOff = (camSmp.N * 0.15f + camSmp.B * -0.14f) * capFactor;
            Vec3 camPos = camSmp.pos + floatOff + capOff;

            float baseLook = clampf(3.6f + 1.20f * heroSmp.radius, 4.2f, 8.2f);
            float lookAhead = lerpf(baseLook, 3.20f, capFactor);
            SplineSample tgtSmp = spline.eval(sHero + lookAhead);
            Vec3 camTarget = lerpV(heroSmp.pos, tgtSmp.pos, lerpf(0.76f, 0.88f, capFactor));

            float fovDeg = lerpf(64.0f, 69.0f, capFactor);
            Mat4 vpMat = perspectiveVK(fovDeg * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.06f, 80.0f)
                       * lookAt(camPos, camTarget, camSmp.N);

            // Update breathing glow on Pulmonary Alveoli instances
            if (pulmCapFactor > 0.001f || (fHeroWrap > F_PCAP_START - 0.04f && fHeroWrap < F_PCAP_END + 0.04f)) {
                for (uint32_t i = 0; i < numAlveoli; ++i) {
                    extraMapped[numTissue + i].params.y = cs.breathGlow;
                }
            }

            buildLoopCardiacStructures(spline, bridges, cs, uLoop, valveVerts, valveInds);
            std::memcpy(valveVBMapped, valveVerts.data(), valveVerts.size() * sizeof(SysValveVertex));

            uint32_t rbcCount = 0, wbcCount = 0, pltCount = 0;
            uint32_t rbcOffset = 0;
            for (const auto& ag : rbcAgents) {
                if (evaluatePeriodicCell(ag, uLoop, sHero, sCam, cs, spline, bFrames, instMapped[rbcOffset + rbcCount])) ++rbcCount;
            }
            uint32_t wbcOffset = rbcOffset + rbcCount;
            for (const auto& ag : wbcAgents) {
                if (evaluatePeriodicCell(ag, uLoop, sHero, sCam, cs, spline, bFrames, instMapped[wbcOffset + wbcCount])) ++wbcCount;
            }
            uint32_t pltOffset = wbcOffset + wbcCount;
            for (const auto& ag : pltAgents) {
                if (evaluatePeriodicCell(ag, uLoop, sHero, sCam, cs, spline, bFrames, instMapped[pltOffset + pltCount])) ++pltCount;
            }

            // Periodic Plasma & Gas-Exchange Particles
            uint32_t activeParticles = 0;
            float oxyEnv = heroSmp.oxy;
            for (uint32_t i = 0; i < NUM_PLASMA; ++i) {
                const auto& ps = plasmaSeeds[i];
                float sRel = std::fmod(ps.sRel + 56.0f * ps.cycles * uLoop + 112.0f, 56.0f) - 14.0f;
                float sP = wrapPeriod(sCam + sRel, L);
                SplineSample smp = spline.eval(sP);
                float r = ps.rFrac * smp.radius * 0.90f;
                float ang = ps.theta + 0.25f * std::sin(2.0f * PI * 6.0f * uLoop + ps.phase * 6.28f);
                Vec3 pos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * r;

                Vec3 artCol = (i % 3 == 0) ? Vec3{1.0f, 0.72f, 0.35f} : Vec3{1.0f, 0.32f, 0.26f};
                Vec3 venCol = (i % 3 == 0) ? Vec3{0.52f, 0.38f, 0.78f} : Vec3{0.48f, 0.14f, 0.36f};
                Vec3 c = lerpV(venCol, artCol, smp.oxy);
                partMapped[activeParticles++] = {{pos.x, pos.y, pos.z, ps.size}, {c.x, c.y, c.z, 0.48f}};
            }

            // Systemic Capillary O2 Diffusion: OUTWARD from RBCs into 3D Parenchymal Tissue Cells!
            if (fHeroWrap > F_SCAP_START - 0.03f && fHeroWrap < F_SCAP_END + 0.03f) {
                for (uint32_t i = 0; i < NUM_SYS_O2; ++i) {
                    const auto& os = sysO2Seeds[i];
                    float life = std::fmod(os.phase + os.cycles * uLoop, 1.0f);
                    SplineSample smp = spline.eval(os.sRel + 0.45f * life);
                    float rDiff = lerpf(0.18f, 1.85f, life);
                    float ang = os.theta + 0.35f * life;
                    Vec3 pos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * rDiff;

                    float alpha = std::sin(life * PI) * 0.95f;
                    Vec3 o2Col = lerpV(Vec3{1.0f, 0.95f, 0.65f}, Vec3{0.42f, 0.95f, 1.0f}, life) * 1.35f;
                    partMapped[activeParticles++] = {{pos.x, pos.y, pos.z, os.size * (1.8f + 0.8f * life)},
                                                     {o2Col.x, o2Col.y, o2Col.z, alpha}};
                }
            }

            // Pulmonary Capillary Gas Exchange:
            // - Fresh O2 particles stream INWARD from 3D Breathing Alveoli (r = 2.15 -> 0.18) into dark RBCs!
            // - Dark violet-blue CO2 particles diffuse OUTWARD (r = 0.20 -> 1.85) from RBCs into Alveoli!
            if (fHeroWrap > F_PCAP_START - 0.03f && fHeroWrap < F_PCAP_END + 0.03f) {
                for (uint32_t i = 0; i < NUM_PULM_GAS; ++i) {
                    const auto& gs = pulmGasSeeds[i];
                    float life = std::fmod(gs.phase + gs.cycles * uLoop, 1.0f);
                    bool isO2Inward = (i < 800);
                    float rDiff = isO2Inward ? lerpf(2.15f, 0.18f, life) : lerpf(0.20f, 1.85f, life);
                    SplineSample smp = spline.eval(gs.sRel + 0.40f * life);
                    float ang = gs.theta + (isO2Inward ? -0.35f : 0.35f) * life;
                    Vec3 pos = smp.pos + (smp.N * std::cos(ang) + smp.B * std::sin(ang)) * rDiff;

                    float alpha = std::sin(life * PI) * (isO2Inward ? 0.95f : 0.72f);
                    Vec3 gasCol = isO2Inward
                        ? lerpV(Vec3{0.55f, 0.96f, 1.0f}, Vec3{1.0f, 0.92f, 0.68f}, life) * 1.40f
                        : Vec3{0.55f, 0.38f, 0.92f};
                    partMapped[activeParticles++] = {{pos.x, pos.y, pos.z, gs.size * 1.9f},
                                                     {gasCol.x, gasCol.y, gasCol.z, alpha}};
                }
            }

            // Seamless loop: fadeAlpha = 1.0 always (frame 4500 == frame 0 with zero brightness dip!)
            float fadeAlpha = 1.0f;
            bool inHeart = (heroSmp.zone < 1.05f || heroSmp.zone > 3.95f);
            float fogDensity = inHeart ? 0.0020f : 0.0055f;
            fogDensity = lerpf(fogDensity, 0.016f, capFactor);

            ScenePush pc{};
            pc.viewProj    = vpMat;
            pc.camPosTime  = {camPos.x, camPos.y, camPos.z, tSec};
            pc.envParams   = {oxyEnv, cs.ventSystole, fadeAlpha, fogDensity};
            pc.pulseParams = {cs.beatPhase, cs.atrialSystole, F_AORTIC_VALVE * L, 0.5f + 0.5f * std::sin(2.0f * PI * 36.0f * uLoop)};

            VK_CHECK(vkResetCommandBuffer(ctx.cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK_CHECK(vkBeginCommandBuffer(ctx.cmd, &cbbi));

            Vec3 rawFog = lerpV(Vec3{0.0045f, 0.0005f, 0.0035f}, Vec3{0.0110f, 0.0007f, 0.0014f}, oxyEnv);
            auto aces1 = [](float x) { return clampf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f); };
            Vec3 clearRGB{std::pow(aces1(rawFog.x), 1.0f / 2.2f), std::pow(aces1(rawFog.y), 1.0f / 2.2f), std::pow(aces1(rawFog.z), 1.0f / 2.2f)};

            VkClearValue clears[2]{};
            clears[0].color = {{clearRGB.x, clearRGB.y, clearRGB.z, 1.0f}};
            clears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, ctx.renderPass, ctx.framebuffer,
                                       {{0, 0}, {WIDTH, HEIGHT}}, 2, clears};
            vkCmdBeginRenderPass(ctx.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ScenePush), &pc);
            VkDeviceSize zeroOff = 0;

            // Pass 1: Opaque Vessels, 4 Heart Chambers & 14 Open-Mouthed Side Branches
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vesselPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, vIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(opaqueInds.size()), 1, 0, 0, 0);

            // Pass 2a: Systemic Capillary Extravascular 3D Tissue Cells (with volumetric 3D Nuclei!)
            if (fHeroWrap > F_SCAP_START - 0.030f && fHeroWrap < F_SCAP_END + 0.030f) {
                VkBuffer eBufs[2]{sphVB, extraInstBuf};
                VkDeviceSize tOffs[2]{0, 0};
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, extraOpaquePipe);
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, eBufs, tOffs);
                vkCmdBindIndexBuffer(ctx.cmd, sphIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(sphInds.size()), numTissue, 0, 0, 0);
            }

            // Pass 2b: Pulmonary Capillary Extravascular 3D Breathing Alveolar Sacs (立體肺泡囊群)!
            if (fHeroWrap > F_PCAP_START - 0.030f && fHeroWrap < F_PCAP_END + 0.030f) {
                VkBuffer eBufs[2]{sphVB, extraInstBuf};
                VkDeviceSize alvOffs[2]{0, numTissue * sizeof(SysCellInstance)};
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, extraOpaquePipe);
                vkCmdBindVertexBuffers(ctx.cmd, 0, 2, eBufs, alvOffs);
                vkCmdBindIndexBuffer(ctx.cmd, sphIB, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(sphInds.size()), numAlveoli, 0, 0, 0);
            }

            // Pass 3: All 4 Cardiac Valves + 2 Venous Valves + Trabeculae + 60 White Chordae Tendineae
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, valvePipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &valveVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, valveIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(valveInds.size()), 1, 0, 0, 0);

            // Pass 4: Opaque Blood Cells (RBCs, WBCs, Platelets)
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

            // Pass 5: Semi-Transparent Endothelial Walls of Systemic & Pulmonary Capillaries!
            vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, capTransPipe);
            vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vVB, &zeroOff);
            vkCmdBindIndexBuffer(ctx.cmd, vIB, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ctx.cmd, static_cast<uint32_t>(capTransInds.size()), 1, capIndexOffset, 0, 0);

            // Pass 6: Gas-Exchange (O2 / CO2) & Plasma Particles
            if (activeParticles > 0) {
                vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particlePipe);
                vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &partVB, &zeroOff);
                vkCmdDraw(ctx.cmd, activeParticles, 1, 0, 0);
            }

            vkCmdEndRenderPass(ctx.cmd);
            ctx.submitAndReadback(pipe);

            if ((f + 1) % 750 == 0 || f == TOTAL_FRAMES - 1) {
                std::cout << "[Render 13] Frame " << (f + 1) << " / " << TOTAL_FRAMES
                          << " (t=" << tSec << "s, fHero=" << fHeroWrap << ")\n";
            }
        }

        if (_pclose(pipe) != 0) throw std::runtime_error("ffmpeg encoding failed");
        vkDeviceWaitIdle(ctx.device);

        vkUnmapMemory(ctx.device, valveVBMem);
        vkUnmapMemory(ctx.device, extraInstMem);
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
        std::cout << "[Done 13] Rendered " << TOTAL_FRAMES << " seamless frames -> " << outPath << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}

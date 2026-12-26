#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragMeta; // x = firePhase (-1=resting), y = normDist (0..1), z = partType (0=soma,1=dendrite,2=axon/node,3=myelin,4=bouton), w = seed

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
    vec4 sigPosGlow;
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 camPos = pc.camPosPhase.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    float phase = pc.camPosPhase.w;
    float u = phase / 6.28318530718;
    float firePhase = fragMeta.x;
    float normDist  = fragMeta.y;
    float partType  = fragMeta.z;
    float seed      = fragMeta.w;

    // Key & rim lighting for wet biological tissue
    vec3 L1 = normalize(vec3(0.35, 0.90, 0.25));
    vec3 L2 = normalize(vec3(-0.6, -0.3, -0.7));
    float ndl1 = max(dot(N, L1), 0.0);
    float wrapLight = clamp((dot(N, L1) + 0.25) / 1.25, 0.0, 1.0);
    float sss = pow(clamp(dot(V, -L1) * 0.5 + 0.5, 0.0, 1.0), 3.0) * 0.25
              + pow(clamp(1.0 - abs(dot(N, V)), 0.0, 1.0), 2.4) * 0.15;

    vec3 H = normalize(L1 + V);
    float wetSpec = pow(max(dot(N, H), 0.0), 128.0) * 0.16;
    float backRim = max(dot(N, L2), 0.0) * 0.08;
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

    float tex = sin(fragWorldPos.x * 7.5 + seed * 11.0)
              * cos(fragWorldPos.y * 8.2 + fragWorldPos.z * 6.8) * 0.5 + 0.5;

    // Distinct anatomical tissue palettes:
    // 0,1 (Soma & Dendrites): Deep Sapphire Blue
    // 2 (Axon / Nodes of Ranvier): Rich Jade-Emerald Teal
    // 3 (Myelin Sheath): Warm Lipid Champagne-Ivory (insulator)
    // 4 (Synaptic Bouton): Deep Violet-Plum
    vec3 deepTissue  = vec3(0.005, 0.012, 0.032);
    vec3 midTissue   = vec3(0.015, 0.042, 0.090);
    vec3 lightTissue = vec3(0.032, 0.085, 0.155);
    vec3 sssTint     = vec3(0.01, 0.08, 0.14);
    vec3 rimTint     = vec3(0.02, 0.15, 0.28);

    if (partType > 1.5 && partType < 2.5) {
        // 2: Exposed Axon & Nodes of Ranvier (Jade-Emerald)
        deepTissue  = vec3(0.004, 0.022, 0.020);
        midTissue   = vec3(0.012, 0.072, 0.064);
        lightTissue = vec3(0.024, 0.135, 0.112);
        sssTint     = vec3(0.01, 0.12, 0.09);
        rimTint     = vec3(0.03, 0.24, 0.18);
    } else if (partType > 2.5 && partType < 3.5) {
        // 3: Myelin Sheath (Warm Lipid Champagne-Sand, distinct from blue/emerald)
        deepTissue  = vec3(0.026, 0.017, 0.014);
        midTissue   = vec3(0.078, 0.054, 0.044);
        lightTissue = vec3(0.140, 0.102, 0.082);
        sssTint     = vec3(0.12, 0.07, 0.05);
        rimTint     = vec3(0.22, 0.16, 0.12);
    } else if (partType > 3.5) {
        // 4: Synaptic Bouton (Deep Violet-Plum)
        deepTissue  = vec3(0.018, 0.006, 0.028);
        midTissue   = vec3(0.055, 0.018, 0.078);
        lightTissue = vec3(0.105, 0.036, 0.135);
        sssTint     = vec3(0.10, 0.03, 0.14);
        rimTint     = vec3(0.20, 0.08, 0.26);
    }

    vec3 baseMembrane = mix(deepTissue, midTissue, wrapLight);
    baseMembrane = mix(baseMembrane, lightTissue, ndl1 * 0.40 + tex * 0.08);

    vec3 col = baseMembrane;
    col += sssTint * sss * 0.45;
    col += rimTint * fresnel * 0.45;
    col += vec3(0.16, 0.26, 0.32) * wetSpec;
    col += vec3(0.01, 0.03, 0.06) * backRim;

    // Soma intracellular depth
    if (partType < 0.5) {
        vec3 nucleusGlow = mix(vec3(0.01, 0.05, 0.10), vec3(0.07, 0.02, 0.04), 0.45);
        col += nucleusGlow * (0.25 + 0.18 * (1.0 - max(dot(N, V), 0.0)));
    }

    // Topological Causal Signal Propagation (NO spatial wireless glowing!)
    if (firePhase >= 0.0) {
        float dt = fract(u - firePhase); // 0.0..0.20 is one full neuron-to-neuron cycle
        float pulse = 0.0;
        vec3 pulseCol = vec3(0.86, 0.40, 0.008);
        vec3 haloCol  = vec3(0.66, 0.20, 0.003);

        if (partType > 0.5 && partType < 1.5) {
            // 1: Dendrite — Centripetal graded EPSP (normDist 1.0 -> 0.0 into Soma) during dt in [0.00, 0.05]
            float front = 1.0 - (dt / 0.05);
            if (dt < 0.065) {
                float atten = 0.45 + 0.55 * (1.0 - normDist);
                pulse = exp(-pow((normDist - front) * 4.5, 2.0)) * atten * 0.72;
                pulseCol = vec3(0.16, 0.76, 0.86); // Graded EPSP cyan-aqua
                haloCol  = vec3(0.06, 0.42, 0.56);
            }
        } else if (partType < 0.5) {
            // 0: Soma — Integration & Axon Hillock (AIS) threshold firing during dt in [0.04, 0.085]
            float somaWave = exp(-pow((dt - 0.062) / 0.018, 2.0));
            pulse = somaWave * 0.92;
        } else if (partType > 1.5 && partType < 2.5) {
            // 2: Axon & Nodes of Ranvier — Saltatory Action Potential (normDist 0.0 -> 1.0) during dt in [0.07, 0.16]
            float front = (dt - 0.07) / 0.09;
            if (dt > 0.055 && dt < 0.185) {
                pulse = exp(-pow((normDist - front) * 6.5, 2.0));
            }
        } else if (partType > 3.5) {
            // 4: Synaptic Bouton — Ca2+ influx & vesicle release during dt in [0.155, 0.195]
            float synWave = exp(-pow((dt - 0.175) / 0.016, 2.0));
            pulse = synWave * 0.95;
        }
        // Note: partType == 3 (Myelin Sheath) is an insulator and does NOT fire!

        float halo = clamp(pulse * 0.85, 0.0, 1.0);
        col *= pow(1.0 - halo, 2.0);
        col += haloCol * halo * 0.72;
        col = mix(col, pulseCol, clamp(pulse * 0.92, 0.0, 0.92));
    }

    // Intracerebral tissue fog matching brain_bg.frag
    float fog = 1.0 - exp(-0.0048 * dist * dist);
    vec3 fogCol = vec3(0.026, 0.025, 0.052);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

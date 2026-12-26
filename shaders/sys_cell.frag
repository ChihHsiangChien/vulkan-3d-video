#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragParams; // x = oxyLevel, y = deform, z = cellType, w = tintSeed
layout(location = 3) in vec3 fragLocalPos;

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;
    vec4 envParams;    // x = oxyEnv, y = lvSystole, z = fadeAlpha, w = fogDensity
    vec4 pulseParams;
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 camPos = pc.camPosTime.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    vec3 L1 = normalize(V + vec3(0.24, 0.42, 0.15));
    vec3 L2 = normalize(vec3(-0.38, -0.55, 0.28));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 46.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

    float oxy = clamp(fragParams.x, 0.0, 1.0);
    float cellType = fragParams.z;
    float seed = fragParams.w;
    vec3 col;

    if (cellType < 0.8) {
        // Red Blood Cell (0.0 = regular RBC, 0.5 = Hero RBC)
        float r = length(fragLocalPos.xz);
        float centerThin = 1.0 - smoothstep(0.0, 0.72, r);

        // Bright Oxygenated Arterial Crimson vs Dark Deoxygenated Venous Maroon-Plum
        vec3 oxyRim    = vec3(0.68, 0.020, 0.028);
        vec3 oxyCenter = vec3(0.96, 0.140, 0.095);
        vec3 oxySSS    = vec3(1.00, 0.240, 0.160);

        vec3 deoRim    = vec3(0.16, 0.008, 0.044);
        vec3 deoCenter = vec3(0.32, 0.024, 0.090);
        vec3 deoSSS    = vec3(0.46, 0.065, 0.210);

        vec3 rimCol = mix(deoRim, oxyRim, oxy);
        vec3 ctrCol = mix(deoCenter, oxyCenter, oxy);
        vec3 sssCol = mix(deoSSS, oxySSS, oxy);

        float varTint = 0.88 + 0.20 * seed;
        if (cellType > 0.25) varTint = 1.05;
        vec3 baseRBC = mix(rimCol, ctrCol, centerThin * 0.62) * varTint;

        col = baseRBC * (0.24 + 1.15 * diff1 + 0.30 * diff2);
        col += sssCol * (fresnel * 0.75 + centerThin * 0.20);
        col += mix(vec3(0.76, 0.62, 0.84), vec3(1.0, 0.78, 0.74), oxy) * spec * 0.52;
    } else if (cellType < 1.5) {
        // White Blood Cell (Leukocyte) with sculpted microvilli ruffles
        float rLen = length(fragLocalPos);
        float cavity = clamp((rLen - 0.86) / 0.28, 0.0, 1.0);
        vec3 deepCrevice = mix(vec3(0.07, 0.09, 0.24), vec3(0.11, 0.14, 0.36), oxy);
        vec3 outerMembrane = mix(vec3(0.32, 0.50, 0.78), vec3(0.44, 0.68, 0.94), oxy);
        vec3 baseWBC = mix(deepCrevice, outerMembrane, cavity);

        float ao = 0.34 + 0.66 * cavity;
        col = baseWBC * (0.22 + 0.86 * diff1 + 0.28 * diff2) * ao;
        col += vec3(0.28, 0.68, 0.96) * fresnel * 0.60 * (0.4 + 0.6 * cavity);
        col += vec3(0.85, 0.92, 1.0) * spec * 0.35 * cavity;
    } else {
        // Platelet (Thrombocyte): natural organic translucent warm-amber / plum-rose lenticular body
        float rLen = length(fragLocalPos.xz);
        float core = 1.0 - smoothstep(0.1, 0.95, rLen);
        vec3 pltEdge = mix(vec3(0.26, 0.14, 0.30), vec3(0.58, 0.32, 0.24), oxy);
        vec3 pltCore = mix(vec3(0.42, 0.26, 0.48), vec3(0.82, 0.54, 0.38), oxy);
        vec3 pltBase = mix(pltEdge, pltCore, core);
        vec3 pltRim  = mix(vec3(0.48, 0.32, 0.60), vec3(0.92, 0.66, 0.44), oxy);
        col = pltBase * (0.20 + 0.88 * diff1 + 0.22 * diff2)
            + pltRim * fresnel * 0.42
            + vec3(0.95, 0.86, 0.82) * spec * 0.38;
    }

    float fog = 1.0 - exp(-pc.envParams.w * dist * dist);
    vec3 fogCol = mix(vec3(0.0045, 0.0005, 0.0035), vec3(0.0110, 0.0007, 0.0014), pc.envParams.x);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2)) * pc.envParams.z;
    outColor = vec4(col, 1.0);
}

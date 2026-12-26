#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragColorType;
layout(location = 3) in vec3 fragLocalPos;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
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

    // Key light from camera + overhead warm scatter
    vec3 L1 = normalize(V + vec3(0.25, 0.45, 0.15));
    vec3 L2 = normalize(vec3(-0.4, -0.6, 0.3));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 42.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

    vec3 col;
    if (fragColorType.a < 0.5) {
        // Red Blood Cell (Erythrocyte): richer crimson in thick rim, translucent ruby in thin center
        float r = length(fragLocalPos.xz);
        float centerThin = 1.0 - smoothstep(0.0, 0.72, r);
        vec3 baseRBC = mix(vec3(0.68, 0.025, 0.035), vec3(0.95, 0.14, 0.10), centerThin * 0.6);
        baseRBC *= fragColorType.rgb;

        // Subsurface scattering + wet membrane specular
        col = baseRBC * (0.28 + 1.15 * diff1 + 0.35 * diff2);
        col += vec3(1.0, 0.25, 0.18) * (fresnel * 0.75 + centerThin * 0.25);
        col += vec3(1.0, 0.78, 0.75) * spec * 0.55;
    } else {
        // White Blood Cell (Leukocyte): sculpted microvilli with deep indigo crevices & cyan-violet rim
        float rLen = length(fragLocalPos);
        float cavity = clamp((rLen - 0.86) / 0.28, 0.0, 1.0); // 0 in deep folds, 1 on microvilli tips
        vec3 deepCrevice = vec3(0.10, 0.14, 0.36);
        vec3 outerMembrane = vec3(0.42, 0.68, 0.96);
        vec3 baseWBC = mix(deepCrevice, outerMembrane, cavity);

        float ao = 0.35 + 0.65 * cavity;
        col = baseWBC * (0.25 + 0.85 * diff1 + 0.30 * diff2) * ao;
        col += vec3(0.28, 0.72, 1.0) * fresnel * 0.65 * (0.4 + 0.6 * cavity);
        col += vec3(0.85, 0.92, 1.0) * spec * 0.35 * cavity;
    }

    // Warm crimson plasma depth fog
    float fog = 1.0 - exp(-0.0065 * dist * dist);
    vec3 fogCol = vec3(0.11, 0.008, 0.014);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

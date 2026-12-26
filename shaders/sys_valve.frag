#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragMeta; // x = u, y = v, z = matType, w = localOxy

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
    if (!gl_FrontFacing) N = -N;

    vec3 camPos = pc.camPosTime.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    float headAtten = 1.0 / (1.0 + 0.010 * dist + 0.0018 * dist * dist);
    vec3 L1 = normalize(V + vec3(0.22, 0.35, 0.15));
    vec3 L2 = normalize(vec3(-0.3, -0.4, -0.6));
    float diff1 = max(dot(N, L1), 0.0);
    float backTrans = max(dot(-N, L1), 0.0) * 0.5 + max(dot(N, L2), 0.0) * 0.5;
    vec3 H = normalize(L1 + V);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);

    float matType = fragMeta.z;
    float oxy = clamp(fragMeta.w, 0.0, 1.0);
    vec3 col;

    if (matType < 0.5) {
        // 0: Translucent fibrous valve leaflet (Aortic, Venous, Tricuspid)
        float fiber = 0.5 + 0.5 * sin(fragMeta.x * 46.0 + sin(fragMeta.y * 14.0) * 1.6);
        vec3 rootTint = mix(vec3(0.24, 0.05, 0.12), vec3(0.52, 0.10, 0.11), oxy);
        vec3 pearlTip = mix(vec3(0.62, 0.54, 0.66), vec3(0.88, 0.72, 0.68), oxy);
        vec3 base = mix(rootTint, pearlTip, smoothstep(0.0, 0.78, fragMeta.y));
        base *= (0.86 + 0.18 * fiber);

        float spec = pow(max(dot(N, H), 0.0), 60.0);
        vec3 transCol = mix(vec3(0.42, 0.12, 0.28), vec3(0.88, 0.26, 0.20), oxy);
        col = base * (0.20 + 0.90 * diff1 * headAtten)
            + transCol * (0.28 * backTrans + 0.32 * fresnel) * headAtten
            + vec3(1.0, 0.92, 0.90) * spec * 0.62 * headAtten;
    } else if (matType < 1.5) {
        // 1: Glistening white collagenous Chordae Tendineae with 3D cylindrical shading
        vec3 pearlCord = mix(vec3(0.66, 0.60, 0.72), vec3(0.88, 0.78, 0.76), oxy);
        float spec = pow(max(dot(N, H), 0.0), 76.0);
        col = pearlCord * (0.22 + 0.92 * diff1 * headAtten)
            + mix(vec3(0.38, 0.16, 0.42), vec3(0.85, 0.32, 0.28), oxy) * (0.25 * fresnel)
            + vec3(1.0, 0.98, 0.96) * spec * 0.85 * headAtten;
    } else {
        // 2: Muscular Papillary Muscles & 3D Trabecular Bridges
        float striation = 0.5 + 0.5 * sin(fragMeta.x * 18.0 + fragMeta.y * 12.0);
        vec3 muscleBase = mix(vec3(0.14, 0.012, 0.044), vec3(0.38, 0.022, 0.030), oxy);
        muscleBase *= (0.78 + 0.34 * striation);
        vec3 fibrousCap = mix(vec3(0.56, 0.48, 0.62), vec3(0.78, 0.60, 0.58), oxy);
        vec3 base = mix(muscleBase, fibrousCap, smoothstep(0.80, 0.98, fragMeta.y));
        float spec = pow(max(dot(N, H), 0.0), 42.0);
        vec3 sss = mix(vec3(0.36, 0.05, 0.16), vec3(0.82, 0.12, 0.09), oxy);
        col = base * (0.18 + 1.05 * diff1 * headAtten)
            + sss * (0.28 * fresnel * headAtten)
            + vec3(1.0, 0.76, 0.74) * spec * 0.48 * headAtten;
    }

    float fog = 1.0 - exp(-pc.envParams.w * dist * dist);
    vec3 fogCol = mix(vec3(0.0045, 0.0005, 0.0035), vec3(0.0110, 0.0007, 0.0014), pc.envParams.x);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2)) * pc.envParams.z;
    outColor = vec4(col, 1.0);
}

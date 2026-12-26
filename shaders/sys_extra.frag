#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragParams; // x = extraType (1=TissueCellWithNucleus, 2=PulmonaryAlveolus), y = breathOrGlow, z = oxyContext, w = seed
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

// Fine honeycomb elastic & capillary septal fiber network wrapping each 3D Pulmonary Alveolus
float alveolarSeptaPattern(vec3 p) {
    float f1 = abs(sin(p.x * 8.5 + 0.6 * cos(p.y * 6.5)));
    float f2 = abs(sin(p.y * 8.0 + 0.6 * cos(p.z * 7.5)));
    float f3 = abs(sin(p.z * 8.5 + 0.6 * cos(p.x * 7.0)));
    float web = min(min(f1, f2), f3);
    return 1.0 - smoothstep(0.0, 0.13, web);
}

void main() {
    vec3 N = normalize(fragNormal);
    if (!gl_FrontFacing) N = -N;

    vec3 camPos = pc.camPosTime.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    float atten = 1.0 / (1.0 + 0.020 * dist + 0.0048 * dist * dist);
    vec3 L1 = normalize(V + vec3(0.28, 0.42, 0.16));
    float diff = max(dot(N, L1), 0.0);
    float nv   = clamp(dot(N, V), 0.0, 1.0);
    vec3 H = normalize(L1 + V);
    float fresnel = pow(1.0 - nv, 2.6);

    float extraType = fragParams.x;
    float seed = fragParams.w;
    vec3 col;

    if (extraType < 1.5) {
        // 1: 3D Parenchymal Tissue Cell with Volumetric Intracellular Nucleus & Nucleolus (立體組織細胞＋細胞核)!
        // Ray impact parameter b = sqrt(1 - (N.V)^2) measures how close the sightline passes to the 3D cell center!
        vec3 nucOffN = normalize(N + 0.14 * vec3(sin(seed * 17.0), cos(seed * 23.0), sin(seed * 31.0)));
        float nvNuc  = clamp(dot(nucOffN, V), 0.0, 1.0);
        float b2     = 1.0 - nvNuc * nvNuc;

        // Soft 3D volumetric Nucleus (radius ~0.44 of cell) & dense inner Nucleolus (radius ~0.16)
        float nucChord  = sqrt(max(0.0, 0.21 - b2)) / 0.458; // 0 at nucleus edge, 1 through nucleus center
        float nucleolus = smoothstep(0.032, 0.004, b2);

        float chromatin = 0.5 + 0.5 * sin(fragLocalPos.x * 16.0 + seed * 11.0) * cos(fragLocalPos.y * 16.0) * sin(fragLocalPos.z * 16.0);
        float organelles= pow(max(0.0, sin(fragLocalPos.x * 20.0 + seed * 9.0) * cos(fragLocalPos.y * 20.0 - seed * 7.0)), 3.0);

        // Warm golden-amber / soft peach-rose translucent cytoplasm contrasting clearly with crimson blood!
        vec3 cytoEdge = mix(vec3(0.18, 0.06, 0.05), vec3(0.32, 0.12, 0.09), seed);
        vec3 cytoBody = mix(vec3(0.56, 0.25, 0.16), vec3(0.74, 0.38, 0.22), seed);
        vec3 cytoCol  = mix(cytoEdge, cytoBody, pow(nv, 0.65));

        // Deep violet-plum volumetric Nucleus + dark ruby-purple Nucleolus suspended inside the cytoplasm!
        vec3 nucCol = mix(vec3(0.20, 0.05, 0.22), vec3(0.38, 0.12, 0.34), chromatin);
        nucCol = mix(nucCol, vec3(0.10, 0.02, 0.13), nucleolus * 0.75);

        vec3 interior = mix(cytoCol, nucCol, smoothstep(0.0, 0.85, nucChord) * 0.86);
        float spec = pow(max(dot(N, H), 0.0), 46.0);

        col = interior * (0.20 + 0.96 * diff * atten)
            + vec3(0.98, 0.66, 0.38) * (0.42 * fresnel * atten + 0.22 * organelles * atten)
            + vec3(1.0, 0.92, 0.84) * spec * 0.45 * atten;
    } else {
        // 2: 3D Grape-Cluster Pulmonary Alveolar Air Sac (立體呼吸肺泡球囊):
        //    Strong 3D spherical shading: glowing air-filled warm ivory-peach core + dark coral-plum spherical rim
        //    so each individual round alveolus pops out in unmistakable 3D relief!
        float breath = fragParams.y; // 0..1 respiratory expansion
        float septa  = alveolarSeptaPattern(fragLocalPos + vec3(seed * 2.3));

        // Deep shaded inter-alveolar recess at grazing edges (nv -> 0) vs luminous air-filled sac center (nv -> 1)
        vec3 sacEdge = vec3(0.13, 0.035, 0.055);
        vec3 sacAir  = mix(vec3(0.76, 0.54, 0.52), vec3(1.00, 0.86, 0.80), 0.50 + 0.50 * breath);
        float sphereDome = pow(nv, 0.78);
        vec3 base = mix(sacEdge, sacAir, sphereDome);

        // Delicate elastic/capillary septal web across the curved alveolar surface
        vec3 fiberCol = vec3(0.58, 0.20, 0.22);
        base = mix(base, fiberCol, septa * 0.45 * (0.3 + 0.7 * sphereDome));

        // Fresh inhaled cyan-white oxygen luminescence inside the air-filled dome + wet surfactant specular
        float spec = pow(max(dot(N, H), 0.0), 58.0);
        vec3 o2Glow = vec3(0.48, 0.92, 1.00) * (0.28 * pow(nv, 1.8) * (0.4 + 0.6 * breath));

        col = base * (0.22 + 0.95 * diff * atten)
            + o2Glow * atten
            + vec3(0.95, 0.58, 0.52) * (0.18 * fresnel * atten)
            + vec3(1.0, 0.96, 0.94) * spec * 0.58 * atten;
    }

    // Smoothly fade distant extravascular structures into deep interstitial darkness so exit into venules is 100% seamless!
    float distFade = smoothstep(4.8, 9.2, dist);
    float fog = clamp(max(1.0 - exp(-pc.envParams.w * 0.55 * dist * dist), distFade), 0.0, 1.0);
    vec3 fogCol = mix(vec3(0.0045, 0.0005, 0.0035), vec3(0.0110, 0.0007, 0.0014), pc.envParams.x);
    col = mix(col, fogCol, fog);

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2)) * pc.envParams.z;
    outColor = vec4(col, 1.0);
}

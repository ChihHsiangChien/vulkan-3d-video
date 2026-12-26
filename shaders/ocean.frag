#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragGridUV;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosTime;
} pc;

layout(location = 0) out vec4 outColor;

vec3 synthSky(vec3 rd, float time) {
    float horizon = clamp(rd.y, 0.0, 1.0);
    vec3 col = mix(vec3(0.45, 0.06, 0.38), vec3(0.02, 0.01, 0.08), pow(horizon, 0.55));

    // Retro segmented sun on horizon (-Z direction)
    vec3 sunDir = normalize(vec3(0.0, 0.14, -1.0));
    float sunDist = length(rd - sunDir);
    if (sunDist < 0.22) {
        float sunGrad = clamp((rd.y - (sunDir.y - 0.22)) / 0.44, 0.0, 1.0);
        vec3 sunCol = mix(vec3(1.0, 0.15, 0.45), vec3(1.0, 0.85, 0.20), sunGrad);
        // Horizontal synthwave scanline cuts
        float stripe = sin(rd.y * 190.0);
        float cut = smoothstep(-0.2, 0.2, stripe + sunGrad * 0.85);
        float edge = smoothstep(0.22, 0.205, sunDist);
        col = mix(col, sunCol * 2.2, edge * cut);
    }
    // Sun halo
    col += vec3(1.0, 0.25, 0.55) * exp(-6.5 * sunDist) * 0.65;
    return col;
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(pc.camPosTime.xyz - fragWorldPos);
    float time = pc.camPosTime.w;

    // Neon wireframe grid lines using screen-space derivatives
    vec2 grid = abs(fract(fragGridUV * 0.65 - 0.5) - 0.5) / max(fwidth(fragGridUV * 0.65), vec2(0.0001));
    float line = 1.0 - min(min(grid.x, grid.y), 1.0);

    float isMountain = smoothstep(0.35, 1.8, fragWorldPos.y);
    vec3 neonLineCol = mix(vec3(0.05, 0.92, 1.0), vec3(1.0, 0.18, 0.72), isMountain);

    // Specular reflection from retro sun
    vec3 R = reflect(-V, N);
    vec3 envRefl = synthSky(R, time);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.5);

    vec3 baseSurface = mix(vec3(0.015, 0.018, 0.045), vec3(0.05, 0.02, 0.08), isMountain);
    vec3 col = baseSurface + envRefl * (0.25 + 0.85 * fresnel);
    col += neonLineCol * line * (1.2 + 1.4 * isMountain);

    // Distance fog into glowing synthwave horizon
    float dist = length(pc.camPosTime.xyz - fragWorldPos);
    float fog = 1.0 - exp(-0.00075 * dist * dist);
    vec3 fogCol = synthSky(normalize(fragWorldPos - pc.camPosTime.xyz), time);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

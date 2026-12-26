#version 450

layout(location = 0) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Push {
    mat4 invViewProj;
    vec4 camPosTime;
} pc;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec4 ndc = vec4(fragUV * 2.0 - 1.0, 1.0, 1.0);
    vec4 worldFar = pc.invViewProj * ndc;
    vec3 rd = normalize(worldFar.xyz / worldFar.w - pc.camPosTime.xyz);

    float horizon = clamp(rd.y, 0.0, 1.0);
    vec3 col = mix(vec3(0.45, 0.06, 0.38), vec3(0.02, 0.01, 0.08), pow(horizon, 0.55));

    // Twinkling starfield in upper sky
    if (rd.y > 0.05) {
        vec2 starUV = rd.xz / (rd.y + 0.35) * 42.0;
        vec2 id = floor(starUV);
        vec2 gv = fract(starUV) - 0.5;
        float n = hash21(id);
        if (n > 0.94) {
            float d = length(gv);
            float twinkle = 0.6 + 0.4 * sin(pc.camPosTime.w * 4.0 + n * 40.0);
            col += vec3(0.85, 0.92, 1.0) * smoothstep(0.14, 0.0, d) * twinkle * smoothstep(0.05, 0.35, rd.y);
        }
    }

    // Retro segmented sun on horizon (-Z direction)
    vec3 sunDir = normalize(vec3(0.0, 0.14, -1.0));
    float sunDist = length(rd - sunDir);
    if (sunDist < 0.22) {
        float sunGrad = clamp((rd.y - (sunDir.y - 0.22)) / 0.44, 0.0, 1.0);
        vec3 sunCol = mix(vec3(1.0, 0.15, 0.45), vec3(1.0, 0.85, 0.20), sunGrad);
        float stripe = sin(rd.y * 190.0);
        float cut = smoothstep(-0.2, 0.2, stripe + sunGrad * 0.85);
        float edge = smoothstep(0.22, 0.205, sunDist);
        col = mix(col, sunCol * 2.2, edge * cut);
    }
    col += vec3(1.0, 0.25, 0.55) * exp(-6.5 * sunDist) * 0.65;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

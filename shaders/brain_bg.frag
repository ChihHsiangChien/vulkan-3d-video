#version 450

layout(location = 0) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
    vec4 sigPosGlow;
} pc;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = fragUV;
    float phase = pc.camPosPhase.w;

    // Base intracerebral tissue / cerebrospinal fluid gradient (warm deep plum-slate to cool deep indigo-teal)
    vec3 topCol = vec3(0.022, 0.030, 0.064);
    vec3 midCol = vec3(0.034, 0.024, 0.052);
    vec3 botCol = vec3(0.016, 0.018, 0.040);
    vec3 col = mix(topCol, midCol, smoothstep(0.0, 0.55, uv.y));
    col = mix(col, botCol, smoothstep(0.45, 1.0, uv.y));

    // Soft out-of-focus neuropil & microvascular tissue clouds (seamless integer phase multipliers)
    vec2 p = uv * 2.0 - 1.0;
    p.x *= 1.7777;

    float n1 = sin(p.x * 2.3 + phase * 1.0 + cos(p.y * 1.9 - phase * 1.0)) * 0.5 + 0.5;
    float n2 = cos(p.y * 3.1 - phase * 2.0 + sin(p.x * 2.7 + phase * 1.0)) * 0.5 + 0.5;
    float n3 = sin((p.x + p.y) * 4.2 + phase * 2.0) * cos((p.x - p.y) * 3.7 - phase * 1.0) * 0.5 + 0.5;

    // Subtle warm vascular / cortical parenchyma glow + cool cerebrospinal depth
    vec3 vascularHaze = vec3(0.058, 0.018, 0.030);
    vec3 csfHaze      = vec3(0.012, 0.036, 0.065);
    col += vascularHaze * pow(n1 * n2, 1.4) * 0.65;
    col += csfHaze * pow(n2 * n3, 1.6) * 0.55;

    // Subtle distant synaptic ambience near center of view
    float centerDist = length(p * vec2(0.7, 1.0));
    col += vec3(0.018, 0.028, 0.048) * exp(-centerDist * centerDist * 0.9);

    // Intravital microscopy lens vignette
    float vig = 0.76 + 0.24 * pow(16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y), 0.28);
    col *= vig;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

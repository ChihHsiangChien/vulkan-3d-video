#version 450

layout(location = 0) in vec4 inPosSize; // xyz = basePos, w = size
layout(location = 1) in vec4 inColSeed; // rgb = color, w = seed

layout(push_constant) uniform Push {
    mat4 viewProj;
    mat4 model;
    vec4 params0; // x = time
    vec4 params1;
} pc;

layout(location = 0) out vec3 outColor;

void main() {
    float phase = pc.params0.x; // 0..2*PI for seamless loop
    float u = phase / 6.28318530718;
    float s = inColSeed.w;
    vec3 p = inPosSize.xyz;
    p.x += sin(phase * 2.0 + s * 20.0) * 0.35;
    float wraps = floor(1.0 + s * 2.0); // integer wraps per loop
    p.y = mod(p.y + 6.0 + u * 12.0 * wraps, 12.0) - 6.0;
    p.z += cos(phase * 2.0 + s * 17.0) * 0.35;

    gl_Position = pc.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.5);
    gl_PointSize = clamp(inPosSize.w * 28.0 / dist, 1.5, 11.0);

    float twinkle = 0.55 + 0.45 * sin(phase * 4.0 + s * 40.0);
    outColor = inColSeed.rgb * twinkle;
}

#version 450

layout(location = 0) in vec4 inPosSize;
layout(location = 1) in vec4 inColSeed;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 outColor;

void main() {
    float phase = pc.camPosPhase.w;
    float u = phase / 6.28318530718;
    float s = inColSeed.w;

    vec3 p = inPosSize.xyz;
    p.x += sin(phase * 2.0 + s * 20.0) * 0.25;
    float wraps = floor(1.0 + s * 2.0);
    p.y = mod(p.y + u * 6.0 * wraps, 6.0);
    p.z += cos(phase * 2.0 + s * 17.0) * 0.25;

    gl_Position = pc.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.4);
    gl_PointSize = clamp(inPosSize.w * 24.0 / dist, 1.5, 11.0);

    float twinkle = 0.6 + 0.4 * sin(phase * 4.0 + s * 35.0);
    outColor = inColSeed.rgb * twinkle;
}

#version 450

layout(location = 0) in vec4 inPosLife;
layout(location = 1) in vec4 inVelSize;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 timeDtCount;
} pc;

layout(location = 0) out vec3 outColor;

void main() {
    gl_Position = pc.viewProj * vec4(inPosLife.xyz, 1.0);
    float dist = max(gl_Position.w, 0.5);
    gl_PointSize = clamp(inVelSize.w * 26.0 / dist, 1.5, 14.0);

    float speed = length(inVelSize.xyz);
    float seed = inPosLife.w;
    vec3 coreCol = vec3(1.0, 0.78, 0.35);
    vec3 armCol1 = vec3(0.18, 0.75, 1.00);
    vec3 armCol2 = vec3(0.95, 0.25, 0.85);
    vec3 armCol = mix(armCol1, armCol2, seed);
    outColor = mix(armCol, coreCol, clamp(1.0 - length(inPosLife.xz) * 0.16, 0.0, 1.0)) * (0.65 + 0.35 * clamp(speed * 0.4, 0.0, 1.0));
}

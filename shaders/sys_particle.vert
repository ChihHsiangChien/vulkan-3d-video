#version 450

layout(location = 0) in vec4 inPosSize;  // xyz = worldPos, w = size
layout(location = 1) in vec4 inColAlpha; // rgb = color, a = alpha

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;
    vec4 envParams; // z = fadeAlpha, w = fogDensity
    vec4 pulseParams;
} pc;

layout(location = 0) out vec4 fragColor;

void main() {
    gl_Position = pc.viewProj * vec4(inPosSize.xyz, 1.0);
    float dist = max(gl_Position.w, 0.25);
    gl_PointSize = clamp(inPosSize.w * 26.0 / dist, 1.2, 14.0);

    float fogFade = exp(-pc.envParams.w * 0.85 * dist * dist);
    fragColor = vec4(inColAlpha.rgb * pc.envParams.z, inColAlpha.a * fogFade * pc.envParams.z);
}

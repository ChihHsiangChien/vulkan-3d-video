#version 450

layout(location = 0) in vec4 inPosSize; // xyz = basePos, w = size
layout(location = 1) in vec4 inColSeed; // rgb = color, w = seed

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 outColor;

vec3 vesselCenter(float z) {
    float a = z * (6.28318530718 / 42.0);
    return vec3(
        2.60 * sin(a) + 1.15 * sin(2.0 * a + 0.7),
        1.65 * cos(a) + 0.85 * sin(3.0 * a - 0.4),
        z
    );
}

void main() {
    float phase = pc.camPosPhase.w;
    float u = phase / 6.28318530718;
    float s = inColSeed.w;

    // Wrap Z seamlessly over period L = 42.0
    float L = 42.0;
    float zRel = mod(inPosSize.z - u * L * floor(1.0 + s * 2.0) + L * 2.0, L * 2.0) - L * 1.5;
    float worldZ = pc.camPosPhase.z + zRel;
    vec3 center = vesselCenter(worldZ);
    vec3 p = vec3(center.x + inPosSize.x, center.y + inPosSize.y, worldZ);

    gl_Position = pc.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.4);
    gl_PointSize = clamp(inPosSize.w * 20.0 / dist, 1.2, 9.0);

    float fade = exp(-0.005 * dist * dist);
    outColor = inColSeed.rgb * fade;
}

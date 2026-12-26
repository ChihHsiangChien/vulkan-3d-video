#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV; // x = branchSeed, y = pathDist (0..1+)

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;

void main() {
    float phase = pc.camPosPhase.w;
    // Gentle organic breathing sway of the subterranean web
    vec3 p = inPos;
    p.y += sin(phase * 2.0 + inPos.x * 0.9 + inPos.z * 0.7) * 0.035;

    fragWorldPos = p;
    fragNormal = normalize(inNormal);
    fragUV = inUV;
    gl_Position = pc.viewProj * vec4(p, 1.0);
}

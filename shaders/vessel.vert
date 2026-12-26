#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;

void main() {
    vec3 p = vec3(inPos.x, inPos.y, inPos.z + pc.camPosPhase.w);
    fragWorldPos = p;
    fragNormal = normalize(inNormal);
    fragUV = inUV;
    gl_Position = pc.viewProj * vec4(p, 1.0);
}

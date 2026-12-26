#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inMeta; // x = u, y = v, z = matType (0=leaflet, 1=chorda, 2=papillary/trabecula), w = localOxy

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;
    vec4 envParams;
    vec4 pulseParams;
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragMeta;

void main() {
    fragWorldPos = inPos;
    fragNormal = normalize(inNormal);
    fragMeta = inMeta;
    gl_Position = pc.viewProj * vec4(inPos, 1.0);
}

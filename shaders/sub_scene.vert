#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorTag;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 tintTag;
} pc;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosPhase;
    vec4 spotPos;
    vec4 spotDirCos;
    vec4 spotColorGain;
} ubo;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragColorTag;
layout(location = 3) out vec4 fragLightSpacePos;

void main() {
    float phase = ubo.camPosPhase.w;
    vec3 p = inPos;
    float tag = (pc.tintTag.w >= 0.0) ? pc.tintTag.w : inColorTag.a;

    if (tag > 1.5 && tag < 2.5) {
        float h = clamp(p.y * 0.8, 0.0, 1.5);
        p.x += sin(phase * 2.0 + p.z * 1.5 + p.y * 2.0) * 0.08 * h;
        p.z += cos(phase * 2.0 + p.x * 1.4 + p.y * 1.8) * 0.08 * h;
    } else if (tag > 2.5) {
        p.x += sin(phase * 12.0 + p.z * 6.5) * 0.06 * smoothstep(-0.1, 0.35, -p.z);
    }

    vec4 worldPos = pc.model * vec4(p, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(transpose(inverse(pc.model))) * inNormal);
    fragColorTag = vec4((pc.tintTag.w >= 0.0) ? pc.tintTag.rgb : inColorTag.rgb, tag);
    fragLightSpacePos = ubo.lightViewProj * worldPos;
    gl_Position = ubo.viewProj * worldPos;
}

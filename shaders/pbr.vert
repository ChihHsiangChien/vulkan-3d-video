#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColorMetallic;  // rgb = albedo, a = metallic
    vec4 roughnessEmissive;  // r = roughness, gba = emissive
} pc;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosTime;         // xyz = camPos, w = time
    vec4 dirLightDir;        // xyz = normalized dir toward light, w = intensity
    vec4 dirLightColor;      // rgb = color
    vec4 pointLightPos[3];   // xyz = pos, w = radius
    vec4 pointLightColor[3]; // rgb = color, w = intensity
} ubo;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragLightSpacePos;

void main() {
    vec4 worldPos = pc.model * vec4(inPos, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(transpose(inverse(pc.model))) * inNormal);
    fragLightSpacePos = ubo.lightViewProj * worldPos;
    gl_Position = ubo.viewProj * worldPos;
}

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorTag; // rgb = color, a = tag (0=rock, 1=vent, 2=tubeworm_plume, 3=fish)

layout(push_constant) uniform Push {
    mat4 model;
    vec4 tintTag; // w = tag override (<0 use vertex tag)
} pc;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosPhase;    // xyz = camPos, w = phase
    vec4 spotPos;        // xyz = spotlight origin
    vec4 spotDirCos;     // xyz = spotlight dir, w = cosOuter
    vec4 spotColorGain;  // rgb = color, w = intensity
} ubo;

void main() {
    float phase = ubo.camPosPhase.w;
    vec3 p = inPos;
    float tag = (pc.tintTag.w >= 0.0) ? pc.tintTag.w : inColorTag.a;

    if (tag > 1.5 && tag < 2.5) {
        // Swaying tube worms / deep-sea anemones
        float h = clamp(p.y * 0.8, 0.0, 1.5);
        p.x += sin(phase * 2.0 + p.z * 1.5 + p.y * 2.0) * 0.08 * h;
        p.z += cos(phase * 2.0 + p.x * 1.4 + p.y * 1.8) * 0.08 * h;
    } else if (tag > 2.5) {
        // Swimming fish tail wiggle along local Z
        p.x += sin(phase * 12.0 + p.z * 6.5) * 0.06 * smoothstep(-0.1, 0.35, -p.z);
    }

    gl_Position = ubo.lightViewProj * pc.model * vec4(p, 1.0);
}

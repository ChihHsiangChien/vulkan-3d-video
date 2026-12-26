#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorTag; // rgb = baseColor, a = type (0 = seabed, 1 = coral, 2 = swaying polyp/anemone)

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragColorTag;

void main() {
    float phase = pc.camPosPhase.w;
    vec3 p = inPos;

    if (inColorTag.a > 1.5) {
        // Swaying sea anemone / coral polyps in underwater current (integer phase = 2.0)
        float h = clamp(p.y * 0.6, 0.0, 1.5);
        p.x += sin(phase * 2.0 + p.z * 1.4 + p.y * 2.2) * 0.14 * h;
        p.z += cos(phase * 2.0 + p.x * 1.3 + p.y * 2.0) * 0.12 * h;
    }

    fragWorldPos = p;
    fragNormal = normalize(inNormal);
    fragColorTag = inColorTag;
    gl_Position = pc.viewProj * vec4(p, 1.0);
}

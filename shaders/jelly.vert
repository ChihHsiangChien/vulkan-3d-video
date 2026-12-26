#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV; // u = radial/angle, v = 0 (apex/root) to 1 (rim/tip)

layout(push_constant) uniform Push {
    mat4 viewProj;
    mat4 model;
    vec4 params0; // x = time, y = pulsePhase, z = partType (0=bell, 1=core, 2=tentacle), w = camPosX
    vec4 params1; // xyz = camPos, w = unused
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;

void main() {
    float t = pc.params0.x;
    float pulse = pc.params0.y;
    float partType = pc.params0.z;

    vec3 pos = inPos;
    vec3 nrm = inNormal;

    if (partType < 0.5) {
        // Bell organic contraction & umbrella ripple
        float r = inUV.y; // 0 at top apex, 1 at skirt rim
        float wave = sin(pulse - r * 2.2);
        float radialScale = 1.0 + 0.16 * wave * smoothstep(0.05, 1.0, r);
        float yOffset = -0.14 * cos(pulse - r * 1.6) * r;
        float lobe = 1.0 + 0.045 * sin(inUV.x * 16.0 * 6.2831853) * smoothstep(0.35, 1.0, r);

        pos.xz *= radialScale * lobe;
        pos.y += yOffset;
        nrm = normalize(vec3(nrm.x / max(radialScale, 0.2), nrm.y, nrm.z / max(radialScale, 0.2)));
    } else if (partType > 1.5) {
        // Tentacles & oral arms: fluid drag wave traveling from root (v=0) to tip (v=1)
        float v = inUV.y;
        float id = inUV.x * 24.0;
        float lag = pulse - v * 3.8;
        float swayX = sin(lag + id * 0.7) * (0.08 + 0.42 * v * v);
        float swayZ = cos(lag * 0.85 + id * 1.3) * (0.08 + 0.42 * v * v);
        // Subtle inward contraction near root when bell contracts
        float rootPull = 1.0 + 0.12 * sin(pulse) * (1.0 - v);
        pos.xz = pos.xz * rootPull + vec2(swayX, swayZ);
    }

    vec4 worldPos = pc.model * vec4(pos, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(transpose(inverse(pc.model))) * nrm);
    fragUV = inUV;
    gl_Position = pc.viewProj * worldPos;
}

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inMeta; // x = firePhase (-1 = resting), y = normDist (0..1), z = partType (0=soma,1=dendrite,2=axon/node,3=myelin,4=bouton), w = seed

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
    vec4 sigPosGlow;  // xyz = active signal pos, w = glow
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragMeta;

void main() {
    float phase = pc.camPosPhase.w;
    vec3 p = inPos;
    // Gentle physiological suspension micro-drift (no unrealistic macroscopic membrane ballooning)
    p.y += sin(phase * 6.0 + inPos.x * 0.8 + inPos.z * 0.8) * 0.016;

    fragWorldPos = p;
    fragNormal = normalize(inNormal);
    fragMeta = inMeta;
    gl_Position = pc.viewProj * vec4(p, 1.0);
}

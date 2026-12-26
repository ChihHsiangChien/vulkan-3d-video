#version 450

layout(location = 0) in vec4 inPosA;    // xyz = startPos, w = size
layout(location = 1) in vec4 inPosB;    // xyz = endPos (or cleft vector), w = firePhase (-1 = ambient)
layout(location = 2) in vec4 inColMode; // rgb = color, w = mode (0=ambient, 1=dendrite EPSP, 2=axon AP, -1=synaptic cleft burst)

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
    vec4 sigPosGlow;
} pc;

layout(location = 0) out vec3 outColor;

void main() {
    float phase = pc.camPosPhase.w;
    float u = phase / 6.28318530718;
    float firePhase = inPosB.w;
    float mode = inColMode.w;

    vec3 p = inPosA.xyz;
    float boost = 0.0;

    if (mode > 1.5) {
        // 2: Axon saltatory action potential particle (fires strictly during dt in [0.07, 0.16])
        float dt = fract(u - firePhase);
        if (dt >= 0.065 && dt <= 0.165) {
            float s = clamp((dt - 0.07) / 0.09, 0.0, 1.0);
            p = mix(inPosA.xyz, inPosB.xyz, s);
            p.y += sin(phase * 6.0 + p.x * 0.8 + p.z * 0.8) * 0.016;
            boost = 1.25 * sin(s * 3.14159265);
        }
    } else if (mode > 0.5) {
        // 1: Dendrite centripetal EPSP particle (inPosA=synapse -> inPosB=soma, dt in [0.00, 0.05])
        float dt = fract(u - firePhase);
        if (dt >= 0.0 && dt <= 0.055) {
            float s = clamp(dt / 0.05, 0.0, 1.0);
            p = mix(inPosA.xyz, inPosB.xyz, s);
            p.y += sin(phase * 6.0 + p.x * 0.8 + p.z * 0.8) * 0.016;
            boost = 0.95 * sin(s * 3.14159265);
        }
    } else if (mode < -0.5) {
        // -1: Synaptic cleft neurotransmitter burst (fires strictly during synaptic delay dt in [0.155, 0.20])
        float dt = fract(u - firePhase);
        if (dt >= 0.155 && dt <= 0.20) {
            float b = clamp((dt - 0.155) / 0.045, 0.0, 1.0);
            p = inPosA.xyz + inPosB.xyz * b;
            p.y += sin(phase * 6.0 + p.x * 0.8 + p.z * 0.8) * 0.016;
            boost = sin(b * 3.14159265) * 1.95;
        }
    } else {
        // 0: Subtle ambient extracellular cerebrospinal fluid particle
        float t0 = firePhase;
        p = inPosA.xyz;
        p.x += sin(phase * 3.0 + t0 * 23.0) * inPosB.x;
        p.y += cos(phase * 6.0 + t0 * 17.0) * inPosB.y;
        p.z += sin(phase * 3.0 + t0 * 29.0) * inPosB.z;
        boost = 0.25 + 0.18 * sin(phase * 6.0 + t0 * 37.0);
    }

    gl_Position = pc.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.4);
    gl_PointSize = boost > 0.01 ? clamp(inPosA.w * 22.0 / dist, 1.2, 11.0) : 0.0;

    float fade = exp(-0.0068 * dist * dist);
    outColor = inColMode.rgb * boost * fade;
}

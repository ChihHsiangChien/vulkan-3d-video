#version 450

layout(location = 0) in vec4 inPosA;    // xyz = startPos (or basePos for ambient), w = size
layout(location = 1) in vec4 inPosB;    // xyz = endPos (or swayAmp for ambient), w = t0 (0..1)
layout(location = 2) in vec4 inColMode; // rgb = color, w = speedInt (0 = ambient spore, >=1 = nutrient packet)

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec3 outColor;

void main() {
    float phase = pc.camPosPhase.w;
    float u = phase / 6.28318530718;
    float t0 = inPosB.w;
    float speedInt = inColMode.w;

    vec3 p;
    float boost = 1.0;
    if (speedInt > 0.5) {
        // Nutrient packet riding along a 3D hypha segment
        float s = fract(t0 + u * speedInt);
        p = mix(inPosA.xyz, inPosB.xyz, s);
        p.y += sin(phase * 2.0 + p.x * 0.9 + p.z * 0.7) * 0.035;
        boost = 1.2 + 0.5 * sin(s * 3.14159265);
    } else {
        // Ambient subterranean spore drifting in a closed 3D loop
        p = inPosA.xyz;
        p.x += sin(phase * 1.0 + t0 * 25.0) * inPosB.x;
        p.y += cos(phase * 2.0 + t0 * 19.0) * inPosB.y;
        p.z += sin(phase * 1.0 + t0 * 31.0) * inPosB.z;
        boost = 0.65 + 0.35 * sin(phase * 3.0 + t0 * 40.0);
    }

    gl_Position = pc.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.4);
    gl_PointSize = clamp(inPosA.w * 26.0 / dist, 1.5, 13.0);

    float fade = exp(-0.0075 * dist * dist);
    outColor = inColMode.rgb * boost * fade;
}

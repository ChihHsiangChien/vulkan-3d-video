#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;

layout(push_constant) uniform Push {
    mat4 viewProj;
    mat4 model;
    vec4 params0; // x = time, y = pulsePhase, z = partType (0=bell, 1=core, 2=tentacle), w = unused
    vec4 params1; // xyz = camPos, w = unused
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(pc.params1.xyz - fragWorldPos);

    float t = pc.params0.x;
    float pulse = pc.params0.y;
    float partType = pc.params0.z;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.4);
    float topLight = max(dot(N, normalize(vec3(0.15, 1.0, 0.2))), 0.0);

    vec3 col = vec3(0.0);
    float alpha = 1.0;

    if (partType < 0.5) {
        // Translucent Bioluminescent Bell
        float r = fragUV.y;
        float angle = fragUV.x * 6.2831853;

        // 16 glowing radial canals + bioluminescent pulse wave
        float canal = pow(max(cos(angle * 16.0), 0.0), 10.0) * smoothstep(0.05, 0.85, r);
        float bioWave = 0.5 + 0.5 * sin(pulse - r * 5.0);
        float rimGlow = smoothstep(0.68, 1.0, r);

        vec3 bodyCol = mix(vec3(0.04, 0.32, 0.72), vec3(0.12, 0.78, 1.0), fresnel);
        vec3 bioCol = mix(vec3(0.0, 1.0, 0.88), vec3(0.95, 0.22, 0.92), bioWave * 0.65 + rimGlow * 0.35);

        col = bodyCol * (0.35 + 0.85 * topLight + 1.4 * fresnel);
        col += bioCol * (canal * 1.45 + rimGlow * 1.35 + fresnel * 0.65);
        alpha = clamp(0.18 + 0.62 * fresnel + 0.35 * canal + 0.35 * rimGlow, 0.0, 0.92);
    } else if (partType < 1.5) {
        // Glowing Inner Bioluminescent Organ Core
        float glowPulse = 0.75 + 0.25 * sin(pulse);
        vec3 coreCol = mix(vec3(1.0, 0.28, 0.78), vec3(0.25, 0.95, 1.0), fresnel);
        col = coreCol * (1.4 + 1.6 * fresnel) * glowPulse;
        alpha = 0.95;
    } else {
        // Flowing Tentacles & Frilly Oral Arms
        float v = fragUV.y;
        float energy = 0.5 + 0.5 * sin(pulse * 1.5 - v * 8.0 + fragUV.x * 12.0);
        vec3 rootCol = vec3(0.95, 0.25, 0.88);
        vec3 tipCol = vec3(0.08, 0.92, 1.0);
        vec3 tentCol = mix(rootCol, tipCol, v);
        col = tentCol * (0.75 + 1.4 * fresnel + 0.75 * energy);
        alpha = clamp((1.0 - v * 0.55) * (0.55 + 0.45 * fresnel), 0.15, 0.95);
    }

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, alpha);
}

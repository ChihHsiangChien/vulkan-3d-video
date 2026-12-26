#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragColorTag;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase; // xyz = camPos, w = phase (0..2*PI)
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 camPos = pc.camPosPhase.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    float phase = pc.camPosPhase.w;
    // Day -> Night -> Day smooth cycle: 0 = bright day, 1 = bioluminescent night
    float night = 0.5 - 0.5 * cos(phase);
    float day = 1.0 - night;

    // Overhead sunlight + underwater caustics during day
    vec3 sunDir = normalize(vec3(0.25, 1.0, 0.2));
    float diff = max(dot(N, sunDir), 0.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);

    float caustic = pow(max(sin(fragWorldPos.x * 2.2 + phase * 2.0) * cos(fragWorldPos.z * 2.2 - phase * 2.0), 0.0), 3.0);
    vec3 dayLight = vec3(0.22, 0.72, 0.88) * (0.35 + 0.85 * diff + 0.45 * caustic * max(N.y, 0.0));
    vec3 nightAmbient = vec3(0.02, 0.05, 0.12) * (0.4 + 0.6 * diff);

    vec3 baseCol = fragColorTag.rgb;
    vec3 col = baseCol * mix(dayLight, nightAmbient, night);

    // Biofluorescence (GFP green / cyan / magenta) glowing vividly at night
    if (fragColorTag.a > 0.5) {
        float bioWave = 0.75 + 0.25 * sin(phase * 3.0 + fragWorldPos.x * 0.9 + fragWorldPos.z * 0.9);
        vec3 gfpGlow = baseCol * (1.1 + 1.6 * fresnel) * bioWave;
        col += gfpGlow * night * 1.45;
        col += baseCol * fresnel * day * 0.25;
    }

    // Underwater depth fog (turquoise day <-> abyssal navy night)
    float fog = 1.0 - exp(-0.0095 * dist * dist);
    vec3 dayFog = vec3(0.03, 0.26, 0.38);
    vec3 nightFog = vec3(0.006, 0.014, 0.042);
    vec3 fogCol = mix(dayFog, nightFog, night);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

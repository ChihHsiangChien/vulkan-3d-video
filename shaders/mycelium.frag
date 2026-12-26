#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV; // x = branchSeed, y = pathDist

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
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
    float seed = fragUV.x;
    float pathD = fragUV.y;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);
    float topLight = max(dot(N, normalize(vec3(0.1, 1.0, 0.2))), 0.0);

    // Traveling nutrient pulses along the hyphae (integer phase multiplier = 3.0)
    float wave1 = sin(pathD * 10.0 - phase * 3.0 + seed * 6.2831853);
    float pulse = pow(max(wave1 * 0.5 + 0.5, 0.0), 7.0);

    float wave2 = sin(pathD * 6.0 + phase * 2.0 + seed * 12.566);
    float pulse2 = pow(max(wave2 * 0.5 + 0.5, 0.0), 9.0);

    // Organic fungal chitin surface: warm earthy ivory-amber + bioluminescent cyan/gold nutrient veins
    vec3 baseHypha = mix(vec3(0.14, 0.10, 0.07), vec3(0.32, 0.24, 0.16), topLight * 0.7 + 0.3);
    vec3 nutrientGold = vec3(1.0, 0.68, 0.18);
    vec3 nutrientCyan = vec3(0.12, 0.95, 0.82);

    vec3 col = baseHypha * (0.45 + 0.75 * topLight) + vec3(0.28, 0.52, 0.45) * fresnel * 0.75;
    col += nutrientGold * pulse * 2.1;
    col += nutrientCyan * pulse2 * 1.6;

    // Subterranean soil depth fog
    float fog = 1.0 - exp(-0.0085 * dist * dist);
    vec3 fogCol = vec3(0.010, 0.015, 0.020);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

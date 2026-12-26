#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    // Endothelial cell organic ridges
    float u = fragUV.x * 6.2831853;
    float v = fragUV.y * 6.2831853;
    float ridge = sin(u * 8.0 + sin(v * 3.0) * 1.2) * cos(v * 14.0 + cos(u * 4.0) * 0.8);
    vec3 N = normalize(fragNormal + vec3(0.08 * ridge, 0.08 * cos(v * 10.0), 0.05 * sin(u * 8.0)));
    if (!gl_FrontFacing) N = -N;

    vec3 camPos = pc.camPosPhase.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    // Dual endoscopic lighting: camera headlamp + warm back-scattered glow
    float diff = max(dot(N, V), 0.0);
    vec3 H = normalize(V + normalize(vec3(0.2, 0.3, 0.5)));
    float spec = pow(max(dot(N, V), 0.0), 36.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);

    vec3 baseCol = mix(vec3(0.28, 0.015, 0.025), vec3(0.55, 0.045, 0.065), 0.5 + 0.5 * ridge);
    vec3 sssCol = vec3(0.95, 0.16, 0.12); // Warm subsurface blood-wall glow

    vec3 col = baseCol * (0.28 + 0.95 * diff) + sssCol * (0.35 * fresnel + 0.18 * (1.0 - diff));
    col += vec3(1.0, 0.65, 0.60) * spec * 0.45;

    // Warm crimson plasma depth fog
    float fog = 1.0 - exp(-0.0065 * dist * dist);
    vec3 fogCol = vec3(0.11, 0.008, 0.014);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

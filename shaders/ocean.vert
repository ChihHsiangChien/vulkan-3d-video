#version 450

layout(location = 0) in vec2 inXZ;
layout(location = 1) in vec2 inGridUV;

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosTime; // xyz = camPos, w = time
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragGridUV;

float waveHeight(vec2 p, float t) {
    // Calm central channel + dramatic mountain ridges on sides
    float canyon = smoothstep(2.2, 11.0, abs(p.x));
    float ridge = (
        sin(p.x * 0.42 + p.y * 0.18) * 1.6 +
        cos(p.x * 0.85 - p.y * 0.33) * 0.85 +
        sin(p.x * 1.7 + p.y * 0.9) * 0.35
    ) * canyon * 1.65;

    // Animated ocean swells in the center
    float swell = (
        sin(p.y * 0.9 - t * 2.8 + sin(p.x * 0.4)) * 0.22 +
        cos(p.x * 1.1 + p.y * 0.6 - t * 2.1) * 0.14
    ) * (1.0 - canyon * 0.6);

    return ridge + swell;
}

void main() {
    float t = pc.camPosTime.w;
    // Scroll world Z continuously for endless flight
    vec2 worldXZ = vec2(inXZ.x, inXZ.y - t * 8.0);
    float h = waveHeight(worldXZ, t);

    float eps = 0.08;
    float hx = waveHeight(worldXZ + vec2(eps, 0.0), t);
    float hz = waveHeight(worldXZ + vec2(0.0, eps), t);
    vec3 N = normalize(vec3(h - hx, eps, h - hz));

    // Keep mesh centered around camera Z in world space
    vec3 worldPos = vec3(inXZ.x, h, inXZ.y);
    fragWorldPos = worldPos;
    fragNormal = N;
    fragGridUV = vec2(worldXZ.x, worldXZ.y);

    gl_Position = pc.viewProj * vec4(worldPos, 1.0);
}

#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec4 inCenterMask; // xyz = centerline pos, w = radialAnimMask (0..1)
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec4 inMeta;       // x = u, y = arcS, z = zoneParam, w = localOxy

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;   // xyz = camPos, w = timeSec
    vec4 envParams;    // x = oxyEnv, y = lvSystole, z = fadeAlpha, w = fogDensity
    vec4 pulseParams;  // x = beatPhase, y = raSystole, z = sAortaStart, w = capGlow
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragMeta;

void main() {
    vec3 center = inCenterMask.xyz;
    float mask = inCenterMask.w;
    float zone = inMeta.z;
    vec3 rad = inPos - center;

    float scale = 1.0;
    if (zone < 1.0) {
        // Left Ventricle vigorous systolic contraction
        scale = 1.0 - 0.32 * pc.envParams.y * mask;
    } else if (zone < 2.0) {
        // Traveling arterial systolic pressure wave (Windkessel compliance)
        float wavePhase = pc.pulseParams.x - (inMeta.y - pc.pulseParams.z) * 0.011;
        float surge = pow(max(0.0, sin(wavePhase * 6.2831853)), 4.0);
        scale = 1.0 + 0.075 * surge * mask;
    } else if (zone >= 4.0 && zone < 5.0) {
        // Right Atrium gentle atrial kick contraction
        scale = 1.0 - 0.16 * pc.pulseParams.y * mask;
    } else if (zone >= 5.0) {
        // Right Ventricle diastolic filling expansion
        scale = 1.0 + 0.08 * pc.pulseParams.y * mask;
    }

    vec3 worldPos = center + rad * scale;
    fragWorldPos = worldPos;
    fragNormal = normalize(inNormal);
    fragMeta = inMeta;
    gl_Position = pc.viewProj * vec4(worldPos, 1.0);
}

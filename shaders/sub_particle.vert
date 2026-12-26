#version 450

layout(location = 0) in vec4 inPosSize; // xyz = basePos, w = size
layout(location = 1) in vec4 inColMode; // rgb = color, w = mode (0=marine snow, 1=vent plume/ember)

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosPhase;
    vec4 spotPos;
    vec4 spotDirCos;
    vec4 spotColorGain;
} ubo;

layout(location = 0) out vec3 outColor;

void main() {
    float phase = ubo.camPosPhase.w;
    float u = phase / 6.28318530718;
    vec3 p = inPosSize.xyz;

    if (inColMode.w > 0.5) {
        // Rising hydrothermal vent plume & glowing mineral particles
        float rise = fract(inColMode.w - 1.0 + u * 2.0);
        p.y += rise * 4.5;
        p.x += sin(phase * 2.0 + rise * 8.0 + p.z * 3.0) * (0.12 + 0.35 * rise);
        p.z += cos(phase * 2.0 + rise * 7.0 + p.x * 3.0) * (0.12 + 0.35 * rise);
    } else {
        // Suspended marine snow drifting gently and tiling with camera Z (PERIOD_L = 36.0)
        float L = 36.0;
        float zRel = mod(p.z - ubo.camPosPhase.z + L, L) - L;
        p.z = ubo.camPosPhase.z + zRel;
        p.x += sin(phase + p.z * 0.8) * 0.22;
        p.y += cos(phase * 2.0 + p.x * 1.1) * 0.16;
    }

    // Illuminate marine snow inside the submarine spotlight cone!
    vec3 toP = p - ubo.spotPos.xyz;
    float d = length(toP);
    float cone = smoothstep(ubo.spotDirCos.w, ubo.spotDirCos.w + 0.12, dot(toP / max(d, 0.001), normalize(ubo.spotDirCos.xyz)));
    float spotLit = cone / (1.0 + 0.03 * d * d);

    gl_Position = ubo.viewProj * vec4(p, 1.0);
    float dist = max(gl_Position.w, 0.4);
    gl_PointSize = clamp(inPosSize.w * 24.0 / dist, 1.2, 11.0);

    vec3 baseCol = inColMode.rgb * (0.18 + 2.2 * spotLit);
    if (inColMode.w > 0.5) baseCol += inColMode.rgb * 0.9;
    float fade = exp(-0.0045 * dist * dist);
    outColor = baseCol * fade;
}

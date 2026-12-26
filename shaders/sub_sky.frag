#version 450

layout(location = 0) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosPhase;
    vec4 spotPos;
    vec4 spotDirCos;
    vec4 spotColorGain;
} ubo;

layout(push_constant) uniform Push {
    mat4 invViewProj;
    vec4 tintTag;
} pc;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec4 ndc = vec4(fragUV * 2.0 - 1.0, 1.0, 1.0);
    vec4 worldFar = pc.invViewProj * ndc;
    vec3 camPos = ubo.camPosPhase.xyz;
    vec3 rd = normalize(worldFar.xyz / worldFar.w - camPos);

    // Rich abyssal ocean backdrop (lighter blue-teal above, deeper navy below)
    float up = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 col = mix(vec3(0.012, 0.038, 0.075), vec3(0.035, 0.105, 0.185), up);

    // Volumetric submarine spotlight beam through open water
    vec3 spotDir = normalize(ubo.spotDirCos.xyz);
    float accum = 0.0;
    const int STEPS = 18;
    float stepLen = 22.0 / float(STEPS);
    for (int i = 0; i < STEPS; ++i) {
        float t = (float(i) + 0.5) * stepLen;
        vec3 p = camPos + rd * t;
        vec3 toP = p - ubo.spotPos.xyz;
        float d = length(toP);
        float c = dot(toP / max(d, 0.0001), spotDir);
        float cone = smoothstep(ubo.spotDirCos.w, ubo.spotDirCos.w + 0.14, c);
        float atten = 1.0 / (1.0 + 0.035 * d + 0.010 * d * d);
        accum += cone * atten * stepLen;
    }
    col += ubo.spotColorGain.rgb * accum * 0.055;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

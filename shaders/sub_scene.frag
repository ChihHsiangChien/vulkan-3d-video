#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragColorTag;
layout(location = 3) in vec4 fragLightSpacePos;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosPhase;
    vec4 spotPos;
    vec4 spotDirCos;
    vec4 spotColorGain;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D shadowMap;

layout(location = 0) out vec4 outColor;

float computeShadow(vec4 lightSpacePos, vec3 N, vec3 L) {
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    vec2 uv = projCoords.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || projCoords.z > 1.0) return 0.0;
    float bias = max(0.0022 * (1.0 - dot(N, L)), 0.0006);
    float currentDepth = projCoords.z - bias;
    float shadow = 0.0;
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float pcfDepth = texture(shadowMap, uv + vec2(x, y) * texelSize).r;
            shadow += currentDepth > pcfDepth ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}

float volumetricSpotlight(vec3 ro, vec3 rd, float maxT, vec3 spotPos, vec3 spotDir, float cosOuter) {
    float accum = 0.0;
    const int STEPS = 16;
    float stepLen = min(maxT, 20.0) / float(STEPS);
    for (int i = 0; i < STEPS; ++i) {
        float t = (float(i) + 0.5) * stepLen;
        vec3 p = ro + rd * t;
        vec3 toP = p - spotPos;
        float d = length(toP);
        vec3 dir = toP / max(d, 0.0001);
        float c = dot(dir, spotDir);
        float cone = smoothstep(cosOuter, cosOuter + 0.14, c);
        float atten = 1.0 / (1.0 + 0.035 * d + 0.010 * d * d);
        accum += cone * atten * stepLen;
    }
    return accum * 0.055;
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 camPos = ubo.camPosPhase.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float camDist = length(toCam);
    vec3 V = toCam / max(camDist, 0.0001);

    // 1. Deep-Ocean Ambient Fill + Procedural Basalt Rock Texture
    vec3 baseCol = fragColorTag.rgb;
    float tag = fragColorTag.a;
    if (tag < 0.5) {
        float n1 = sin(fragWorldPos.x * 3.1 + cos(fragWorldPos.z * 2.7)) * cos(fragWorldPos.z * 3.4 - sin(fragWorldPos.x * 2.3));
        float n2 = sin(fragWorldPos.x * 9.5 + fragWorldPos.z * 8.7) * 0.5;
        baseCol *= (0.75 + 0.35 * n1 + 0.12 * n2);
        N = normalize(N + vec3(0.12 * n1, 0.0, 0.12 * n2));
    }
    vec3 ambientFill = baseCol * mix(vec3(0.035, 0.085, 0.145), vec3(0.06, 0.14, 0.24), N.y * 0.5 + 0.5);

    // 2. Submarine Spotlight Illumination + Soft Shadow
    vec3 toSpot = ubo.spotPos.xyz - fragWorldPos;
    float spotDist = length(toSpot);
    vec3 L = toSpot / max(spotDist, 0.0001);
    vec3 spotDir = normalize(ubo.spotDirCos.xyz);
    float cosTheta = dot(-L, spotDir);
    float cone = smoothstep(ubo.spotDirCos.w, ubo.spotDirCos.w + 0.24, cosTheta);
    float atten = 1.0 / (1.0 + 0.03 * spotDist + 0.007 * spotDist * spotDist);

    float shadow = computeShadow(fragLightSpacePos, N, L);
    float diff = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float shininess = (tag > 2.5) ? 64.0 : 24.0; // Fish scales shinier than rock
    float spec = pow(max(dot(N, H), 0.0), shininess);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

    vec3 spotRadiance = ubo.spotColorGain.rgb * ubo.spotColorGain.w * cone * atten * (1.0 - shadow);
    vec3 lit = baseCol * diff * spotRadiance + vec3(0.9, 0.96, 1.0) * spec * spotRadiance * (tag > 2.5 ? 0.85 : 0.25);

    // 3. Hydrothermal Vent Warm Magma/Mineral Glow (tag == 1) & Bioluminescence
    vec3 emissive = vec3(0.0);
    if (tag > 0.5 && tag < 1.5) {
        // Vent chimney rim glow near top
        float heat = smoothstep(1.2, 2.5, fragWorldPos.y);
        float flicker = 0.85 + 0.15 * sin(ubo.camPosPhase.w * 4.0 + fragWorldPos.x * 5.0);
        emissive += vec3(1.0, 0.35, 0.06) * heat * 1.15 * flicker;
    } else if (tag > 1.5 && tag < 2.5) {
        // Tube worm crimson plumes catch rim light + subtle bio-tint
        emissive += baseCol * fresnel * 0.35;
    }

    vec3 col = ambientFill + lit + emissive;

    // 4. Deep-sea blue-teal atmospheric fog (never black!)
    float fog = 1.0 - exp(-0.0055 * camDist * camDist);
    vec3 fogCol = vec3(0.018, 0.055, 0.105);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    // 5. Volumetric Submarine Headlight Beam in water
    float beam = volumetricSpotlight(camPos, -V, camDist, ubo.spotPos.xyz, spotDir, ubo.spotDirCos.w);
    col += ubo.spotColorGain.rgb * beam;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

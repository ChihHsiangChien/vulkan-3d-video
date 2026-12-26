#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragLightSpacePos;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 baseColorMetallic;  // rgb = albedo, a = metallic
    vec4 roughnessEmissive;  // r = roughness, gba = emissive
} pc;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPosTime;         // xyz = camPos, w = time
    vec4 dirLightDir;        // xyz = normalized dir toward light, w = intensity
    vec4 dirLightColor;      // rgb = color
    vec4 pointLightPos[3];   // xyz = pos, w = radius
    vec4 pointLightColor[3]; // rgb = color, w = intensity
} ubo;

layout(set = 0, binding = 1) uniform sampler2D shadowMap;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;
    return a2 / max(denom, 0.0001);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float computeShadow(vec4 lightSpacePos, vec3 N, vec3 L) {
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    // Vulkan NDC: x,y in [-1, 1], z in [0, 1]
    vec2 uv = projCoords.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || projCoords.z > 1.0) {
        return 0.0;
    }
    float bias = max(0.0025 * (1.0 - dot(N, L)), 0.0005);
    float currentDepth = projCoords.z - bias;

    // 3x3 PCF soft shadow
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

vec3 sampleStudioEnv(vec3 R, float roughness) {
    // Procedural studio HDR-like environment reflection
    float up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyLow = vec3(0.03, 0.04, 0.07);
    vec3 skyMid = vec3(0.10, 0.14, 0.24);
    vec3 skyTop = vec3(0.32, 0.42, 0.62);
    vec3 env = mix(skyLow, skyMid, smoothstep(0.0, 0.5, up));
    env = mix(env, skyTop, smoothstep(0.5, 1.0, up));

    // Studio softbox highlights in reflection
    float sharp = mix(24.0, 3.0, roughness);
    vec3 box1 = normalize(vec3(0.6, 0.8, 0.3));
    vec3 box2 = normalize(vec3(-0.7, 0.5, -0.5));
    env += vec3(1.6, 1.45, 1.25) * pow(max(dot(R, box1), 0.0), sharp);
    env += vec3(0.5, 0.9, 1.4) * pow(max(dot(R, box2), 0.0), sharp * 0.7);
    return env;
}

vec3 evalPBR(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(ubo.camPosTime.xyz - fragWorldPos);

    vec3 albedo = pc.baseColorMetallic.rgb;
    float metallic = clamp(pc.baseColorMetallic.a, 0.0, 1.0);
    float roughness = clamp(pc.roughnessEmissive.r, 0.04, 1.0);
    vec3 emissive = pc.roughnessEmissive.gba;

    // Subtle procedural tile pattern on the floor (y near 0)
    if (fragWorldPos.y < 0.02 && N.y > 0.9) {
        vec2 grid = abs(fract(fragWorldPos.xz * 0.5 - 0.5) - 0.5) / 0.025;
        float line = 1.0 - min(min(grid.x, grid.y), 1.0);
        float checker = mod(floor(fragWorldPos.x * 0.5) + floor(fragWorldPos.z * 0.5), 2.0);
        albedo = mix(vec3(0.055, 0.062, 0.080), vec3(0.085, 0.095, 0.120), checker);
        albedo = mix(albedo, vec3(0.18, 0.22, 0.30), line * 0.45);
        roughness = mix(0.22, 0.36, checker);
    }

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 Lo = vec3(0.0);

    // 1. Directional key light + shadow
    vec3 L_dir = normalize(ubo.dirLightDir.xyz);
    vec3 dirRadiance = ubo.dirLightColor.rgb * ubo.dirLightDir.w;
    float shadow = computeShadow(fragLightSpacePos, N, L_dir);
    Lo += (1.0 - shadow) * evalPBR(N, V, L_dir, dirRadiance, albedo, metallic, roughness, F0);

    // 2. Three dynamic colored point lights
    for (int i = 0; i < 3; ++i) {
        vec3 toLight = ubo.pointLightPos[i].xyz - fragWorldPos;
        float dist = length(toLight);
        vec3 L = toLight / max(dist, 0.0001);
        float atten = 1.0 / (1.0 + 0.09 * dist + 0.032 * dist * dist);
        vec3 radiance = ubo.pointLightColor[i].rgb * ubo.pointLightColor[i].w * atten;
        Lo += evalPBR(N, V, L, radiance, albedo, metallic, roughness, F0);
    }

    // 3. Procedural IBL / Ambient studio reflection
    vec3 R = reflect(-V, N);
    vec3 F_env = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - metallic);
    vec3 envDiffuse = sampleStudioEnv(N, 1.0) * albedo;
    vec3 envSpec = sampleStudioEnv(R, roughness) * F_env;
    vec3 ambient = (kD_env * envDiffuse + envSpec) * 0.42;

    vec3 color = ambient + Lo + emissive;

    // Distance fog into dark studio backdrop
    float camDist = length(ubo.camPosTime.xyz - fragWorldPos);
    float fog = 1.0 - exp(-0.0012 * camDist * camDist);
    vec3 fogColor = vec3(0.025, 0.032, 0.055);
    color = mix(color, fogColor, clamp(fog, 0.0, 1.0));

    // ACES filmic tone mapping + sRGB gamma
    color = acesToneMap(color);
    color = pow(color, vec3(1.0 / 2.2));
    outColor = vec4(color, 1.0);
}

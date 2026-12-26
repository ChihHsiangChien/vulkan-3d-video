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
    vec4 camPosTime;
    vec4 dirLightDir;
    vec4 dirLightColor;
    vec4 pointLightPos[3];
    vec4 pointLightColor[3];
} ubo;

layout(set = 0, binding = 1) uniform sampler2D shadowMap;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265359;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float computeShadow(vec4 lightSpacePos, vec3 N, vec3 L) {
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;
    vec2 uv = projCoords.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || projCoords.z > 1.0) return 0.0;
    float bias = max(0.0022 * (1.0 - dot(N, L)), 0.0005);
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

vec3 evalPBR(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * max(dot(N, L), 0.0);
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(ubo.camPosTime.xyz - fragWorldPos);

    vec3 albedo = pc.baseColorMetallic.rgb;
    float metallic = clamp(pc.baseColorMetallic.a, 0.0, 1.0);
    float roughness = clamp(pc.roughnessEmissive.r, 0.05, 1.0);
    vec3 emissive = pc.roughnessEmissive.gba;

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 Lo = vec3(0.0);

    // Directional Key Light + 3x3 PCF Soft Shadow
    vec3 L_dir = normalize(ubo.dirLightDir.xyz);
    float shadow = computeShadow(fragLightSpacePos, N, L_dir);
    Lo += (1.0 - shadow) * evalPBR(N, V, L_dir, ubo.dirLightColor.rgb * ubo.dirLightDir.w, albedo, metallic, roughness, F0);

    // 3 Orbiting Laboratory / Rim Lights
    for (int i = 0; i < 3; ++i) {
        vec3 toLight = ubo.pointLightPos[i].xyz - fragWorldPos;
        float dist = length(toLight);
        vec3 L = toLight / max(dist, 0.0001);
        float atten = 1.0 / (1.0 + 0.07 * dist + 0.02 * dist * dist);
        Lo += evalPBR(N, V, L, ubo.pointLightColor[i].rgb * ubo.pointLightColor[i].w * atten, albedo, metallic, roughness, F0);
    }

    // Studio IBL + Fresnel rim for molecular clarity
    vec3 R = reflect(-V, N);
    float up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 env = mix(vec3(0.04, 0.06, 0.11), vec3(0.28, 0.38, 0.55), up);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 ambient = albedo * mix(vec3(0.14, 0.17, 0.24), vec3(0.26, 0.32, 0.42), N.y * 0.5 + 0.5) +
                   env * F0 * 0.75 + vec3(0.25, 0.65, 0.95) * fresnel * 0.22;

    vec3 color = ambient + Lo + emissive;
    color = acesToneMap(color);
    color = pow(color, vec3(1.0 / 2.2));
    outColor = vec4(color, 1.0);
}

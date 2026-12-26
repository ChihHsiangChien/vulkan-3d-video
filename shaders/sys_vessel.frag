#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragMeta;  // x = u, y = arcS, z = zoneParam, w = localOxy

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;
    vec4 envParams;    // x = oxyEnv, y = lvSystole, z = fadeAlpha, w = fogDensity
    vec4 pulseParams;  // x = beatPhase, y = raSystole, z = sAortaStart, w = capGlow
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// Returns x = cell interior distance (0 at junction border, 1 inside), y = flat endothelial nucleus mask
vec2 hexEndothelialPattern(vec2 p) {
    const vec2 s = vec2(1.0, 1.7320508);
    vec4 hC = floor(vec4(p, p - vec2(0.5, 1.0)) / s.xyxy) + 0.5;
    vec4 h = vec4(p - hC.xy * s, p - (hC.zw + 0.5) * s);
    bool first = dot(h.xy, h.xy) < dot(h.zw, h.zw);
    vec2 local = first ? h.xy : h.zw;
    vec2 id    = first ? hC.xy : (hC.zw + 0.5);

    vec2 d = abs(local);
    float edgeDist = 0.5 - max(d.x, dot(d, s * 0.5));
    float cellMask = clamp(edgeDist * 6.0, 0.0, 1.0);

    // Subtle elongated endothelial cell nucleus inside each hexagonal endothelial cell
    float jitter = fract(sin(dot(id, vec2(12.9898, 78.233))) * 43758.5453);
    vec2 nucOff = local - vec2((jitter - 0.5) * 0.18, (fract(jitter * 7.3) - 0.5) * 0.22);
    float nucDist = length(vec2(nucOff.x * 2.1, nucOff.y * 1.25));
    float nucMask = 1.0 - smoothstep(0.14, 0.30, nucDist);
    return vec2(cellMask, nucMask);
}

void main() {
    float uAng = fragMeta.x * 6.2831853;
    float sCoord = fragMeta.y;
    float zone = fragMeta.z;
    float oxy = clamp(fragMeta.w, 0.0, 1.0);

    // Smooth histological zone weights
    float wLV  = 1.0 - smoothstep(0.85, 1.02, zone);
    float wArt = smoothstep(0.85, 1.02, zone) * (1.0 - smoothstep(1.90, 2.08, zone));
    float wCap = smoothstep(1.90, 2.08, zone) * (1.0 - smoothstep(2.92, 3.10, zone));
    float wVein= smoothstep(2.92, 3.10, zone) * (1.0 - smoothstep(3.92, 4.08, zone));
    float wRA  = smoothstep(3.92, 4.08, zone) * (1.0 - smoothstep(4.92, 5.06, zone));
    float wRV  = smoothstep(4.92, 5.06, zone);

    // Rich multi-scale anatomical relief patterns
    float trabeculae = sin(uAng * 7.0 + sin(sCoord * 0.45) * 1.6) * cos(sCoord * 0.65 + cos(uAng * 5.0) * 1.3)
                     + 0.45 * sin(uAng * 13.0 - sCoord * 1.1);
    float artRidge   = sin(uAng * 10.0 + sin(sCoord * 0.55) * 1.1) * cos(sCoord * 1.25 + cos(uAng * 4.0) * 0.8);
    float pectinate  = sin(sCoord * 2.10 + 0.35 * sin(uAng * 4.0)) + 0.30 * cos(uAng * 9.0);
    float veinFold   = sin(uAng * 6.0 + sin(sCoord * 0.25)) * cos(sCoord * 0.48);
    vec2 capInfo     = hexEndothelialPattern(vec2(fragMeta.x * 7.0, sCoord * 2.1));
    float capCell    = capInfo.x;
    float capNuc     = capInfo.y;

    float bump = (wLV + wRV) * 0.22 * trabeculae
               + wArt * 0.11 * artRidge
               + wRA  * 0.18 * pectinate
               + wVein * 0.08 * veinFold
               + wCap * (0.08 * (capCell - 0.5) + 0.10 * capNuc);

    vec3 N = normalize(fragNormal + vec3(
        bump * cos(uAng * 3.0 + 0.4),
        bump * sin(sCoord * 1.2),
        bump * sin(uAng * 5.0 - 0.3)
    ));
    if (!gl_FrontFacing) N = -N;

    vec3 camPos = pc.camPosTime.xyz;
    vec3 toCam = camPos - fragWorldPos;
    float dist = length(toCam);
    vec3 V = toCam / max(dist, 0.0001);

    float headAtten = 1.0 / (1.0 + 0.024 * dist + 0.0052 * dist * dist);
    vec3 L1 = normalize(V + vec3(0.15, 0.22, 0.08));
    float diff = max(dot(N, L1), 0.0);
    float nv   = max(dot(N, V), 0.0);
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), mix(34.0, 62.0, wCap + wLV + wRV));
    float fresnel = pow(1.0 - nv, 2.8);

    // Deep dramatic rich crimson (Oxygenated) <-> Deep dark claret-plum (Deoxygenated)
    vec3 artDark  = vec3(0.15, 0.006, 0.010);
    vec3 artLight = vec3(0.50, 0.030, 0.040);
    vec3 artSSS   = vec3(0.86, 0.11, 0.080);

    vec3 venDark  = vec3(0.048, 0.004, 0.020);
    vec3 venLight = vec3(0.21, 0.016, 0.064);
    vec3 venSSS   = vec3(0.40, 0.048, 0.18);

    float rawPattern = (wLV + wRV) * trabeculae + wArt * artRidge + wRA * pectinate + wVein * veinFold;
    float ridgeFactor = clamp(0.5 + 0.42 * rawPattern, 0.0, 1.0);

    vec3 baseCol = mix(mix(venDark, venLight, ridgeFactor),
                       mix(artDark, artLight, ridgeFactor), oxy);
    vec3 sssCol  = mix(venSSS, artSSS, oxy);

    float creviceAO = clamp(0.38 + 0.72 * ridgeFactor, 0.28, 1.08);

    // Semi-transparent single-layer capillary endothelial membrane:
    // Allows clear view of 3D extravascular Tissue Cells (systemic) or Pulmonary Alveoli (pulmonary) outside!
    float alpha = 1.0;
    if (wCap > 0.01) {
        float junctionLine = 1.0 - smoothstep(0.0, 0.24, capCell);
        vec3 cytoTint = mix(vec3(0.22, 0.04, 0.10), vec3(0.48, 0.08, 0.09), oxy);
        vec3 juncTint = mix(vec3(0.55, 0.48, 0.68), vec3(0.92, 0.62, 0.58), oxy);
        vec3 nucTint  = mix(vec3(0.32, 0.12, 0.34), vec3(0.62, 0.18, 0.24), oxy);

        vec3 capSurface = mix(cytoTint, juncTint, junctionLine * 0.85);
        capSurface = mix(capSurface, nucTint, capNuc * 0.75);
        baseCol = mix(baseCol, capSurface, wCap);
        sssCol += wCap * junctionLine * vec3(0.30, 0.62, 0.75) * (0.45 + 0.55 * pc.pulseParams.w);

        // Translucent cytoplasm (~0.24..0.38), slightly denser flat endothelial nucleus (~0.52) & tight junctions (~0.74)
        float capAlpha = clamp(0.22 + 0.20 * fresnel + 0.50 * junctionLine + 0.28 * capNuc, 0.20, 0.84);
        // Smoothly become opaque far down the tunnel so distant throat still reads cleanly
        float distOpaque = smoothstep(5.5, 11.5, dist);
        capAlpha = mix(capAlpha, 0.92, distOpaque);
        alpha = mix(1.0, capAlpha, wCap);
    }

    vec3 col = baseCol * (0.045 + 1.32 * diff * headAtten) * creviceAO
             + sssCol * (0.34 * fresnel * headAtten + 0.018 * (1.0 - nv));
    col += mix(vec3(0.68, 0.52, 0.78), vec3(1.0, 0.62, 0.56), oxy) * spec * 0.55 * headAtten;

    float fog = 1.0 - exp(-pc.envParams.w * dist * dist);
    vec3 fogCol = mix(vec3(0.0045, 0.0005, 0.0035), vec3(0.0110, 0.0007, 0.0014), pc.envParams.x);
    col = mix(col, fogCol, clamp(fog, 0.0, 1.0));

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2)) * pc.envParams.z;
    outColor = vec4(col, alpha);
}

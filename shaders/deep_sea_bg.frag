#version 450

layout(location = 0) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Push {
    mat4 viewProj;
    mat4 model;
    vec4 params0; // x = time, y = pulsePhase, z = partType, w = scale
    vec4 params1; // rgb = baseColor, a = alpha
} pc;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = fragUV;
    float phase = pc.params0.x; // 0..2*PI for seamless loop

    // Deep ocean vertical gradient (top = dark teal-blue, bottom = abyssal navy)
    vec3 topCol = vec3(0.015, 0.085, 0.165);
    vec3 botCol = vec3(0.002, 0.008, 0.024);
    vec3 col = mix(topCol, botCol, pow(uv.y, 0.85));

    // Volumetric underwater light shafts (god rays) from surface (integer phase multipliers)
    float rays = 0.0;
    for (int i = 0; i < 5; ++i) {
        float fi = float(i);
        float xShift = uv.x + uv.y * (0.22 + 0.05 * fi) - 0.15 * fi;
        float speed = 1.0 + mod(fi, 2.0);
        float wave = sin(xShift * (7.0 + fi * 2.3) + phase * speed);
        float ray = pow(max(wave * 0.5 + 0.5, 0.0), 6.0);
        rays += ray * (1.0 - uv.y * 0.88) * 0.07;
    }
    col += vec3(0.08, 0.35, 0.55) * rays;

    // Subtle vignette
    float vig = 0.72 + 0.28 * pow(16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y), 0.25);
    col *= vig;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

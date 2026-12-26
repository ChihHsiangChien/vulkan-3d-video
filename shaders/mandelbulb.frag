#version 450

layout(location = 0) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Push {
    vec4 resTimePower; // xy = resolution, z = time, w = fractalPower
    vec4 camPos;       // xyz = camPos
    vec4 camTarget;    // xyz = target
} pc;

// Mandelbulb Distance Estimator + Orbit Trap for coloring
vec2 mandelbulbDE(vec3 pos, float power) {
    vec3 z = pos;
    float dr = 1.0;
    float r = 0.0;
    float trap = 1e10;

    for (int i = 0; i < 10; ++i) {
        r = length(z);
        if (r > 2.2) break;

        trap = min(trap, dot(z, z));

        float theta = acos(clamp(z.z / max(r, 1e-6), -1.0, 1.0));
        float phi = atan(z.y, z.x);
        dr = pow(r, power - 1.0) * power * dr + 1.0;

        float zr = pow(r, power);
        theta *= power;
        phi *= power;

        z = zr * vec3(
            sin(theta) * cos(phi),
            sin(phi) * sin(theta),
            cos(theta)
        );
        z += pos;
    }
    return vec2(0.5 * log(max(r, 1e-6)) * r / max(dr, 1e-6), trap);
}

vec3 calcNormal(vec3 p, float power) {
    const float h = 0.0012;
    const vec2 k = vec2(1, -1);
    return normalize(
        k.xyy * mandelbulbDE(p + k.xyy * h, power).x +
        k.yyx * mandelbulbDE(p + k.yyx * h, power).x +
        k.yxy * mandelbulbDE(p + k.yxy * h, power).x +
        k.xxx * mandelbulbDE(p + k.xxx * h, power).x
    );
}

float calcSoftShadow(vec3 ro, vec3 rd, float power) {
    float res = 1.0;
    float t = 0.02;
    for (int i = 0; i < 24; ++i) {
        float h = mandelbulbDE(ro + rd * t, power).x;
        res = min(res, 10.0 * h / t);
        t += clamp(h, 0.01, 0.15);
        if (res < 0.005 || t > 3.5) break;
    }
    return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 pos, vec3 nor, float power) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 0; i < 5; ++i) {
        float h = 0.015 + 0.06 * float(i);
        float d = mandelbulbDE(pos + h * nor, power).x;
        occ += (h - d) * sca;
        sca *= 0.72;
    }
    return clamp(1.0 - 2.4 * occ, 0.0, 1.0);
}

vec3 palette(float t) {
    vec3 a = vec3(0.50, 0.50, 0.50);
    vec3 b = vec3(0.50, 0.50, 0.50);
    vec3 c = vec3(1.00, 1.00, 1.00);
    vec3 d = vec3(0.00, 0.33, 0.67);
    return a + b * cos(6.28318 * (c * t + d));
}

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = fragUV * 2.0 - 1.0;
    uv.x *= pc.resTimePower.x / pc.resTimePower.y;
    // Vulkan fragUV.y=0 is top; flip so +y is up
    uv.y = -uv.y;

    float time = pc.resTimePower.z;
    float power = pc.resTimePower.w;

    vec3 ro = pc.camPos.xyz;
    vec3 ta = pc.camTarget.xyz;
    vec3 ww = normalize(ta - ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = cross(uu, ww);
    vec3 rd = normalize(uv.x * uu + uv.y * vv + 1.85 * ww);

    // Background nebula gradient
    vec3 bg = mix(vec3(0.015, 0.012, 0.035), vec3(0.06, 0.02, 0.12), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 col = bg;

    float t = 0.0;
    float trap = 0.0;
    float minDist = 1e10;
    bool hit = false;

    for (int i = 0; i < 140; ++i) {
        vec3 p = ro + rd * t;
        vec2 res = mandelbulbDE(p, power);
        minDist = min(minDist, res.x);
        if (res.x < 0.0008) {
            hit = true;
            trap = res.y;
            break;
        }
        t += res.x * 0.85;
        if (t > 6.5) break;
    }

    if (hit) {
        vec3 p = ro + rd * t;
        vec3 N = calcNormal(p, power);
        vec3 V = -rd;

        vec3 L1 = normalize(vec3(0.7, 0.8, 0.5));
        vec3 L2 = normalize(vec3(-0.8, -0.3, -0.6));

        float ao = calcAO(p, N, power);
        float sh = calcSoftShadow(p + N * 0.003, L1, power);

        vec3 baseCol = palette(clamp(sqrt(trap) * 0.75 + time * 0.06, 0.0, 2.0));
        baseCol = mix(baseCol, vec3(0.95, 0.72, 0.35), 0.25);

        float diff1 = max(dot(N, L1), 0.0) * sh;
        float diff2 = max(dot(N, L2), 0.0);
        vec3 H1 = normalize(L1 + V);
        float spec1 = pow(max(dot(N, H1), 0.0), 48.0) * sh;
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);

        col = baseCol * (0.18 * ao + diff1 * vec3(1.5, 1.35, 1.15) + diff2 * vec3(0.25, 0.55, 1.05) * ao);
        col += vec3(1.2, 1.1, 0.95) * spec1 * 0.65;
        col += vec3(0.35, 0.85, 1.4) * fresnel * ao * 0.75;

        // Distance fade
        col = mix(col, bg, 1.0 - exp(-0.04 * t * t));
    } else {
        // Volumetric halo glow around fractal silhouette
        float glow = exp(-14.0 * minDist);
        col += vec3(0.25, 0.65, 1.35) * glow * 0.85;
        col += vec3(1.10, 0.35, 0.75) * pow(glow, 2.5) * 0.75;
    }

    // Subtle vignette
    vec2 q = fragUV;
    col *= 0.65 + 0.35 * pow(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.25);

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}

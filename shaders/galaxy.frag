#version 450

layout(location = 0) in vec3 inColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float falloff = exp(-3.8 * r2);
    outColor = vec4(inColor * falloff * 0.55, falloff * 0.65);
}

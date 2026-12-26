#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

// Per-instance attributes (binding 1)
layout(location = 2) in vec4 inInstCol0; // model mat col 0
layout(location = 3) in vec4 inInstCol1; // model mat col 1
layout(location = 4) in vec4 inInstCol2; // model mat col 2
layout(location = 5) in vec4 inInstCol3; // model mat col 3
layout(location = 6) in vec4 inInstColor; // rgb = tint, a = type (0 = RBC, 1 = WBC)

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 camPosPhase;
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragColorType;
layout(location = 3) out vec3 fragLocalPos;

void main() {
    mat4 model = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    vec4 worldPos = model * vec4(inPos, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(model) * inNormal);
    fragColorType = inInstColor;
    fragLocalPos = inPos;
    gl_Position = pc.viewProj * worldPos;
}

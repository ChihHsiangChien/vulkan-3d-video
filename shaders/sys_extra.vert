#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

// Per-instance attributes (binding 1)
layout(location = 2) in vec4 inInstCol0;
layout(location = 3) in vec4 inInstCol1;
layout(location = 4) in vec4 inInstCol2;
layout(location = 5) in vec4 inInstCol3;
layout(location = 6) in vec4 inInstParams; // x = extraType (0=TissueNucleus, 1=TissueCytoplasm, 2=PulmonaryAlveolus), y = breathOrGlow, z = oxyContext, w = seed

layout(push_constant) uniform ScenePush {
    mat4 viewProj;
    vec4 camPosTime;
    vec4 envParams;
    vec4 pulseParams;
} pc;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragParams;
layout(location = 3) out vec3 fragLocalPos;

void main() {
    mat4 model = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    vec3 p = inPos;
    float extraType = inInstParams.x;
    float seed = inInstParams.w;

    if (extraType < 1.5) {
        // Organic cushioned polyhedral-rounded parenchymal tissue cell / nucleus shape
        float cushion = 0.08 * sin(p.x * 5.0 + seed * 6.28) * cos(p.y * 5.0 - seed * 4.0) * sin(p.z * 5.0);
        p *= (1.0 + cushion);
    } else {
        // Plump grape-like Pulmonary Alveolus air-sac with gentle respiratory expansion (y = breath 0..1)
        float breathScale = 1.0 + 0.085 * inInstParams.y;
        float lobule = 0.06 * abs(sin(p.x * 4.0 + seed * 5.0) * cos(p.y * 4.0) * sin(p.z * 4.0 - seed * 3.0));
        p *= (breathScale + lobule);
    }

    vec4 worldPos = model * vec4(p, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(model) * inNormal);
    fragParams = inInstParams;
    fragLocalPos = inPos;
    gl_Position = pc.viewProj * worldPos;
}

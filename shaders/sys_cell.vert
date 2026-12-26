#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

// Per-instance attributes (binding 1)
layout(location = 2) in vec4 inInstCol0;
layout(location = 3) in vec4 inInstCol1;
layout(location = 4) in vec4 inInstCol2;
layout(location = 5) in vec4 inInstCol3;
layout(location = 6) in vec4 inInstParams; // x = oxyLevel (1->0), y = deform (0->1), z = cellType, w = tintSeed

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

// Area-preserving C-curled Slipper / Folded Biconcave Disc Deformation for narrow single-file Capillaries:
// Resting biconcave disc lies in XZ plane (|y| <= 0.22 dimple/rim thickness).
// When deform -> 1, local +Z aligns along capillary flow; lateral wings (X) curl around the narrow lumen
// into a folded taco/slipper trough while preserving the thin central dimple and plump torus rim!
vec3 deformFoldedRBC(vec3 p, float d) {
    float Rc = 0.56;
    float wrapAng = p.x * 1.36; // +-78 deg lateral C-fold
    float shellR = Rc + p.y * 0.90; // preserves thin central dimple & thick outer rim!

    float xFold = shellR * sin(wrapAng);
    float yFold = Rc * 0.44 - shellR * cos(wrapAng);
    // Streamlined slipper longitudinal stretch & trailing wing sweep along flow (+Z)
    float asym = 0.08 * p.x; // subtle physiological shear-flow slipper asymmetry
    float zFold = p.z * 1.22 - 0.24 * (p.x * p.x) - 0.08 * (p.z * p.z) + asym * p.z;

    return mix(p, vec3(xFold, yFold, zFold), d);
}

void main() {
    vec3 localP = inPos;
    vec3 localN = inNormal;
    float deform = clamp(inInstParams.y, 0.0, 1.0);

    if (inInstParams.z < 0.8 && deform > 0.001) {
        localP = deformFoldedRBC(inPos, deform);

        // Exact 3D Jacobian Cofactor normal transformation:
        // Preserves true concave/convex normals on BOTH sides and rim of the folded biconcave disc (never spherical!)
        const float eps = 0.005;
        vec3 Jx = (deformFoldedRBC(inPos + vec3(eps, 0.0, 0.0), deform) - deformFoldedRBC(inPos - vec3(eps, 0.0, 0.0), deform)) / (2.0 * eps);
        vec3 Jy = (deformFoldedRBC(inPos + vec3(0.0, eps, 0.0), deform) - deformFoldedRBC(inPos - vec3(0.0, eps, 0.0), deform)) / (2.0 * eps);
        vec3 Jz = (deformFoldedRBC(inPos + vec3(0.0, 0.0, eps), deform) - deformFoldedRBC(inPos - vec3(0.0, 0.0, eps), deform)) / (2.0 * eps);

        vec3 cofX = cross(Jy, Jz);
        vec3 cofY = cross(Jz, Jx);
        vec3 cofZ = cross(Jx, Jy);
        localN = normalize(cofX * inNormal.x + cofY * inNormal.y + cofZ * inNormal.z);
    }

    mat4 model = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    vec4 worldPos = model * vec4(localP, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(model) * localN);
    fragParams = inInstParams;
    fragLocalPos = inPos;
    gl_Position = pc.viewProj * worldPos;
}

#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint32_t WIDTH = 1920;
constexpr uint32_t HEIGHT = 1080;
constexpr uint32_t FPS = 60;
constexpr float DURATION_SEC = 8.0f;
constexpr uint32_t TOTAL_FRAMES = static_cast<uint32_t>(FPS * DURATION_SEC);
constexpr uint32_t SHADOW_SIZE = 2048;
constexpr float PI = 3.14159265358979323846f;

#define VK_CHECK(x)                                                                 \
    do {                                                                            \
        VkResult err = (x);                                                         \
        if (err != VK_SUCCESS) {                                                    \
            throw std::runtime_error(std::string("Vulkan error: ") +                \
                                     std::to_string(static_cast<int>(err)) +        \
                                     " at line " + std::to_string(__LINE__));       \
        }                                                                           \
    } while (0)

// ---------------- Minimal Math Library (Vulkan [0,1] depth, column-major) ----------------
struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

struct Vec4 {
    float x, y, z, w;
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 normalize(const Vec3& v) {
    float len = std::sqrt(dot(v, v));
    return len > 1e-6f ? Vec3{v.x / len, v.y / len, v.z / len} : Vec3{0, 1, 0};
}

struct Mat4 {
    float m[16] = {};
    static Mat4 identity() {
        Mat4 r;
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }
    Mat4 operator*(const Mat4& b) const {
        Mat4 r;
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += m[k * 4 + row] * b.m[c * 4 + k];
                }
                r.m[c * 4 + row] = sum;
            }
        }
        return r;
    }
};

inline Mat4 translate(const Vec3& t) {
    Mat4 r = Mat4::identity();
    r.m[12] = t.x;
    r.m[13] = t.y;
    r.m[14] = t.z;
    return r;
}

inline Mat4 scale(const Vec3& s) {
    Mat4 r;
    r.m[0] = s.x;
    r.m[5] = s.y;
    r.m[10] = s.z;
    r.m[15] = 1.0f;
    return r;
}

inline Mat4 rotateX(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[5] = c;  r.m[9] = -s;
    r.m[6] = s;  r.m[10] = c;
    return r;
}

inline Mat4 rotateY(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c;  r.m[8] = s;
    r.m[2] = -s; r.m[10] = c;
    return r;
}

inline Mat4 rotateZ(float a) {
    Mat4 r = Mat4::identity();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c;  r.m[4] = -s;
    r.m[1] = s;  r.m[5] = c;
    return r;
}

inline Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
    Vec3 f = normalize(center - eye);
    Vec3 s = normalize(cross(f, up));
    Vec3 u = cross(s, f);
    Mat4 r = Mat4::identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8] = s.z;   r.m[12] = -dot(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9] = u.z;   r.m[13] = -dot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dot(f, eye);
    return r;
}

// Vulkan clip space: Y down, Z in [0, 1]
inline Mat4 perspectiveVK(float fovYRad, float aspect, float zNear, float zFar) {
    float tanHalf = std::tan(fovYRad * 0.5f);
    Mat4 r;
    r.m[0] = 1.0f / (aspect * tanHalf);
    r.m[5] = -1.0f / tanHalf; // Flip Y for Vulkan
    r.m[10] = zFar / (zNear - zFar);
    r.m[11] = -1.0f;
    r.m[14] = (zFar * zNear) / (zNear - zFar);
    return r;
}

inline Mat4 orthoVK(float l, float r_, float b, float t, float zNear, float zFar) {
    Mat4 r = Mat4::identity();
    r.m[0] = 2.0f / (r_ - l);
    r.m[5] = -2.0f / (t - b); // Flip Y for Vulkan
    r.m[10] = 1.0f / (zNear - zFar);
    r.m[12] = -(r_ + l) / (r_ - l);
    r.m[13] = (t + b) / (t - b);
    r.m[14] = zNear / (zNear - zFar);
    return r;
}

// ---------------- Geometry & Uniform Structures ----------------
struct Vertex {
    Vec3 pos;
    Vec3 normal;
};

struct MeshSlice {
    uint32_t firstIndex;
    uint32_t indexCount;
};

struct PushConstants {
    Mat4 model;
    Vec4 baseColorMetallic;
    Vec4 roughnessEmissive;
};

struct SceneUBO {
    Mat4 viewProj;
    Mat4 lightViewProj;
    Vec4 camPosTime;
    Vec4 dirLightDir;
    Vec4 dirLightColor;
    Vec4 pointLightPos[3];
    Vec4 pointLightColor[3];
};

// ---------------- Procedural Mesh Generators ----------------
MeshSlice appendPlane(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float halfSize) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    verts.push_back({{-halfSize, 0.0f, -halfSize}, {0, 1, 0}});
    verts.push_back({{-halfSize, 0.0f,  halfSize}, {0, 1, 0}});
    verts.push_back({{ halfSize, 0.0f,  halfSize}, {0, 1, 0}});
    verts.push_back({{ halfSize, 0.0f, -halfSize}, {0, 1, 0}});
    inds.insert(inds.end(), {base + 0, base + 1, base + 2, base + 0, base + 2, base + 3});
    return {first, 6};
}

MeshSlice appendBox(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float hx, float hy, float hz) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    auto addFace = [&](Vec3 n, Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back({a, n});
        verts.push_back({b, n});
        verts.push_back({c, n});
        verts.push_back({d, n});
        inds.insert(inds.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };
    addFace({ 0,  0,  1}, {-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz});
    addFace({ 0,  0, -1}, { hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx,  hy, -hz}, { hx,  hy, -hz});
    addFace({ 1,  0,  0}, { hx, -hy,  hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, { hx,  hy,  hz});
    addFace({-1,  0,  0}, {-hx, -hy, -hz}, {-hx, -hy,  hz}, {-hx,  hy,  hz}, {-hx,  hy, -hz});
    addFace({ 0,  1,  0}, {-hx,  hy,  hz}, { hx,  hy,  hz}, { hx,  hy, -hz}, {-hx,  hy, -hz});
    addFace({ 0, -1,  0}, {-hx, -hy, -hz}, { hx, -hy, -hz}, { hx, -hy,  hz}, {-hx, -hy,  hz});
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendSphere(std::vector<Vertex>& verts, std::vector<uint32_t>& inds, float radius, int stacks, int slices) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    for (int i = 0; i <= stacks; ++i) {
        float v = static_cast<float>(i) / stacks;
        float phi = v * PI;
        for (int j = 0; j <= slices; ++j) {
            float u = static_cast<float>(j) / slices;
            float theta = u * 2.0f * PI;
            Vec3 n{
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta)
            };
            verts.push_back({n * radius, n});
        }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = base + (i + 1) * stride + j;
            uint32_t c = base + (i + 1) * stride + (j + 1);
            uint32_t d = base + i * stride + (j + 1);
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendTorus(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
                      float majorR, float minorR, int majorSegs, int minorSegs) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());
    for (int i = 0; i <= majorSegs; ++i) {
        float u = (static_cast<float>(i) / majorSegs) * 2.0f * PI;
        float cu = std::cos(u), su = std::sin(u);
        for (int j = 0; j <= minorSegs; ++j) {
            float v = (static_cast<float>(j) / minorSegs) * 2.0f * PI;
            float cv = std::cos(v), sv = std::sin(v);
            Vec3 p{
                (majorR + minorR * cv) * cu,
                minorR * sv,
                (majorR + minorR * cv) * su
            };
            Vec3 n = normalize(Vec3{cv * cu, sv, cv * su});
            verts.push_back({p, n});
        }
    }
    int stride = minorSegs + 1;
    for (int i = 0; i < majorSegs; ++i) {
        for (int j = 0; j < minorSegs; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = base + (i + 1) * stride + j;
            uint32_t c = base + (i + 1) * stride + (j + 1);
            uint32_t d = base + i * stride + (j + 1);
            inds.insert(inds.end(), {a, d, b, d, c, b});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendTorusKnot(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
                          float scaleR, float tubeR, int p, int q, int segs, int radialSegs) {
    uint32_t base = static_cast<uint32_t>(verts.size());
    uint32_t first = static_cast<uint32_t>(inds.size());

    auto evalCurve = [&](float t) -> Vec3 {
        float r = std::cos(q * t) + 2.0f;
        return Vec3{
            r * std::cos(p * t),
            -std::sin(q * t) * 1.15f,
            r * std::sin(p * t)
        } * scaleR;
    };

    for (int i = 0; i <= segs; ++i) {
        float t = (static_cast<float>(i) / segs) * 2.0f * PI;
        Vec3 pos = evalCurve(t);
        Vec3 nextPos = evalCurve(t + 0.002f);
        Vec3 T = normalize(nextPos - pos);
        Vec3 up = std::abs(T.y) < 0.95f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 B = normalize(cross(T, up));
        Vec3 N = cross(B, T);

        for (int j = 0; j <= radialSegs; ++j) {
            float v = (static_cast<float>(j) / radialSegs) * 2.0f * PI;
            Vec3 normal = normalize(N * std::cos(v) + B * std::sin(v));
            verts.push_back({pos + normal * tubeR, normal});
        }
    }
    int stride = radialSegs + 1;
    for (int i = 0; i < segs; ++i) {
        for (int j = 0; j < radialSegs; ++j) {
            uint32_t a = base + i * stride + j;
            uint32_t b = base + (i + 1) * stride + j;
            uint32_t c = base + (i + 1) * stride + (j + 1);
            uint32_t d = base + i * stride + (j + 1);
            inds.insert(inds.end(), {a, b, d, d, b, c});
        }
    }
    return {first, static_cast<uint32_t>(inds.size()) - first};
}

MeshSlice appendCylinder(std::vector<Vertex>& verts, std::vector<uint32_t>& inds,
                         float radius, float height, int segs) {
    uint32_t first = static_cast<uint32_t>(inds.size());
    float halfH = height * 0.5f;

    // Side wall
    uint32_t sideBase = static_cast<uint32_t>(verts.size());
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        float ca = std::cos(a), sa = std::sin(a);
        Vec3 n{ca, 0.0f, sa};
        verts.push_back({{radius * ca, -halfH, radius * sa}, n});
        verts.push_back({{radius * ca,  halfH, radius * sa}, n});
    }
    for (int i = 0; i < segs; ++i) {
        uint32_t b0 = sideBase + i * 2;
        uint32_t t0 = b0 + 1;
        uint32_t b1 = b0 + 2;
        uint32_t t1 = b0 + 3;
        inds.insert(inds.end(), {b0, t0, b1, t0, t1, b1});
    }

    // Top cap
    uint32_t topCenter = static_cast<uint32_t>(verts.size());
    verts.push_back({{0.0f, halfH, 0.0f}, {0, 1, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        verts.push_back({{radius * std::cos(a), halfH, radius * std::sin(a)}, {0, 1, 0}});
    }
    for (int i = 0; i < segs; ++i) {
        inds.insert(inds.end(), {topCenter, topCenter + 1 + i + 1, topCenter + 1 + i});
    }

    // Bottom cap
    uint32_t botCenter = static_cast<uint32_t>(verts.size());
    verts.push_back({{0.0f, -halfH, 0.0f}, {0, -1, 0}});
    for (int i = 0; i <= segs; ++i) {
        float a = (static_cast<float>(i) / segs) * 2.0f * PI;
        verts.push_back({{radius * std::cos(a), -halfH, radius * std::sin(a)}, {0, -1, 0}});
    }
    for (int i = 0; i < segs; ++i) {
        inds.insert(inds.end(), {botCenter, botCenter + 1 + i, botCenter + 1 + i + 1});
    }

    return {first, static_cast<uint32_t>(inds.size()) - first};
}

// ---------------- Vulkan Helpers ----------------
std::vector<char> readBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    size_t size = static_cast<size_t>(file.tellg());
    std::vector<char> buffer(size);
    file.seekg(0);
    file.read(buffer.data(), size);
    return buffer;
}

uint32_t findMemoryType(VkPhysicalDevice physDev, uint32_t typeFilter, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    throw std::runtime_error("Failed to find suitable Vulkan memory type");
}

void createBuffer(VkDevice device, VkPhysicalDevice physDev, VkDeviceSize size,
                  VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                  VkBuffer& outBuf, VkDeviceMemory& outMem) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &outBuf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, outBuf, &req);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(physDev, req.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &outMem));
    VK_CHECK(vkBindBufferMemory(device, outBuf, outMem, 0));
}

void createImage(VkDevice device, VkPhysicalDevice physDev, uint32_t w, uint32_t h,
                 VkFormat format, VkImageUsageFlags usage,
                 VkImage& outImg, VkDeviceMemory& outMem) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(device, &ici, nullptr, &outImg));

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, outImg, &req);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(physDev, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &outMem));
    VK_CHECK(vkBindImageMemory(device, outImg, outMem, 0));
}

VkImageView createImageView(VkDevice device, VkImage img, VkFormat format, VkImageAspectFlags aspect) {
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange.aspectMask = aspect;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    VkImageView view;
    VK_CHECK(vkCreateImageView(device, &ivci, nullptr, &view));
    return view;
}

VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod;
    VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &mod));
    return mod;
}

int main(int argc, char** argv) {
    try {
        std::string outputVideo = (argc > 1) ? argv[1] : "output_vulkan_3d.mp4";
        std::string shaderDir = (argc > 2) ? argv[2] : "shaders";

        // 1. Create Vulkan Instance
        VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        appInfo.pApplicationName = "Vulkan3DPBRRenderer";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "AntigravityVK";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &appInfo;
        VkInstance instance;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

        // 2. Select Discrete GPU (NVIDIA GTX 1060 6GB)
        uint32_t gpuCount = 0;
        vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
        if (gpuCount == 0) throw std::runtime_error("No Vulkan GPUs found");
        std::vector<VkPhysicalDevice> gpus(gpuCount);
        vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());

        VkPhysicalDevice physDev = gpus[0];
        VkPhysicalDeviceProperties chosenProps{};
        for (auto g : gpus) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(g, &props);
            std::cout << "[Vulkan] Found GPU: " << props.deviceName << "\n";
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                physDev = g;
                chosenProps = props;
                break;
            }
        }
        vkGetPhysicalDeviceProperties(physDev, &chosenProps);
        std::cout << "[Vulkan] Selected GPU: " << chosenProps.deviceName << "\n";

        // 3. Find Graphics Queue Family
        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfProps(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qfCount, qfProps.data());
        uint32_t graphicsFamily = UINT32_MAX;
        for (uint32_t i = 0; i < qfCount; ++i) {
            if (qfProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                graphicsFamily = i;
                break;
            }
        }
        if (graphicsFamily == UINT32_MAX) throw std::runtime_error("No graphics queue family");

        float priority = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = graphicsFamily;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &priority;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        VkDevice device;
        VK_CHECK(vkCreateDevice(physDev, &dci, nullptr, &device));

        VkQueue queue;
        vkGetDeviceQueue(device, graphicsFamily, 0, &queue);

        // 4. Create Offscreen Targets (Shadow Map + Color + Depth)
        VkImage shadowImg, colorImg, depthImg;
        VkDeviceMemory shadowMem, colorMem, depthMem;
        createImage(device, physDev, SHADOW_SIZE, SHADOW_SIZE, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    shadowImg, shadowMem);
        createImage(device, physDev, WIDTH, HEIGHT, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    colorImg, colorMem);
        createImage(device, physDev, WIDTH, HEIGHT, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    depthImg, depthMem);

        VkImageView shadowView = createImageView(device, shadowImg, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);
        VkImageView colorView = createImageView(device, colorImg, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
        VkImageView depthView = createImageView(device, depthImg, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        VkSampler shadowSampler;
        VK_CHECK(vkCreateSampler(device, &sci, nullptr, &shadowSampler));

        // 5. Render Passes & Framebuffers
        // 5a. Shadow RenderPass
        VkRenderPass shadowRP;
        {
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_D32_SFLOAT;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            VkAttachmentReference depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.pDepthStencilAttachment = &depthRef;

            VkSubpassDependency dep{};
            dep.srcSubpass = 0;
            dep.dstSubpass = VK_SUBPASS_EXTERNAL;
            dep.srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            dep.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            rpci.attachmentCount = 1;
            rpci.pAttachments = &att;
            rpci.subpassCount = 1;
            rpci.pSubpasses = &subpass;
            rpci.dependencyCount = 1;
            rpci.pDependencies = &dep;
            VK_CHECK(vkCreateRenderPass(device, &rpci, nullptr, &shadowRP));
        }

        VkFramebuffer shadowFB;
        {
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fbci.renderPass = shadowRP;
            fbci.attachmentCount = 1;
            fbci.pAttachments = &shadowView;
            fbci.width = SHADOW_SIZE;
            fbci.height = SHADOW_SIZE;
            fbci.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbci, nullptr, &shadowFB));
        }

        // 5b. Main Color+Depth RenderPass
        VkRenderPass mainRP;
        {
            std::array<VkAttachmentDescription, 2> atts{};
            atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
            atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

            atts[1].format = VK_FORMAT_D32_SFLOAT;
            atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

            VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &colorRef;
            subpass.pDepthStencilAttachment = &depthRef;

            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            rpci.attachmentCount = static_cast<uint32_t>(atts.size());
            rpci.pAttachments = atts.data();
            rpci.subpassCount = 1;
            rpci.pSubpasses = &subpass;
            VK_CHECK(vkCreateRenderPass(device, &rpci, nullptr, &mainRP));
        }

        VkFramebuffer mainFB;
        {
            std::array<VkImageView, 2> views{colorView, depthView};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fbci.renderPass = mainRP;
            fbci.attachmentCount = static_cast<uint32_t>(views.size());
            fbci.pAttachments = views.data();
            fbci.width = WIDTH;
            fbci.height = HEIGHT;
            fbci.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fbci, nullptr, &mainFB));
        }

        // 6. Descriptors & Pipeline Layout
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = static_cast<uint32_t>(bindings.size());
        dslci.pBindings = bindings.data();
        VkDescriptorSetLayout dsl;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout pipelineLayout;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pipelineLayout));

        // 7. Graphics Pipelines (Shadow & PBR)
        VkShaderModule shadowVertMod = createShaderModule(device, readBinaryFile(shaderDir + "/shadow.vert.spv"));
        VkShaderModule pbrVertMod = createShaderModule(device, readBinaryFile(shaderDir + "/pbr.vert.spv"));
        VkShaderModule pbrFragMod = createShaderModule(device, readBinaryFile(shaderDir + "/pbr.frag.spv"));

        VkVertexInputBindingDescription vibd{};
        vibd.binding = 0;
        vibd.stride = sizeof(Vertex);
        vibd.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        std::array<VkVertexInputAttributeDescription, 2> viad{};
        viad[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
        viad[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)};

        VkPipelineVertexInputStateCreateInfo visci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        visci.vertexBindingDescriptionCount = 1;
        visci.pVertexBindingDescriptions = &vibd;
        visci.vertexAttributeDescriptionCount = static_cast<uint32_t>(viad.size());
        visci.pVertexAttributeDescriptions = viad.data();

        VkPipelineInputAssemblyStateCreateInfo iasci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        dss.depthTestEnable = VK_TRUE;
        dss.depthWriteEnable = VK_TRUE;
        dss.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        // 7a. Shadow Pipeline
        VkPipeline shadowPipeline;
        {
            VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
            stage.module = shadowVertMod;
            stage.pName = "main";

            VkViewport vp{0, 0, static_cast<float>(SHADOW_SIZE), static_cast<float>(SHADOW_SIZE), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
            VkPipelineViewportStateCreateInfo vpsci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vpsci.viewportCount = 1;
            vpsci.pViewports = &vp;
            vpsci.scissorCount = 1;
            vpsci.pScissors = &sc;

            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_BACK_BIT;
            rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            rs.depthBiasEnable = VK_TRUE;
            rs.depthBiasConstantFactor = 1.5f;
            rs.depthBiasSlopeFactor = 1.75f;
            rs.lineWidth = 1.0f;

            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cbs.attachmentCount = 0;

            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = 1;
            gpci.pStages = &stage;
            gpci.pVertexInputState = &visci;
            gpci.pInputAssemblyState = &iasci;
            gpci.pViewportState = &vpsci;
            gpci.pRasterizationState = &rs;
            gpci.pMultisampleState = &msaa;
            gpci.pDepthStencilState = &dss;
            gpci.pColorBlendState = &cbs;
            gpci.layout = pipelineLayout;
            gpci.renderPass = shadowRP;
            gpci.subpass = 0;
            VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &shadowPipeline));
        }

        // 7b. Main PBR Pipeline
        VkPipeline pbrPipeline;
        {
            std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = pbrVertMod;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = pbrFragMod;
            stages[1].pName = "main";

            VkViewport vp{0, 0, static_cast<float>(WIDTH), static_cast<float>(HEIGHT), 0.0f, 1.0f};
            VkRect2D sc{{0, 0}, {WIDTH, HEIGHT}};
            VkPipelineViewportStateCreateInfo vpsci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vpsci.viewportCount = 1;
            vpsci.pViewports = &vp;
            vpsci.scissorCount = 1;
            vpsci.pScissors = &sc;

            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_BACK_BIT;
            rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            rs.lineWidth = 1.0f;

            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
            VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cbs.attachmentCount = 1;
            cbs.pAttachments = &cba;

            VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gpci.stageCount = static_cast<uint32_t>(stages.size());
            gpci.pStages = stages.data();
            gpci.pVertexInputState = &visci;
            gpci.pInputAssemblyState = &iasci;
            gpci.pViewportState = &vpsci;
            gpci.pRasterizationState = &rs;
            gpci.pMultisampleState = &msaa;
            gpci.pDepthStencilState = &dss;
            gpci.pColorBlendState = &cbs;
            gpci.layout = pipelineLayout;
            gpci.renderPass = mainRP;
            gpci.subpass = 0;
            VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pbrPipeline));
        }

        // 8. Build Procedural 3D Meshes
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        MeshSlice floorMesh = appendPlane(vertices, indices, 32.0f);
        MeshSlice pedestalBase = appendCylinder(vertices, indices, 2.2f, 0.35f, 64);
        MeshSlice pedestalTop = appendCylinder(vertices, indices, 1.65f, 0.22f, 64);
        MeshSlice knotMesh = appendTorusKnot(vertices, indices, 0.42f, 0.14f, 2, 3, 240, 28);
        MeshSlice outerRing = appendTorus(vertices, indices, 2.15f, 0.085f, 96, 24);
        MeshSlice innerRing = appendTorus(vertices, indices, 1.68f, 0.065f, 84, 24);
        MeshSlice sphereMesh = appendSphere(vertices, indices, 1.0f, 36, 48);
        MeshSlice pillarMesh = appendBox(vertices, indices, 0.28f, 1.8f, 0.28f);

        VkBuffer vb, ib;
        VkDeviceMemory vbMem, ibMem;
        VkDeviceSize vbSize = vertices.size() * sizeof(Vertex);
        VkDeviceSize ibSize = indices.size() * sizeof(uint32_t);
        createBuffer(device, physDev, vbSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, vb, vbMem);
        createBuffer(device, physDev, ibSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ib, ibMem);
        void* ptr = nullptr;
        vkMapMemory(device, vbMem, 0, vbSize, 0, &ptr);
        std::memcpy(ptr, vertices.data(), vbSize);
        vkUnmapMemory(device, vbMem);
        vkMapMemory(device, ibMem, 0, ibSize, 0, &ptr);
        std::memcpy(ptr, indices.data(), ibSize);
        vkUnmapMemory(device, ibMem);

        // 9. UBO, Staging Readback Buffer & Descriptor Set
        VkBuffer uboBuf, readbackBuf;
        VkDeviceMemory uboMem, readbackMem;
        createBuffer(device, physDev, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, uboBuf, uboMem);
        VkDeviceSize frameBytes = static_cast<VkDeviceSize>(WIDTH) * HEIGHT * 4;
        createBuffer(device, physDev, frameBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, readbackBuf, readbackMem);

        SceneUBO* uboMapped = nullptr;
        vkMapMemory(device, uboMem, 0, sizeof(SceneUBO), 0, reinterpret_cast<void**>(&uboMapped));
        uint8_t* frameMapped = nullptr;
        vkMapMemory(device, readbackMem, 0, frameBytes, 0, reinterpret_cast<void**>(&frameMapped));

        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
        poolSizes[1] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        dpci.pPoolSizes = poolSizes.data();
        VkDescriptorPool descPool;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool));

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet descSet;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &descSet));

        VkDescriptorBufferInfo dbi{uboBuf, 0, sizeof(SceneUBO)};
        VkDescriptorImageInfo dii{shadowSampler, shadowView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dbi, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, nullptr, nullptr};
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        // 10. Command Pool & Fence
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = graphicsFamily;
        VkCommandPool cmdPool;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));

        // 11. Open FFmpeg Pipe to encode 1080p 60fps H.264 MP4 directly
        std::string ffmpegCmd =
            "ffmpeg -y -f rawvideo -pix_fmt rgba -s 1920x1080 -r 60 -i - "
            "-c:v libx264 -pix_fmt yuv420p -crf 16 -preset medium \"" + outputVideo + "\"";
        FILE* pipe = _popen(ffmpegCmd.c_str(), "wb");
        if (!pipe) throw std::runtime_error("Failed to open ffmpeg pipe");

        std::cout << "[Render] Rendering " << TOTAL_FRAMES << " frames at "
                  << WIDTH << "x" << HEIGHT << " (" << FPS << " fps)...\n";

        struct DrawItem {
            MeshSlice mesh;
            PushConstants pc;
        };

        for (uint32_t frame = 0; frame < TOTAL_FRAMES; ++frame) {
            float t = static_cast<float>(frame) / static_cast<float>(FPS);
            float phase = (static_cast<float>(frame) / static_cast<float>(TOTAL_FRAMES)) * 2.0f * PI;

            // Cinematic orbiting camera with gentle vertical wave
            float camAngle = phase - 0.5f;
            float camRadius = 7.4f + 0.8f * std::sin(phase * 2.0f);
            float camY = 3.1f + 0.9f * std::sin(phase + 0.4f);
            Vec3 camPos{camRadius * std::cos(camAngle), camY, camRadius * std::sin(camAngle)};
            Vec3 camTarget{0.0f, 2.15f, 0.0f};

            Mat4 view = lookAt(camPos, camTarget, {0, 1, 0});
            Mat4 proj = perspectiveVK(46.0f * PI / 180.0f, static_cast<float>(WIDTH) / HEIGHT, 0.1f, 80.0f);

            // Key directional light
            Vec3 dirLightPos{7.5f, 11.0f, 6.0f};
            Mat4 lightView = lookAt(dirLightPos, {0, 1.5f, 0}, {0, 1, 0});
            Mat4 lightProj = orthoVK(-9.5f, 9.5f, -9.5f, 9.5f, 1.0f, 30.0f);

            uboMapped->viewProj = proj * view;
            uboMapped->lightViewProj = lightProj * lightView;
            uboMapped->camPosTime = {camPos.x, camPos.y, camPos.z, t};
            Vec3 lDir = normalize(dirLightPos);
            uboMapped->dirLightDir = {lDir.x, lDir.y, lDir.z, 3.2f};
            uboMapped->dirLightColor = {1.0f, 0.96f, 0.90f, 1.0f};

            // 3 Orbiting colored point lights
            Vec3 pPos[3] = {
                {3.6f * std::cos(phase * 2.0f), 2.3f + 0.6f * std::sin(phase * 3.0f), 3.6f * std::sin(phase * 2.0f)},
                {3.2f * std::cos(-phase * 2.0f + 2.1f), 2.8f + 0.5f * std::cos(phase * 2.0f), 3.2f * std::sin(-phase * 2.0f + 2.1f)},
                {2.8f * std::cos(phase + 4.2f), 1.4f + 0.4f * std::sin(phase * 4.0f), 2.8f * std::sin(phase + 4.2f)}
            };
            Vec4 pCol[3] = {
                {0.15f, 0.85f, 1.00f, 16.0f}, // Cyan
                {1.00f, 0.42f, 0.12f, 16.0f}, // Warm Amber
                {0.85f, 0.25f, 1.00f, 14.0f}  // Magenta
            };
            for (int i = 0; i < 3; ++i) {
                uboMapped->pointLightPos[i] = {pPos[i].x, pPos[i].y, pPos[i].z, 1.0f};
                uboMapped->pointLightColor[i] = pCol[i];
            }

            // Build scene draw list
            std::vector<DrawItem> items;
            items.reserve(32);

            // Floor
            items.push_back({floorMesh, {Mat4::identity(), {0.07f, 0.08f, 0.10f, 0.15f}, {0.28f, 0, 0, 0}}});

            // Two-tier dark brushed titanium pedestal
            items.push_back({pedestalBase, {translate({0, 0.175f, 0}), {0.14f, 0.16f, 0.20f, 0.88f}, {0.22f, 0, 0, 0}}});
            items.push_back({pedestalTop, {translate({0, 0.46f, 0}), {0.82f, 0.64f, 0.26f, 0.96f}, {0.18f, 0, 0, 0}}});

            // Central spinning Gold Torus Knot
            Mat4 knotM = translate({0, 2.35f, 0}) * rotateY(phase * 2.0f) * rotateX(phase);
            items.push_back({knotMesh, {knotM, {0.98f, 0.78f, 0.30f, 0.98f}, {0.14f, 0, 0, 0}}});

            // Outer Gyroscope Ring (Brushed Chrome)
            Mat4 outerM = translate({0, 2.35f, 0}) * rotateZ(phase + 0.4f) * rotateX(0.65f * std::sin(phase));
            items.push_back({outerRing, {outerM, {0.88f, 0.90f, 0.94f, 0.98f}, {0.12f, 0, 0, 0}}});

            // Inner Gyroscope Ring (Polished Copper)
            Mat4 innerM = translate({0, 2.35f, 0}) * rotateX(phase * 2.0f + 0.8f) * rotateY(-phase);
            items.push_back({innerRing, {innerM, {0.95f, 0.48f, 0.32f, 0.96f}, {0.16f, 0, 0, 0}}});

            // Central Chrome Core Sphere
            Mat4 coreM = translate({0, 2.35f, 0}) * scale({0.36f, 0.36f, 0.36f});
            items.push_back({sphereMesh, {coreM, {0.92f, 0.95f, 1.0f, 1.0f}, {0.06f, 0.04f, 0.08f, 0.14f}}});

            // 6 Satellite PBR Spheres orbiting in a ring
            for (int i = 0; i < 6; ++i) {
                float a = phase + i * (2.0f * PI / 6.0f);
                float r = 3.25f;
                float y = 0.85f + 0.35f * std::sin(phase * 2.0f + i * 1.047f);
                Mat4 m = translate({r * std::cos(a), y, r * std::sin(a)}) * scale({0.28f, 0.28f, 0.28f});
                if (i % 2 == 0) {
                    items.push_back({sphereMesh, {m, {0.95f, 0.72f, 0.25f, 0.95f}, {0.15f, 0, 0, 0}}});
                } else {
                    items.push_back({sphereMesh, {m, {0.12f, 0.48f, 0.92f, 0.15f}, {0.18f, 0, 0, 0}}});
                }
            }

            // 8 Surrounding Architectural Pillars
            for (int i = 0; i < 8; ++i) {
                float a = i * (2.0f * PI / 8.0f) + 0.2f;
                float r = 5.4f;
                Mat4 m = translate({r * std::cos(a), 1.8f, r * std::sin(a)}) * rotateY(-a);
                items.push_back({pillarMesh, {m, {0.16f, 0.18f, 0.23f, 0.75f}, {0.32f, 0, 0, 0}}});
            }

            // 3 Emissive Light Orbs matching the 3 dynamic point lights
            for (int i = 0; i < 3; ++i) {
                Mat4 m = translate(pPos[i]) * scale({0.13f, 0.13f, 0.13f});
                items.push_back({sphereMesh, {m, {1, 1, 1, 0.0f}, {0.2f, pCol[i].x * 4.0f, pCol[i].y * 4.0f, pCol[i].z * 4.0f}}});
            }

            // Record Command Buffer
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

            VkDeviceSize vbOffset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vbOffset);
            vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descSet, 0, nullptr);

            // Pass 1: Shadow Map
            VkClearValue shadowClear{};
            shadowClear.depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo srpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            srpbi.renderPass = shadowRP;
            srpbi.framebuffer = shadowFB;
            srpbi.renderArea = {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}};
            srpbi.clearValueCount = 1;
            srpbi.pClearValues = &shadowClear;
            vkCmdBeginRenderPass(cmd, &srpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
            for (const auto& item : items) {
                vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(PushConstants), &item.pc);
                vkCmdDrawIndexed(cmd, item.mesh.indexCount, 1, item.mesh.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(cmd);

            // Pass 2: Main 1080p PBR Render
            std::array<VkClearValue, 2> mainClears{};
            mainClears[0].color = {{0.025f, 0.032f, 0.055f, 1.0f}};
            mainClears[1].depthStencil = {1.0f, 0};
            VkRenderPassBeginInfo mrpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            mrpbi.renderPass = mainRP;
            mrpbi.framebuffer = mainFB;
            mrpbi.renderArea = {{0, 0}, {WIDTH, HEIGHT}};
            mrpbi.clearValueCount = static_cast<uint32_t>(mainClears.size());
            mrpbi.pClearValues = mainClears.data();
            vkCmdBeginRenderPass(cmd, &mrpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipeline);
            for (const auto& item : items) {
                vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(PushConstants), &item.pc);
                vkCmdDrawIndexed(cmd, item.mesh.indexCount, 1, item.mesh.firstIndex, 0, 0);
            }
            vkCmdEndRenderPass(cmd);

            // Copy colorImage (already TRANSFER_SRC_OPTIMAL) to staging readback buffer
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {WIDTH, HEIGHT, 1};
            vkCmdCopyImageToBuffer(cmd, colorImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &region);

            VK_CHECK(vkEndCommandBuffer(cmd));

            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
            VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(device, 1, &fence));

            // Stream RGBA frame directly to ffmpeg
            std::fwrite(frameMapped, 1, static_cast<size_t>(frameBytes), pipe);

            if ((frame + 1) % 60 == 0 || frame == 0) {
                std::cout << "[Render] Frame " << (frame + 1) << " / " << TOTAL_FRAMES << "\n";
            }
        }

        int ffRc = _pclose(pipe);
        if (ffRc != 0) {
            throw std::runtime_error("ffmpeg exited with code " + std::to_string(ffRc));
        }

        vkDeviceWaitIdle(device);
        std::cout << "[Done] Saved 1080p 60fps video to: " << outputVideo << "\n";

        // Cleanup
        vkUnmapMemory(device, uboMem);
        vkUnmapMemory(device, readbackMem);
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDescriptorPool(device, descPool, nullptr);
        vkDestroyBuffer(device, uboBuf, nullptr);
        vkFreeMemory(device, uboMem, nullptr);
        vkDestroyBuffer(device, readbackBuf, nullptr);
        vkFreeMemory(device, readbackMem, nullptr);
        vkDestroyBuffer(device, vb, nullptr);
        vkFreeMemory(device, vbMem, nullptr);
        vkDestroyBuffer(device, ib, nullptr);
        vkFreeMemory(device, ibMem, nullptr);
        vkDestroyPipeline(device, shadowPipeline, nullptr);
        vkDestroyPipeline(device, pbrPipeline, nullptr);
        vkDestroyShaderModule(device, shadowVertMod, nullptr);
        vkDestroyShaderModule(device, pbrVertMod, nullptr);
        vkDestroyShaderModule(device, pbrFragMod, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, dsl, nullptr);
        vkDestroyFramebuffer(device, shadowFB, nullptr);
        vkDestroyFramebuffer(device, mainFB, nullptr);
        vkDestroyRenderPass(device, shadowRP, nullptr);
        vkDestroyRenderPass(device, mainRP, nullptr);
        vkDestroySampler(device, shadowSampler, nullptr);
        vkDestroyImageView(device, shadowView, nullptr);
        vkDestroyImageView(device, colorView, nullptr);
        vkDestroyImageView(device, depthView, nullptr);
        vkDestroyImage(device, shadowImg, nullptr);
        vkFreeMemory(device, shadowMem, nullptr);
        vkDestroyImage(device, colorImg, nullptr);
        vkFreeMemory(device, colorMem, nullptr);
        vkDestroyImage(device, depthImg, nullptr);
        vkFreeMemory(device, depthMem, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}

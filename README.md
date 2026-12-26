# C++ + Vulkan 本機 GPU 離線 3D 影片渲染工作流

本專案使用 **C++17 + Vulkan 1.1 + GLSL (SPIR-V) + FFmpeg**，在無需視窗介面的情況下，直接透過本機獨立顯示卡（**NVIDIA GeForce GTX 1060 6GB**）離線渲染 **1920×1080 @ 60fps** 的 3D 動畫影格，並即時透過管線（Pipe）串流給 FFmpeg 壓縮輸出為 H.264 MP4 影片。

---

## 一、環境需求與安裝

本專案於 Windows 10/11 環境開發，透過 `winget` 安裝所需工具鏈：

```powershell
# 1. Vulkan SDK (含 vulkan.h、vulkan-1.lib 與 glslangValidator)
winget install -s winget --id KhronosGroup.VulkanSDK --exact --silent --accept-source-agreements --accept-package-agreements

# 2. WinLibs MinGW-w64 GCC (含 g++ 16.2.0 C++17 編譯器)
winget install -s winget --id BrechtSanders.WinLibs.POSIX.UCRT --exact --silent --accept-source-agreements --accept-package-agreements

# 3. FFmpeg (用於即時編碼 MP4 與混流音訊)
winget install -s winget --id Gyan.FFmpeg --exact --silent --accept-source-agreements --accept-package-agreements

# 4. Microsoft VC++ Redistributable (確保 glslangValidator / Vulkan SDK 工具正常執行)
winget install -s winget --id Microsoft.VCRedist.2015+.x64 --exact --silent --accept-source-agreements --accept-package-agreements
```

---

## 二、專案結構與渲染技術總覽

共用的離線 Vulkan 基礎架構位於 `src/vk_common.hpp`（自動選取 `VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`、建立 1920×1080 RGBA8 離線影像、深度緩衝、Staging Readback Buffer 與 FFmpeg Pipe）。

| 輸出影片 | C++ 原始碼 | 主要著色器 | 規格 | 技術與視覺亮點 |
| :--- | :--- | :--- | :--- | :--- |
| `output_vulkan_3d.mp4` | `src/main.cpp` | `shadow.vert`, `pbr.vert`, `pbr.frag` | 1080p60 / 8s | 基礎展示：Cook-Torrance PBR 金屬幾何、2048×2048 柔邊陰影 |
| `01_raymarched_mandelbulb.mp4` | `src/mandelbulb.cpp` | `fullscreen.vert`, `mandelbulb.frag` | 1080p60 / 6s | 純 GPU SDF 光線步進、動態次方碎形、AO 與軟陰影 |
| `02_cyber_ocean_sun.mp4` | `src/cyber_ocean.cpp` | `ocean.vert`, `ocean.frag`, `sky.frag` | 1080p60 / 6s | 220×220 動態海浪地形、Fresnel 反射與霓虹復古落日 |
| `03_gpu_particle_galaxy.mp4` | `src/particle_galaxy.cpp` | `galaxy.comp`, `galaxy.vert`, `galaxy.frag` | 1080p60 / 6s | **Compute Shader** 驅動 12 萬顆 3D 螺旋星系疊加粒子 |
| `04_bioluminescent_jellyfish.mp4` | `src/jellyfish.cpp` | `deep_sea_bg.frag`, `jelly.vert/frag`, `plankton.vert/frag` | 1080p60 / 7s | 無縫循環：深海發光水母有機收縮、觸手流體波與 4,000 浮游粒子 |
| `05_blood_microcirculation.mp4` | `src/blood_flow.cpp` | `vessel.vert/frag`, `rbc.vert/frag`, `plasma.vert` | 1080p60 / 7s | 無縫循環：**GPU Instancing** 240 顆雙凹紅血球、微絨毛白血球與無限平鋪曲折血管 |
| `05_blood_microcirculation_audio.mp4` | `src/blood_flow.cpp` + `blood_audio_synth.cpp` | 同上 | 1080p60 / 7s | 含 7 秒無縫循環心跳與氛圍配樂 |
| `05_blood_microcirculation_30s_audio.mp4` | `src/blood_flow.cpp` + `blood_audio_synth.cpp` | 同上 | 1080p60 / 30s | 30 秒無限平鋪血管＋8 小節 `Dm9→BbMaj7→FMaj9→Cadd9` 心跳配樂 |
| `06_icosahedral_capsid_assembly.mp4` | `src/capsid_assembly.cpp` | `shadow.vert`, `pbr.vert`, `capsid_pbr.frag` | 1080p60 / 7s | 無縫循環：20 個三聚體 α-螺旋蛋白與 12 支棘蛋白的二十面體對稱自組裝 |
| `07_mycelium_nutrient_network.mp4` | `src/mycelium_network.cpp` | `mycelium.vert/frag`, `spore.vert` | 1080p60 / 7s | 無縫循環：5,774 段 3D 地下菌絲網路與沿菌絲流動的養分粒子 |
| `08_neural_synapse_impulses.mp4` | `src/neural_network.cpp` | `neuron.vert/frag`, `synapse_spark.vert` | 1080p60 / 10s | 無縫循環：60 顆大腦神經元（15,774 段纖維）與追焦金黃色神經衝動 |
| `09_dna_double_helix.mp4` | `src/dna_helix.cpp` | `shadow.vert`, `pbr.vert`, `capsid_pbr.frag` | 1080p60 / 7s | 無縫循環：DNA 雙螺旋骨架、50 組鹼基對與 PBR 陰影無限攀升 |
| `10_coral_reef_bioluminescence.mp4` | `src/coral_reef.cpp` | `coral.vert/frag`, `bubble.vert` | 1080p60 / 7s | 無縫循環：珊瑚礁從日光焦散過渡到夜晚 GFP 生物螢光 |
| `11_deep_sea_submersible_ecosystem.mp4` | `src/deep_sea_submersible.cpp` | `sub_sky.frag`, `sub_shadow.vert`, `sub_scene.vert/frag`, `sub_particle.vert/frag` | 1080p60 / 12s | 無縫循環：深海潛水艇雙光束探照燈（體積光＋陰影）、Zoom In/Out 與全海域 680 株管蟲／160 條深海魚 |
| `12_systemic_blood_circulation.mp4` | `src/systemic_circulation.cpp` + `systemic_audio_synth.cpp` | `sys_vessel.vert/frag`, `sys_valve.vert/frag`, `sys_cell.vert/frag`, `sys_extra.vert/frag`, `sys_particle.vert/frag` | 1080p60 / 45s | 五幕式體循環解剖敘事：左心室肉柱與主動脈瓣噴射、4 級 Y 字動脈分叉分流、微透明微血管內皮透視外側立體組織細胞（含細胞核）與紅血球捲曲雙凹變形及 O₂ 擴散變色、14 秒靜脈慢速匯流與靜脈瓣、右心房穿過三尖瓣與 36 條白色腱索入右心室 |
| `13_complete_blood_circulation_loop.mp4` | `src/complete_circulation_loop.cpp` + `complete_circulation_audio.cpp` | 同上 | 1080p60 / 75s | **無縫循環完整雙循環（體循環＋肺循環）**：串聯四心腔與四大心臟瓣膜（主動脈瓣、三尖瓣、肺動脈瓣、二尖瓣）＋兩處微透明微血管床（體微血管外側立體組織細胞放氧、肺微血管外側隨呼吸律動的立體肺泡囊群吸氧變回鮮紅），尾幀無縫閉合接回第 0 幀左心室 |

---

## 三、線上互動教材（WebGL2）

與影片同源的瀏覽器互動版，單檔 HTML、零外部依賴，支援滑鼠與觸控（單指旋轉、雙指縮放）：

- [神經元與突觸傳導 3D 互動](https://chihhsiangchien.github.io/vulkan-3d-video/08_neural_synapse_interactive.html)（`08_neural_synapse_interactive.html`）：跟隨衝動／自由觀察／突觸間隙三種視角，點擊標籤看樹突匯聚、軸丘整合、蘭氏結跳躍傳導與突觸化學傳遞，附即時膜電位圖。可用網址參數預設狀態，例如 `?cam=synapse&paused=1&u=0.85`。
- 雙循環的課堂互動版使用首頁的[紅血球快遞員（3D 血液循環遊戲）](https://chihhsiangchien.github.io/hemoglobin-express/)；本 repo 的 `13_complete_blood_circulation_interactive.html` 為與 13 號影片同源的原型，保留供對照。

---

## 四、標準編譯與渲染工作流

### 1. 設定環境變數（PowerShell）

```powershell
$VULKAN_SDK = "C:\VulkanSDK\1.4.370.0"
$env:Path = "$VULKAN_SDK\Bin;" + [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
```

### 2. 編譯 GLSL 著色器為 SPIR-V (`.spv`)

```powershell
& "$VULKAN_SDK\Bin\glslangValidator.exe" -V shaders/<shader_name> -o shaders/<shader_name>.spv
```

### 3. 編譯 C++ Vulkan 渲染器

```powershell
g++ -std=c++17 -O3 src/<scene>.cpp -I"$VULKAN_SDK\Include" -L"$VULKAN_SDK\Lib" -lvulkan-1 -o <scene>.exe
```

### 4. 執行 GPU 離線渲染與即時 MP4 編碼

渲染器會於每幀透過 `vkCmdCopyImageToBuffer` 將 GPU 畫面複製到 `HOST_VISIBLE` 緩衝區，並直接透過 `_popen` 寫入 FFmpeg：

```powershell
.\<scene>.exe <output_video.mp4> shaders
```

> 若為 `blood_flow.exe`，可額外傳入第三個參數指定秒數（預設 `7.0`），例如 30 秒版本：
> ```powershell
> .\blood_flow.exe 05_blood_microcirculation_30s_raw.mp4 shaders 30.0
> ```

### 5. （選用）合成無縫循環音訊並混流

```powershell
g++ -std=c++17 -O3 src/blood_audio_synth.cpp -o blood_audio_synth.exe
.\blood_audio_synth.exe blood_loop_30s.wav 30.0
ffmpeg -y -i 05_blood_microcirculation_30s_raw.mp4 -i blood_loop_30s.wav -c:v copy -c:a aac -b:a 256k -shortest 05_blood_microcirculation_30s_audio.mp4
```

> 若為 `12_systemic_blood_circulation.mp4`（45 秒五幕式體循環，含 Gemini `lyria-4` 生成配樂）：
> ```powershell
> g++ -std=c++17 -O3 src/systemic_circulation.cpp -I"$VULKAN_SDK\Include" -L"$VULKAN_SDK\Lib" -lvulkan-1 -o systemic_circulation.exe
> .\systemic_circulation.exe 12_systemic_blood_circulation_raw.mp4 shaders 45.0
> python src/gemini_music_gen.py --model lyria-4 --out 12_gemini_bgm_raw.mp3 --prompt "Purely instrumental cinematic scientific documentary film score, no vocals, 45 seconds, 64 BPM..."
> ffmpeg -y -i 12_systemic_blood_circulation_raw.mp4 -i 12_gemini_bgm_raw.mp3 -filter_complex "[1:a]atrim=0:45.0,afade=t=in:st=0:d=0.45,afade=t=out:st=44.10:d=0.90,loudnorm=I=-14:TP=-1.5:LRA=11[aout]" -map 0:v -map "[aout]" -c:v copy -c:a aac -b:a 256k -shortest 12_systemic_blood_circulation.mp4
> ```
>
> 若為 `13_complete_blood_circulation_loop.mp4`（75 秒無縫循環：體循環＋肺循環完整雙循環，含 Gemini `lyria-4` 無縫交疊配樂）：
> ```powershell
> g++ -std=c++17 -O3 src/complete_circulation_loop.cpp -I"$VULKAN_SDK\Include" -L"$VULKAN_SDK\Lib" -lvulkan-1 -o complete_circulation_loop.exe
> .\complete_circulation_loop.exe 13_complete_blood_circulation_loop_raw.mp4 shaders 75.0
> python src/gemini_music_gen.py --model lyria-4 --out 13_gemini_bgm_raw.mp3 --prompt "Purely instrumental cinematic nature and science documentary film score, no vocals, 80 seconds, 64 BPM..."
> ffmpeg -y -i 13_complete_blood_circulation_loop_raw.mp4 -i 13_gemini_bgm_raw.mp3 -filter_complex "[1:a]atrim=start=3.5:end=78.5,asetpts=PTS-STARTPTS[body];[1:a]atrim=start=0.0:end=3.5,asetpts=PTS-STARTPTS[head];[body][head]acrossfade=d=3.5:c1=qsin:c2=qsin,loudnorm=I=-14:TP=-1.5:LRA=11[aout]" -map 0:v -map "[aout]" -c:v copy -c:a aac -b:a 256k -shortest 13_complete_blood_circulation_loop.mp4
> ```

---

## 五、無縫循環（Seamless Loop）實作原則

為了確保影片在播放器開啟循環模式時，**尾幀接回首幀完全不跳動、無爆音**：

1. **時間相位歸一化**：定義 `u = frame / TOTAL_FRAMES ∈ [0, 1)`、`phase = 2π * u`。
2. **整數倍頻率**：所有攝影機繞行、Zoom 推拉、物件自轉、Vertex 波浪與粒子閃爍皆使用 `sin(k * phase)` / `cos(k * phase)`（`k` 為整數），確保 `frame = TOTAL_FRAMES` 與 `frame = 0` 狀態完全一致。
3. **週期性空間平鋪**：在無限穿梭場景（如 `blood_flow.cpp`）中，場景中心線與細胞位置皆對單一週期 `L` 取餘數，並在 `vessel.vert` 依 `floor(-camZ / L) * L` 平移管壁網格，避免飛出邊界。
4. **取樣級無縫音訊**：`blood_audio_synth.cpp` 將所有和弦、旋律、心跳與流體雜訊諧波的頻率量化為 `1 / DURATION` Hz 的整數倍，使 `t = DURATION` 與 `t = 0` 的波形與斜率完全連續，無需淡入淡出。

# AGENTS.md — VulkanMod Hybrid Path Tracer Guardrails

> Read this first before changing lighting, shaders, Vulkan barriers, formats, or native upscaler code.
> Deep reference: [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md).

## 1. Repo Scope & Hard Rules

- **Project:** VulkanMod fork for **Minecraft `1.21.11`**, branch `hybrid-path-tracer` (hybrid enabled by default, live-toggleable at runtime).
- **Performance target:** `70+ FPS @ 3440×1440` on RTX 2070 Super (`RENDER_SCALE = 0.5` → `1720×720` internal).
- **Upscalers:** Pure-FOSS AMD FSR 3.1.4 core (`libvulkanmod_upscaler.so` on Linux x64, `vulkanmod_upscaler.dll` on Windows x64; default). Optional external dynamic DLSS plugin (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`, built only with `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`, **never** bundled in the JAR; auto-discovered from `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`).
- **Hard constraints:**
  - **NEVER** edit the sibling `Radiante/` checkout (read-only external SDK source).
  - **NEVER** delete `native/upscaler/build/`.
  - **NEVER** run two `./gradlew runClient` instances concurrently (shared `run/` world lock & GPU contention).
  - **ALWAYS** commit with a valid GPG signature (`git commit -S`, `commit.gpgsign=true`); never use `--no-gpg-sign`.
  - **NEVER** break the Overworld (`dimMode == 0`) **0% cave light-leak invariant** (`benchScene=cave_leak`).
  - CLI `-Dvulkanmod.hybrid.*` flags override `vulkanmod_settings.json` (`Options -> Path Tracing` UI).

## 2. Lighting Pipeline & Zero-Cost Performance Guardrails

```text
2-Cascade Amortized D16_UNORM CSM (4096² near + 2048² far every 4f + conditional 1024² colored
    + instanced shadow_proxy.vsh, depth-only shadow_terrain_solid.vsh)
  → MrtGbuffer (1720×720: gAlbedo, gNormalMat[0/1], gMotion [+STORAGE_BIT], gEmissive, gDepth)
  → Pre-Window A 1a (ATMO_LUTS):
      atmo_skyview.comp (dirty-rebuilt trans/multiscat)
  → Pre-Window A 1b (ATMO_LUTS):
      cloud_prep.comp (unified 512² cloudCoverageMap R16F + 512² beerShadowMap RGBA8)
      | atmo_env_oct.comp (leaves skyCloudEnvLUT in GENERAL for Window A pre-barrier, readInFragment = true)
  → Window A (1 batched pre-barrier incl. merged AS_BUILD→COMPUTE|FRAGMENT & prior ResetEvent2, NO barriers between dispatches):
      restir_di_temporal.comp | froxel_inject.comp
      | block_fog_volume_update.comp | sharc_update.comp | cloud_raymarch.comp
      | atmo_aerial_lut.comp | hiz_build_p1.comp + spec_tile_classify.comp
      → SetEvent2(winAEvent) → irc_update.comp (spans Window A tail + Window B!)
  → Window B (WaitEvents2(winAEvent) split-barrier; ircVolume stays GENERAL):
      direct_lighting.comp | froxel_raymarch.comp | block_fog_march.comp
      | cloud_temporal_resolve.comp | sharc_resolve.comp | hiz_build_p2.comp
  → Post-Window B batched barrier (readInFragment = true for ircVolume, froxelAccum,
      aerialPerspectiveLUT, outCloud, outCloudMeta, skyCloudEnvLUT)
  → diffuse_gi_dda.comp (half-res) → gi_prefilter.comp (half-res)
  → svgf_temporal.comp → 3× svgf_atrous.comp (step = 1, 2, 5 via 1 unified pipeline)
  → rt_specular_half.comp → specular_denoise.comp
  → volumetric_composite.comp (writes hdrColor + reactive alpha + depthR32f + sky/cloud gMotion)
  → TranslucentPassManager (single-pass dual-source blend onto hdrColor; VTextureSelector 0..14 / 16)
  → ForwardEntityPassManager (deferred blended/emissive entities, overlays, glint, sign text, translucent particles onto hdrColor + gDepth via targetSignature == 3)
  → UpscalerManager (extract_reactive.comp R8_UNORM + FSR3 / DLSS / upscale_fallback → 3440×1440)
  → RainParticleManager (rain_sim.comp + rain_streak/rain_splash_* indirect draws onto upscaledHdr)
  → Native-Res 1st-Person Hand Pass (renderItemInHand onto upscaledHdr + handDepth via targetSignature == 3)
  → PostProcessManager (5-pass Bloom from upscaledHdr via 2 pipelines + exposure_adapt.comp + tonemap_present.fsh) + HUD
```

- **Window A / B overlap invariants (`HybridWorldRenderer.java`):**
  - `winAEvents[frame]` (`VK_EVENT_CREATE_DEVICE_ONLY_BIT_KHR`) **MUST** be reset via `vkCmdResetEvent2KHR` **before** Window A's pre-barrier so the pre-barrier formally orders the reset before `vkCmdSetEvent2KHR` / `vkCmdWaitEvents2KHR`. Window A's pre-barrier also merges `AS_BUILD → COMPUTE | FRAGMENT` (`consumePendingAsReadBarrier()`), eliminating any mid-Window A barrier.
  - `irc_update.comp` is dispatched immediately **after** `vkCmdSetEvent2KHR(winAEvent)` with `ircVolume` in `VK_IMAGE_LAYOUT_GENERAL`, so `vkCmdWaitEvents2KHR(winAEvent)` (using the exact same `VkDependencyInfoKHR`) starts Window B without draining `irc_update.comp` (true A+B overlap).
  - `atmo_env_oct.comp` leaves `skyCloudEnvLUT` in `GENERAL` so it piggybacks on Window A's pre-barrier with `readInFragment = true` (zero extra barrier).
  - `diffuse_gi_dda.comp` reads **`sunIrradiance`**, **`blockIrradiance`**, **`ircVolume`**, and **`skyCloudEnvLUT`**.
  - The post-Window B batched barrier **MUST** pass `readInFragment = true` for `ircVolume`, `froxelAccum`, `aerialPerspectiveLUT`, `outCloud`, `outCloudMeta`, and `skyCloudEnvLUT` because `TranslucentPassManager` samples them in the fragment stage. WAR barriers (`VulkanImage.srcStageForLayout`, `LightGridManager`, `ShadowMap`) **MUST** include `VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR` because `rain_streak.vsh` samples lighting/volume resources in the vertex stage.
  - `cloud_halfres.comp` has been deleted; volumetric clouds run split across Window A (`cloud_raymarch.comp`) and Window B (`cloud_temporal_resolve.comp`).
  - **DO NOT** insert barriers between dispatches inside Window A or Window B, and do not reorder passes carelessly — doing so forfeits the `-19%..-26%` GPU wall-time gain.
- **Frame pacing, stutter prevention & RT AS invariants:**
  - `Renderer.beginFrame()` runs Reflex-style adaptive JIT pacing (`-Dvulkanmod.lowLatencyPacing=false` to disable) + post-fence `GLFW.glfwPollEvents()` before `vkAcquireNextImageKHR` (zero mouse-vs-`DeltaTracker` phase desync; do **not** call `glfwPollEvents()` after `vkAcquireNextImageKHR`).
  - `UploadManager.submitUploads(!HybridConfig.useRtAsyncBuild())` uses GPU semaphores on the default graphics path; `StagingBuffers.rotateOverflow()` rotates pooled 64 MiB buffers instead of calling `flushCmds()`; `SwapChain` prefers `VK_PRESENT_MODE_FIFO_RELAXED_KHR` when VSync is ON.
  - `SectionGraph.scheduleRebuilds()` is budgeted (`16` sections / `1.8 ms`/frame); `AreaBuffer` grows by `+50%` (capped `16 MiB`); `VkCommandEncoder` pools `VkRenderPass` (2-slot stack); `PipelineState` uses mutable `SCRATCH_STATE` lookup (copied only on cache miss).
  - `SectionBlasPool` radius-gates BLAS builds & `blasChangeGen` to `RT_RADIUS_CHUNKS + 1`, uses `32 MiB` pages matching VMA `preferredLargeHeapBlockSize`, batches compaction query readbacks (`Math.max(2, framesNum)` sync age), and uses a `4096`-slot async deferred-destroy ring.
  - `TlasBuilder` caches the terrain instance prefix per ring slot and pads quantized entity tails with **active degenerate** instances (`entityBoxBlasDevAddr`, `mask = 0`, zero scale — never `ref == 0` inactive instances, which violate `MODE_UPDATE_KHR` transition rules).
- **How to improve lighting WITHOUT increasing GPU/CPU cost:**
  - Prefer BRDF / phase function / weighting / reprojection / reservoir math fixes, reusing already-bound textures/SSBOs, or redistributing existing sample budgets.
  - Avoid adding new compute passes, new full-res raymarches, extra A-Trous/Bloom passes, or widening `B10G11R11_UFLOAT_PACK32` targets to `RGBA16F`.
  - Always compare steady-state per-pass timings via `GpuPassProfiler` (`-Dvulkanmod.hybrid.benchLogFrames=true`, **`22` passes / `44` queries per frame-in-flight** incl. `RT_AS_BUILD`, `TLAS_BUILD`, `ATMO_LUTS`, `WINDOW_A`, `WINDOW_B`, `RT_SPECULAR`, `CLOUD_MARCH`, `CLOUD_RESOLVE`, `RAIN_SIM`, `RAIN_RENDER`) or the in-game Performance Metrics HUD (`Alt+F9` / `Alt+Shift+F9`, `render/profiling/hud/*`, batched 1-draw-call `RenderPipelines.GUI` `QUADS`, optional `VK_EXT_memory_budget`, auto-suppressed in `benchScene`/`autoScreenshot`). `ATMO_LUTS` wraps Pre-Window A 1a + 1b outside `DIRECT_LIGHT`; `CLOUD_MARCH`/`CLOUD_RESOLVE` are opt-in via `-Dvulkanmod.hybrid.profileAtmoDetail=true`.

## 3. Non-Negotiable Format, Alpha & Bit-Packing Contracts

| Resource | Exact Format | Critical Contract |
| --- | --- | --- |
| `gAlbedo` | `R8G8B8A8_UNORM` | `.rgb` = sRGB albedo × vertex color; `.a` = alpha × fade |
| `gNormalMat` | `R16G16B16A16_SFLOAT` (`[0/1]`) | Ping-ponged (double-buffered for `extract_reactive.comp` disocclusion wake). `.rgb` = unit world normal; `.a = float(matId) + clamp(skyLightNorm, 0, 1) * (15/16)` (`matId 1..15`, `0` = particles, `8` = organic entity, `9` = `MAT_ENTITY_METAL` metallic entity/armor in opaque G-Buffer) |
| `gMotion` | `R16G16_SFLOAT` | Unjittered `currUV - prevUV` (`prevUV = currUV - gMotion.xy`). Enables `VK_IMAGE_USAGE_STORAGE_BIT` when supported so `volumetric_composite.comp` writes unjittered sky/cloud motion directly |
| `gEmissive` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** (`.a = emissionStrength`) |
| `uVoxelOccupancy` | `R32_UINT` (`128³`) | bits `28..31` = `vtype 0..8`; bits `0..23` = 1/16 sub-voxel AABB (`vtype 5/6`) or `2×2×2` octant mask (`vtype 8 = PARTIAL_OCTANT`); for `vtype 3` (`TRANSPARENT`), bit `0` = water tag (`FULL_AABB \| 1` from `VoxelBlockClassifier`, masked in `voxel_upload_section.comp`, read via `isVoxelWaterOcc(occ)`) |
| `uVoxelAlbedoEmit` | `R8G8B8A8_UNORM` (`128³`) | Linear RGB + `emission / 15.0` (NOT `RGBA16F`) |
| `uVoxelSupermask` | `R32_UINT` (`32³`) | bits `0..8` = present `vtype` mask (`bit 0` = any non-air except `vtype 3`, `bit 8` = `PARTIAL_OCTANT`); **`nonAirCount << 16u`** (NOT `<< 8u`) |
| `DynamicLightsBuf` / `EntityCapsulesBuf` | Ring-buffered `HOST_MEM` SSBO (`1552 B` / `1040 B`) | Owned by `DynamicEntityLightManager`: up to `32` dynamic entity lights (held items, burning/self-lit mobs, near-field mob eyes, iridescent enchanted gear, vanilla-tempo `10 rad/s` shimmering XP orbs) + `32` analytical entity occlusion capsules; `DYN_LIGHT_FLAG_PLAYER_HELD \| DYN_LIGHT_FLAG_ENTITY_EMITTER` skip `RT_MASK_ENTITY` self-shadowing in `direct_lighting.comp` |
| `HybridEntityCam` UBO | `11200 B` (`< 12 KiB`) | Per-frame entity camera + `192` affine `currToPrev` `ModelPartMotionTracker` limb slots (`SLOT_FIRST_FRAME = 253`, `SLOT_STATIC_BLOCK_ENTITY = 254`) + `MovingEntityTracker` (`32` fallback slots) + `HybridPartSelfLit` / `HybridPartMetal` bitsets |
| `SectionVertexMetaBuffer` / `TlasBuilder` | `16384` terrain slots / `512` entity OBBs | `INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFF` (never collides with `RT_ENTITY_INDEX_BIT = 0x00800000`); `EntityPartProxyCollector` captures articulated `ModelPart.Cube` OBBs + 1st-person player + offscreen mobs (`MASK_COLORED_GLASS` for translucent Slimes) into post-GBUFFER 0-lag TLAS |
| `blockIrradiance`, `sunIrradiance`, `giDiffuseHalf`, `giPrefilteredHalf`, `blockFogVolume`, `bloomMip0..2/Up0..1` | `B10G11R11_UFLOAT_PACK32` | Unsigned float — **always sanitize NaN/Inf/negatives before `imageStore`** |
| `resState[0/1/Tmp]` | `R16G16B16A16_UINT` | Fixed-point **`Q8.8`** anchored to `lightGridOriginBlock - 64`, compensated via `prevLightGridOriginDelta` (NOT `RGBA32F`) |
| `resStats[0/1/Tmp]` | `R32G32_UINT` | Packed ReSTIR DI stats |
| `distHistory[0/1]` | `R32_SFLOAT` | Camera distance history |
| `ircVolume` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — solid voxels store `alpha = 0.0`; `sampleIrcAirOnly` divides by `.a` to stop 1-block wall leaks |
| `froxelRaw[0/1]`, `froxelAccum` | `R16G16B16A16_SFLOAT` | `128×64×64` froxel grid (`FROXEL_NEAR = 0.5`, `FROXEL_FAR = 320.0`) |
| `BlockFogManager.halfFog` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — `.a` stores marched distance `min(sceneDepth, 32.0)` for depth-aware `2×2` upsample in `volumetric_composite.comp` |
| `SvgfDenoiserManager.moments[0/1]` | `R32G32_SFLOAT` | **MUST stay `RG32F`** (never downgrade to `RG16F`, prevents variance overflow). `svgf_atrous.comp` uses steps `{1, 2, 5}`, 16 B push constant `ivec4(w, h, stepSize, 0)`, bindings `0..3`, `shared f16vec4 sNormMat[100]` |
| `hdrColor` | `R16G16B16A16_SFLOAT` | **`.a` carries the FSR3 reactive mask!** `volumetric_composite.comp` writes `0.0` for opaque terrain and tracked entities (`matId 8u/9u`); `TranslucentPassManager` blends reactive alpha via dual-source blend; `ForwardEntityPassManager` replays deferred blended/emissive entities & translucent particles via `targetSignature == 3` (`fwdFragShaderModule`, `VK_BLEND_OP_MAX` for additive / `ONE, ONE_MINUS_SRC_ALPHA` for alpha blend to preserve/raise `.a`); `extract_reactive.comp` outputs `R8_UNORM` (`0.0` on tracked `matId 8u/9u` interiors, `0.35` on disoccluded entity silhouettes, `0.85` on disoccluded terrain wakes) |
| `handDepth` | `MrtGbuffer.DEPTH_FORMAT` (`D32_SFLOAT`) | Native-res (`displayWidth × displayHeight`) depth attachment owned by `HybridWorldRenderer` for the native-resolution linear-HDR first-person hand pass (`upscaledHdr + handDepth`, `targetSignature == 3`) before `PostProcessManager` (which runs 5-pass Bloom & exposure directly from `upscaledHdr`) |
| `depthR32f` | `R32_SFLOAT` | Written directly by `volumetric_composite.comp` for FSR 3 (no separate `depth_to_r32f.comp` pass) |
| `lunarMap2D` | `R8G8B8A8_UNORM` (`256²`) | One-time procedural lunar albedo/normal map (`atmo_lunar_init.comp`) |
| `transmittanceLUT`, `multiScatLUT` | `R16G16B16A16_SFLOAT` (`256×64`, `32²`) | Hillaire 2020 atmosphere LUTs; dirty-rebuilt on turbidity/ground-albedo change |
| `skyViewLUT`, `skyCloudEnvLUT` | `R16G16B16A16_SFLOAT` (`192×108`, `64×32`) | Per-frame sky-view & octahedral sky/cloud env LUTs; **keep `skyCloudEnvLUT` behind existing cave guards** |
| `aerialPerspectiveLUT` | `R16G16B16A16_SFLOAT` (`32³`) | Camera-frustum aerial perspective volume written in Window A; **gate behind existing cave guards** |
| `cloudCoverageMap` | `R16_SFLOAT` (`512²`) | Per-frame radial-distorted local cloud coverage map written by `cloud_prep.comp` |
| `worleyBubbly3D`, `worleySwirley3D`, `cloudNoise2D` | `R8_UNORM` (`64³`), `R8_UNORM` (`64³`), `RGBA8_UNORM` (`512²`) | One-time procedural cloud noise LUTs: F1 Worley bubbly/swirley curl 3D (`cloud_noise_init.comp`) & 2D multi-channel + Blue Noise `.b` (`cloud_noise_init_2d.comp`) |
| `beerShadowMap` | `R8G8B8A8_UNORM` (`512²`) | Per-frame Beer Shadow Map written by unified `cloud_prep.comp` (`.r` = tighter cumulus transmittance for `cloud_raymarch.comp` crepuscular rays; `.a` = soft elliptical cloud-space penumbra + dual-lobe multi-scattering transmittance with blue-noise dither) |
| `cloudRaw`, `cloudAux`, `cloudHist[0/1]`, `cloudMeta[0/1]` | `RGBA16F`, `RG16F`, `RGBA16F`, `RGBA16F` | Sized dynamically by `HybridConfig.CloudQuality` (`PERFORMANCE`: `1/2` res `2×2` checker, `24` steps, no congestus; `BALANCED`: `1/1` res `2×2` checker, `32` steps, congestus; `HIGH`: `1/1` res `2×2` checker, `48` steps, congestus). `cloudMeta`: `.r=hitKm, .g=pixelAge/20, .b=ambientScatterLuma, .a=disoccFlag` |
| `exposureStateBuffer` | `16 B` SSBO | Owned by `PostProcessManager`. GPU-only reset via `pendingExposureReset` — **NEVER CPU-write while frames are in flight** |
| `Position.a` (vertex) | `INT16` | Smooth 8-bit skyLight: `clamp(float((uint(Position.a) >> 8) & 0xFFu) / 240.0, 0.0, 1.0)` (NOT 4-bit `>> 12 & 0xF`). `_hybridSkyLight` is intentionally unused in primary FS |

Canonical parameter block sizes (defined in `shaders/include/hybrid/params.glsl`, enforced by `ParamWriter.finish(...)` and `ShaderContractTest`):
- `DirectLightManager.PARAMS_BYTES = 512` (`mat4 cloudShadowVP` @ `368`, `vec4 cloudShadowBounds` @ `432`, `mat4 currJitteredVP` @ `448`)
- `GiManager.PARAMS_BYTES = 352`
- `VolumetricManager.PARAMS_BYTES = 544`
- `SvgfDenoiserManager.PARAMS_BYTES = 128`
- `PostProcessManager.PARAMS_BYTES = 48` / `UpscalerManager.PARAMS_BYTES = 48` (`HYBRID_UPSCALER_PARAMS_FIELDS`)
- `RtSpecularManager.PARAMS_BYTES = 384` (`HYBRID_SPECULAR_PARAMS_FIELDS`)
- `SharcRadianceCache.PARAMS_BYTES = 256` (`HYBRID_SHARC_PARAMS_FIELDS`)
- `RainParticleManager.PARAMS_BYTES = 608` (`HYBRID_RAIN_PARAMS_FIELDS`)
- `AtmosphereManager.PARAMS_BYTES = 512` (`HYBRID_ATMOSPHERE_PARAMS_FIELDS`)
- `WeatherSimulationManager.PARAMS_BYTES = 256` (`HYBRID_WEATHER_PARAMS_FIELDS`)

## 4. Occupied Packed UBO / SSBO Slots (DO NOT OVERWRITE)

| Buffer (size) | Offset | Field | Meaning |
| --- | --- | --- | --- |
| `DirectLightParams` (`512 B`) | `188` | `voxelCamOffset.w` | `jitterDeltaX` |
| `DirectLightParams` (`512 B`) | `204` | `lightGridCamOffset.w` | `jitterDeltaY` |
| `DirectLightParams` (`512 B`) | `256` | `prevLightGridOriginDelta` | `.xyz` = origin shift delta for `Q8.8` `resState` reprojection; `.w` (@ `268`) = `(RT_RADIUS_CHUNKS + 1) * 16` RT TLAS radius (blocks) |
| `DirectLightParams` (`512 B`) | `272` | `shadowVP_far` | Far-cascade shadow view-projection (`mat4`) |
| `DirectLightParams` (`512 B`) | `336` | `farShadowCamOffset` | `.xyz = currCam - farCam`, `.w = hasFarCascade` |
| `DirectLightParams` (`512 B`) | `352` | `tlasCamOffset` | `.xyz = currCam - tlasAnchor`, `.w = float(rtFlags)` |
| `DirectLightParams` (`512 B`) | `368` | `cloudShadowVP` | Beer Shadow Map ortho view-projection (`mat4`) |
| `DirectLightParams` (`512 B`) | `432` | `cloudShadowBounds` | `(bsmOriginX, bsmOriginZ, bsmHalfExtent, active)` |
| `DirectLightParams` (`512 B`) | `448` | `currJitteredVP` | Current jittered view-projection for screen-space contact shadows (`mat4`) |
| `AtmosphereParams` (`512 B`) | `320` / `352` | `moonSunLightDirAndInt.w` / `moonRadianceAndEarth` | Phase factor in `moonSunLightDirAndInt.w`; un-phased lunar radiance in `moonRadianceAndEarth.rgb` |
| `AtmosphereParams` (`512 B`) | `416` / `432..495` / `496` | `cloudShadowBounds` / `lightning0..3` / `atmoFlagsAndFrame` | BSM bounds; 4-slot cam-rel lightning pool; `ivec4(dimMode, atmoFlags, frame, 32)` |
| `WeatherParams` (`256 B`) | `96` / `112` / `128` / `144` / `240` | `weatherAxesAndDay` / `l0CoverageAndBlend` / `l0DetailAndSharp` / `l0OpticsAndShadow` / `weatherFlagsAndFrame` | 3-axis weather + day factor; L0 coverage & stratus blend; detail & edge sharpness; extinction/scattering/shadow; flags & frame |
| `GiParams` (`352 B`) | `268` | `worldPhase.w` | `dimMode + clamp(nightVisionScale, 0, 1) * 0.5` |
| `GiParams` (`352 B`) | `320` | `originSecDelta` | Toroidal voxel section origin shift |
| `GiParams` (`352 B`) | `336` | `tlasCamOffset` | `.xyz = currCam - tlasAnchor`, `.w = float(rtFlags)` |
| `VolumetricParams` (`544 B`) | `348` | `voxelCamOffset.w` | `waterSurfaceY` (CPU-resolved world-space water surface Y) |
| `VolumetricParams` (`544 B`) | `364` | `voxelOriginMod.w` | `dimMode \| (fogMode << 4) \| (cloudsEnabled ? 0x100 : 0)` |
| `VolumetricParams` (`544 B`) | `412` | `blockFogFrac.w` | `rainWetness` (`[0, 1]`) |
| `VolumetricParams` (`544 B`) | `416` | `blockFogParams.x` | `BLOCK_FOG_CALIBRATION` (default `40.0`) |
| `VolumetricParams` (`544 B`) | `428` | `blockFogParams.w` | `eyeSkyLight` |
| `VolumetricParams` (`544 B`) | `432` | `envFogColorAndStrength` | `.rgb = shaderFogColor`, `.w = nightVisionScale` |
| `VolumetricParams` (`544 B`) | `448` | `shadowVP_far` | Far-cascade shadow view-projection (`mat4`) |
| `VolumetricParams` (`544 B`) | `512` | `farShadowCamOffset` | `.xyz = currCam - farCam`, `.w = hasFarCascade` |
| `VolumetricParams` (`544 B`) | `528` | `tlasCamOffset` | `.xyz = currCam - tlasAnchor`, `.w = float(rtFlags)` |
| `PostProcessParams` / `UpscalerParams` (`48 B`) | `32..44` | `swapchainFlags` | `ivec4(isSrgbSwapchain, hasSkyLight, dimMode, 0)` (split ownership: `UpscalerManager` for `upscale_fallback.comp`, `PostProcessManager` for `exposure_adapt.comp` / `tonemap_present.fsh`) |
| `TranslucentUB` | — | `VoxelCamOffset.w` | `waterSurfaceY` (CPU-resolved world-space water surface Y) |
| `TranslucentUB` | — | `VoxelOriginMod.w` | `(RT_RADIUS_CHUNKS + 1) * 16` RT TLAS radius (blocks) |
| `TranslucentUB` | — | `TranslucentSunDir4.w` | `isUnderwater` (Snell's window) |
| `TranslucentUB` | — | `TranslucentRenderSize4.w` | `eyeSkyLight` |
| `TranslucentUB` | — | `TranslucentEnvFog4` | `(rgb, nightVisionScale)` |
| `TranslucentUB` | — | `TranslucentEnvMeta4` | `(dimMode, fogMode, hasSkyLight, renderDistBlocks)` |
| `TranslucentUB` | — | `TranslucentBlockFog4` | `(blockFogAnchor.xyz, calibration)` (`0` when inactive) |
| `TranslucentUB` | — | `TranslucentTlasOffset4` | `(tlasCamOffset.xyz, float(rtFlags))` |
| `TranslucentUB` | — | `TranslucentRainRipple4.zw` | `visualSunDir.xz` (`SkyViewLUT` bound on slot 7 / binding 12) |

## 5. Math, Shadow, Voxel, Dimension & Vulkan Pitfalls

- **Inverted-Y Vulkan viewport (`y = height, height = -height`):**
  - `ndc → uv`: `(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`.
  - **Verified temporal jitter UV delta sign:** `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)` (positive `+` sign because `ndcJitter = (-2*jx/W, +2*jy/H)`).
- **Infinite far plane (`GameRendererMixin`):**
  - `@Redirect` only overrides `getDepthFar()` **inside `getProjectionMatrix`**; `getDepthFar()` itself stays finite.
  - `depth >= 0.999999` is sky. Reconstruct sky rays using `z = 0.0` and `z = 0.5` — **never `z = 1.0`** (`w == 0 → NaN`).
  - `invCurrMVP` is inverted in double precision (`Matrix4d` scratch fields in `HybridWorldRenderer`), and `reconstructCamRelPos` (`common.glsl`) uses `1.0 - depth` to avoid FP32 catastrophic cancellation at far distances.
- **Shadows (`ShadowMap.java`):**
  - 2-cascade **`D16_UNORM`** CSM: `4096²` near (`-Dvulkanmod.hybrid.shadowResolution`, `[1024, 8192]`), `2048²` far amortized every 4th frame (`(farFrameCounter & 3) == 0` or `farCamOffset.lengthSquared() > 64.0f`), `FAR_DISTANCE = 256` (or up to `FAR_DISTANCE_EXTENDED = 512` with dynamic Z bounds `-576..544` when optional `-Dvulkanmod.hybrid.farShadowsInRt=true` / `Options -> Path Tracing -> Far Shadow Cascade (RT)` is enabled), conditional `1024²` `R8G8B8A8_UNORM` colored shadow map (skipped when RT is active via `skipColoredShadowMap()`).
  - Near depth range: `SHADOW_Z_NEAR = -192`, `SHADOW_Z_FAR = 112` (range **`304`**, NOT `256`). Far depth range: `FAR_Z_NEAR = -320`, `FAR_Z_FAR = 280` (dynamically widened when `farDist > 256`).
  - Light-space Z (`outView.m32`) is snapped to exact `D16_UNORM` steps `(zFar - zNear) / 65535.0`, and optional `VkPhysicalDeviceFeatures.depthClamp` (`DeviceManager.depthClampSupported`) is enabled strictly on depth-only shadow passes (`targetSignature == SHADOW_MAP && colorFormats.length == 0`).
  - `shadowSampler` = `CLAMP_TO_EDGE` (`clamp = true`, `NEAREST`), `atlasCutoutSampler` = `REPEAT`.
  - `SOLID` uses depth-only `shadow_terrain_solid.vsh` with `disableCull()` (cave ceilings/interior walls must cast shadows); `CUTOUT` uses backface cull.
  - 64-block snapped hysteresis anchor (updated when `> 128 m` away), constant `up = (0, 0, 1)`, `smoothDayTime` driven by `System.nanoTime()`.
  - Depth bias is scaled to `SHADOW_Z_RANGE = 304`; rescale bias in `direct_lighting.comp` and `evalSunShadowFast` if changed.
  - Entities & BlockEntities cast shadows via instanced `shadow_proxy.vsh`.
- **Dimensions & Cave Leak Isolation (`EnvironmentState.java`):**
  - `EnvironmentState` owns `DIM_*`, `FOG_*`, `getDimensionMode`, `getFogMode`, `getNightVisionScale`, and `readEnvFogColor` (NOT `ShadowMap`). `FrameLightingContext` carries reusable zero-alloc per-frame state.
  - MC `1.21.11` sets `has_skylight: true` on `minecraft:the_end`! `EnvironmentState.getDimensionMode()` **MUST** check `Level.NETHER` / `hasCeiling()` and `Level.END` **before** `hasSkyLight()`.
  - **MC `1.21.11` moon phase:** `Level.getMoonPhase()` was removed; `CelestialState` computes `(int) (Math.floorDiv(dayTime, 24000L) & 7L)` (`0` = Full .. `4` = New .. `7` = Waxing Gibbous).
  - **Overworld (`dimMode == 0`)** keeps `ambientIrr = 0.005`, exposure `maxExp = mix(1.30, 2.35, isDay)`, and **0% cave light leaks** (gate `aerialPerspectiveLUT` and keep `skyCloudEnvLUT` behind existing cave guards).
  - Nether (`dimMode == 1`, `maxExp = 1.65`) and End (`dimMode == 2`, `maxExp = 1.80`) ambient floors and horizon fog stay strictly isolated by `dimMode`.
- **Voxel DDA & `LightGrid`:**
  - `traceVoxelVisibility` **MUST** skip `startVoxel` (prevents snow/fences/slabs self-shadowing).
  - `diffuse_gi_dda.comp` **MUST** start voxel DDA at `t = 0.06` (NOT end of SST `1.45`, or adjacent off-screen walls are skipped).
  - `Blocks.LIGHT` is classified as `vtype == 3u` with `em > 0` (accepted by `VoxelBlockClassifier` / `restir_di_temporal`).
  - Enclosed 6-neighbor lava voxels are culled; `LightGridManager` **distance-sorts** `activeEmissiveSections` so Nether lava oceans don't starve nearby torches.
- **Vulkan / MRT / Descriptors / Compiler:**
  - `maxFragmentDualSrcAttachments == 1`: translucent pass binds only 1 color attachment (`hdrColor`) in a single pass and uses `VTextureSelector` slots `0..14` (ceiling `VTextureSelector.SIZE = 16`).
  - Blended MRT passes force `writeExtraMrt = false` and `depthWriteEnable(false)` (`GraphicsPipeline.java`).
  - Particles emit `_matId = 0u`; `dFdx/dFdy` in `VkGpuDevice.buildMrtFragmentShader` **MUST** execute before `discard`.
  - `GuiRendererMixin` multiplies `indexCount * 2 / 3` for any `VertexFormat.Mode != TRIANGLES`: 2D HUD vector graphics (`MetricsQuadMeshState` / `MetricsBatchRenderer`) **MUST** use `RenderPipelines.GUI` (`QUADS`) or `CustomRenderPipelines.GUI_TRIANGLES` (`TRIANGLES`) — never `DEBUG_LINES`/`LINE_STRIP`/`TRIANGLE_STRIP`. All `GuiGraphics.drawString` colors in MC `1.21.11` require non-zero ARGB alpha.
  - Required device features checked in `DeviceManager.supportsHybrid(...)` (`DeviceManager.hybridSupported`): `shaderStorageImageExtendedFormats`, `shaderFloat16` (plus optional `dualSrcBlend` for translucent pass and optional `VK_EXT_memory_budget` / `VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT` for exact VRAM telemetry). GPUs lacking hybrid features are no longer rejected at startup — `HybridConfig.ENABLED` gracefully falls back to `false`.
  - Live runtime ON/OFF toggling (`HybridConfig.setEnabled(...)` → `Renderer.scheduleHybridToggle(...)` → `applyPendingHybridToggle()` in `Renderer.beginFrame()`): executes only at frame boundary (`recursion <= 1`) after `submitUploads()`, `waitFences()`, `Vulkan.waitIdle()`, and `usedPipelines` reset, then cleans up or lazily initializes `HybridWorldRenderer` + `PipelineManager.ensureHybridPipelines()`, updates `TerrainRenderType`, and calls `mc.levelRenderer.allChanged()`. Keep `PipelineManager` terrain format, `VkGpuDevice.shouldWrapMrt()`, and `PipelineState.useFormatKey` keyed on `DeviceManager.hybridSupported` (never mutate mid-session).
  - `DescriptorSets`: immutable per-slot cache for compute pipelines with `buffers.isEmpty()` (**0 `vkUpdateDescriptorSets`/frame in steady state**). Never apply hidden `image.readOnlyLayout()` onto `ImageUploadHelper` during active dynamic rendering.
  - `SpirvCompiler`: JAR-safe classpath `getResourceAsStream` `#include` loader (no exceptions unwinding across native C callbacks).
  - Re-entrant `runTick(false)` (`setScreenAndShow` on death/portal) closes the active `VkCommandBuffer` (`!Renderer.isRecording()`); guarded in `MinecraftMixin.beginRender()` and `HybridWorldRenderer.beginShadowAndGbuffer()`.
  - Dimension changes / teleports reset volumes via `VoxelWorldManager.pendingVolumeClear = true` and `LightGridManager.clearedOnce = false`.

## 6. Verification & Benchmark Commands

```bash
# 1. Validate all 61 hybrid GLSL shaders (39 .comp, 11 .vsh, 11 .fsh; + 18 headers in include/hybrid/; 0 errors, no stray .spv)
for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
  case "$f" in
    *.comp) stage=comp ;;
    *.vsh)  stage=vert ;;
    *.fsh)  stage=frag ;;
  esac
  glslangValidator -V --target-env vulkan1.2 -S "$stage" \
    -Isrc/main/resources/assets/vulkanmod/shaders/include \
    -o /dev/null "$f" || exit 1
done

# 2. Build mod & run JUnit 5 tests (15 classes: CelestialStateTest, DynamicEntityLightManagerTest,
#    EntityPartProxyCollectorTest, FrameMetricsRingTest, GpuPassProfilerMathTest, HybridConfigTest,
#    ModelPartMotionTrackerTest, ParamWriterTest, PerfHudConfigTest, Phase4EntityPbrTest,
#    RainPhysicsTest, RtTransformMathTest, ShaderContractTest, VoxelSectionDataTest, WeatherPhysicsTest)
./gradlew --console=plain build

# 3. Vulkan Validation Layers check (0 VVL errors)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=true -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=showcase -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=180 -Dvulkanmod.hybrid.autoQuit=true

# 4. Steady-state perf + visual check (validation off; never run two runClient instances at once)
# Valid benchScene values (33):
#   Original (14): showcase, forest, day, night, hall, sunroom, cave, cave_far,
#                  cave_leak, partial, underwater, nether, end, death_respawn
#   Rain (5):      rain_normal, rain_heavy, rain_storm, rain_shelter, rain_motion
#   Sky/Cloud (14): sky_clear, sky_clear_sun, cloud_ref_clear, cloud_ref_rain,
#                   cloud_ref_thunder, cloud_partly, cloud_overcast, cloud_cb_anvil,
#                   weather_thunderstorm, sky_sunset_after_rain, night_full_moon,
#                   night_crescent_clouds, cloud_fast_wind, cloud_flythrough
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=false -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=forest -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/bench_forest.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=200 -Dvulkanmod.hybrid.autoQuit=true
```

## 7. Development & Maintainability Rules for Future Feature Agents

1. **Module Ownership & Placement**
   - Put shared environment/fog/dimension logic in `EnvironmentState`, per-frame transient data in `FrameLightingContext`, celestial ephemeris/lunar phase in `atmosphere/CelestialState`, Hillaire sky/aerial/env LUTs in `atmosphere/AtmosphereManager`, 2D weather ROM & 3D macro-voxel DF sim in `atmosphere/WeatherSimulationManager`, RT acceleration/specular/SHaRC in `rt/*`, GPU rain/splashes/ripples in `RainParticleManager`, bloom/exposure/tonemap presentation in `PostProcessManager`, deferred blended/emissive entity & translucent particle HDR replay in `ForwardEntityPassManager`, rigid-body entity motion tracking in `MovingEntityTracker`, per-limb articulated entity motion in `ModelPartMotionTracker`, articulated entity/player OBB RT/CSM proxies in `EntityPartProxyCollector`, dynamic entity lights & analytical occlusion capsules in `DynamicEntityLightManager`, screenshot capture/auto-quit in `HybridScreenshotHelper`, and upscaler dispatch/reactive extraction in `UpscalerManager`.
   - Do **not** dump unrelated helpers or static `MappedBuffer`s into `HybridWorldRenderer` or `ShadowMap`.

2. **Java ↔ GLSL Interface Contracts**
   - Always write parameter SSBOs using `PerFrameParamBuffer` + `ParamWriter` ending with `.finish(PARAMS_BYTES)`.
   - Always define and update canonical field macros in `shaders/include/hybrid/params.glsl` — never declare truncated prefix copies of parameter blocks in individual shaders.
   - Keep `ShaderContractTest` and §4 of this file in sync with every layout change in the same commit.

3. **GLSL Sharing vs. Intentional Specialization**
   - Place pure leaf math, RNG, sanitization, atmosphere, water waves/optics, and sub-voxel geometry in `shaders/include/hybrid/*.glsl` with `#ifndef` include guards and `#extension GL_GOOGLE_include_directive : enable`.
   - Keep specialized outer DDA loops separate; do not force unrelated raymarchers through bloated generic callbacks.
   - **Always** sanitize NaN/Inf/negatives before `imageStore` to `B10G11R11_UFLOAT_PACK32` targets.
   - **Never** nest heavy hit-shading inside outer DDA loops; keep `textureGather` footprints and coherent border checks in mind.

4. **Vulkan Sync, Descriptors & Lifecycle**
   - Use `VulkanImage` Sync2 batch helpers; never copy-paste ad-hoc `VkImageMemoryBarrier2` builders.
   - Never call `Vulkan.waitIdle()` or `onResize()` inside UI callbacks or active render passes — schedule resizes via `scheduleRenderScaleResize()` and live PT toggles via `Renderer.scheduleHybridToggle()`.
   - Never CPU-write single-buffered GPU SSBOs while frames are in flight (e.g., use `pendingExposureReset` for `exposureStateBuffer`).
   - Preserve Window A/B overlap and `readInFragment = true` on the post-Window B barrier; keep compute `DescriptorSets` steady-state churn at `0`.
   - Always pair renderer state changes and `GpuPassProfiler` begin/end brackets with `try/finally`.

5. **Native C++ Upscaler Rules**
   - Keep `upscaler_types.hpp` and `volk_loader_util.hpp` decoupled from backend implementation headers.
   - Always hold the lifecycle mutex inside `dispatch()`, and check `volk` initialization return values.
   - Bump `VKMOD_DLSS_PLUGIN_ABI_VERSION` and keep `struct_size` checks updated on every ABI edit (`dlss_plugin_api.h`).
   - Never edit `Radiante/` or delete `native/upscaler/build/`; rebuild in-place via `cmake --build native/upscaler/build` with 0 `-Wall -Wextra` warnings.

6. **Per-Frame Allocation, Performance & Verification Discipline**
   - Zero per-frame heap allocations in hot render paths: no `.asFloatBuffer()`, `memFloatBuffer()`, varargs `new VulkanImage[1]`, `new int[4]`, or per-frame `new Vector3d`/`Entry`.
   - Before every signed `git commit -S`: validate all 61 hybrid shaders with `glslangValidator -I... -o /dev/null`, run `./gradlew --console=plain build` (all 15 JUnit 5 test classes green), confirm 0 VVL errors, and verify `benchScene=cave_leak` preserves 0% light leaks.

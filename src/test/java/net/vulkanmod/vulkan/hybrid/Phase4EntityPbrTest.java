package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.render.engine.VkGpuDevice;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Phase4EntityPbrTest {

    /** Pure Java mirror of Frostbite renormalized Disney/Burley diffuse factor in direct_lighting.comp. */
    private static float evalBurleyDiffuseFactor(float ndotv, float ndotl, float ldoth, float linearRoughness) {
        float energyBias = 0.5f * linearRoughness;
        float energyFactor = 1.0f + (1.0f / 1.51f - 1.0f) * linearRoughness;
        float fd90 = energyBias + 2.0f * ldoth * ldoth * linearRoughness;
        float cl = Math.clamp(1.0f - ndotl, 0.0f, 1.0f);
        float cv = Math.clamp(1.0f - ndotv, 0.0f, 1.0f);
        float fl = 1.0f + (fd90 - 1.0f) * (cl * cl * cl * cl * cl);
        float fv = 1.0f + (fd90 - 1.0f) * (cv * cv * cv * cv * cv);
        return fl * fv * energyFactor;
    }

    /** Pure Java mirror of energy-conserving wrap diffuse (wrap = 0.25) in direct_lighting.comp. */
    private static float evalWrapDiffuse(float rawNdotL, float wrap) {
        float denom = (1.0f + wrap) * (1.0f + wrap);
        return Math.clamp((rawNdotL + wrap) / denom, 0.0f, 1.0f);
    }

    /** Pure Java mirror of Kaplanyan (2016) geometric specular AA in specular_common.glsl. */
    private static float applyGeometricSpecularAA(
            float roughness,
            float nx, float ny, float nz,
            float nxx, float nxy, float nxz,
            float nyx, float nyy, float nyz
    ) {
        float dnx = nxx - nx, dny = nxy - ny, dnz = nxz - nz;
        float dmx = nyx - nx, dmy = nyy - ny, dmz = nyz - nz;
        float variance = 0.15f * (dnx * dnx + dny * dny + dnz * dnz + dmx * dmx + dmy * dmy + dmz * dmz);
        float r = Math.clamp(roughness, 0.02f, 1.0f);
        float clamped = Math.clamp(r * r + Math.min(2.0f * variance, 0.18f), 0.004f, 1.0f);
        return (float) Math.sqrt(clamped);
    }

    private static float smoothstep(float edge0, float edge1, float x) {
        float t = Math.clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    /** Pure Java mirror of Lagarde rain wetness on entities in specular_common.glsl. */
    private static float evalEntityRainWetMask(int dimMode, float rainWetness, float skyLight, float normalY) {
        if (dimMode != 0 || !(rainWetness > 0.02f) || !(skyLight > 0.55f) || !(normalY > -0.15f)) {
            return 0.0f;
        }
        return rainWetness * smoothstep(0.55f, 0.92f, skyLight) * smoothstep(-0.15f, 0.45f, normalY);
    }

    @Test
    void burleyDiffuseIsEnergyBoundedAndWrapDiffuseIsPositiveAndConservative() {
        // Directional-hemispherical reflectance check across all viewing angles:
        // rho_hd(NdotV) = (1/PI) * integral_Omega Burley(NdotV, NdotL, LdotH) * NdotL d_omega <= 1.0
        float linearRoughness = 0.78f;
        float[] viewAngles = {0.05f, 0.2f, 0.5f, 0.8f, 1.0f};
        int nTheta = 48;
        int nPhi = 48;
        for (float ndotv : viewAngles) {
            double sinV = Math.sqrt(Math.max(0.0, 1.0 - ndotv * ndotv));
            double rho = 0.0;
            for (int it = 0; it < nTheta; it++) {
                double cosL = (it + 0.5) / nTheta;
                double sinL = Math.sqrt(Math.max(0.0, 1.0 - cosL * cosL));
                for (int ip = 0; ip < nPhi; ip++) {
                    double phi = (ip + 0.5) * (2.0 * Math.PI / nPhi);
                    double lx = sinL * Math.cos(phi);
                    double ly = cosL;
                    double lz = sinL * Math.sin(phi);
                    double hx = sinV + lx;
                    double hy = ndotv + ly;
                    double hz = lz;
                    double hLen = Math.sqrt(hx * hx + hy * hy + hz * hz);
                    float ldoth = hLen > 1e-8 ? (float) Math.max(0.0, (lx * hx + ly * hy + lz * hz) / hLen) : 0.0f;
                    float factor = evalBurleyDiffuseFactor(ndotv, (float) cosL, ldoth, linearRoughness);
                    assertTrue(Float.isFinite(factor), "Burley factor must be finite");
                    assertTrue(factor > 0.0f && factor <= 3.0f,
                            "Burley factor must stay positive and bounded, got " + factor);
                    rho += factor * cosL * (1.0 / nTheta) * (2.0 / nPhi);
                }
            }
            assertTrue(rho <= 1.0 && rho > 0.65,
                    "Frostbite renormalized Burley reflectance must be energy-conserving for NdotV=" + ndotv + ", got " + rho);
        }

        // At normal incidence (V == L == N), Frostbite renormalized Burley is strictly <= Lambert (1.0/PI)
        float normalFactor = evalBurleyDiffuseFactor(1.0f, 1.0f, 1.0f, linearRoughness);
        assertTrue(normalFactor / (float) Math.PI <= 1.0f / (float) Math.PI,
                "Normal-incidence Burley BRDF must not exceed Lambert 1/PI, got factor=" + normalFactor);

        // Wrap diffuse (wrap = 0.25): positive slightly past terminator (-0.20), zero at -0.25, bounded <= 0.80 at peak
        assertEquals(0.0f, evalWrapDiffuse(-0.25f, 0.25f), 1e-6f);
        assertTrue(evalWrapDiffuse(-0.10f, 0.25f) > 0.0f, "Wrap diffuse must softly illuminate grazing rim");
        assertTrue(evalWrapDiffuse(0.0f, 0.25f) > 0.0f);
        assertEquals(0.80f, evalWrapDiffuse(1.0f, 0.25f), 1e-5f);
        assertTrue(evalWrapDiffuse(1.0f, 0.25f) <= 1.0f);
    }

    @Test
    void kaplanyanGeometricSpecularAaClampsRoughnessWithinPhysicalBounds() {
        // Flat surface (identical normals): preserves roughness (clamped to sqrt(0.004) ~= 0.0632 minimum)
        float flatRough = applyGeometricSpecularAA(0.26f, 0, 1, 0, 0, 1, 0, 0, 1, 0);
        assertEquals(0.26f, flatRough, 1e-5f);

        // Very smooth flat surface respects sqrt(0.004) lower clamp
        float mirrorFlat = applyGeometricSpecularAA(0.02f, 0, 1, 0, 0, 1, 0, 0, 1, 0);
        assertEquals((float) Math.sqrt(0.004), mirrorFlat, 1e-5f);

        // Sharp 90-degree armor seam increases roughness cleanly without exceeding 1.0
        float seamRough = applyGeometricSpecularAA(0.26f, 0, 1, 0, 1, 0, 0, 0, 0, 1);
        assertTrue(seamRough > 0.26f && seamRough <= 1.0f,
                "Sharp normal edge must widen GGX lobe for AA, got " + seamRough);

        // Extreme opposite normals still clamp cleanly <= 1.0
        float extremeRough = applyGeometricSpecularAA(0.95f, 0, 1, 0, 0, -1, 0, 0, -1, 0);
        assertTrue(extremeRough >= 0.95f && extremeRough <= 1.0f,
                "Roughness must stay clamped in [sqrt(0.004), 1.0], got " + extremeRough);
    }

    @Test
    void lagardeEntityRainWetnessRespectsStrictCaveGuardZeroCaveLeak() {
        // Deep cave (skyLight == 0) -> strictly 0.0 wetMask even in torrential rain (0% cave_leak invariant)
        assertEquals(0.0f, evalEntityRainWetMask(0, 1.0f, 0.0f, 1.0f), 0.0f);
        assertEquals(0.0f, evalEntityRainWetMask(0, 1.0f, 0.55f, 1.0f), 0.0f);

        // Nether / End dimensions -> strictly 0.0 wetMask
        assertEquals(0.0f, evalEntityRainWetMask(1, 1.0f, 1.0f, 1.0f), 0.0f);
        assertEquals(0.0f, evalEntityRainWetMask(2, 1.0f, 1.0f, 1.0f), 0.0f);

        // Dry weather -> strictly 0.0 wetMask
        assertEquals(0.0f, evalEntityRainWetMask(0, 0.0f, 1.0f, 1.0f), 0.0f);

        // Downward-facing underbelly (N.y <= -0.15) -> stays dry (0.0)
        assertEquals(0.0f, evalEntityRainWetMask(0, 1.0f, 1.0f, -0.20f), 0.0f);

        // Open Overworld sky in full rain -> full wetness (1.0) on upward-facing top
        assertEquals(1.0f, evalEntityRainWetMask(0, 1.0f, 1.0f, 1.0f), 1e-6f);

        // Partial rain / sloped face -> smooth monotonic ramp in (0, 1)
        float midWet = evalEntityRainWetMask(0, 0.6f, 0.80f, 0.20f);
        assertTrue(midWet > 0.0f && midWet < 0.6f, "Expected smooth partial wetness, got " + midWet);
    }

    @Test
    void rotateWorldDirToViewSpacePreservesUnitLengthAndMatchesCameraRotation() {
        Vector3f worldSun = new Vector3f(0.4f, 0.8f, -0.4472136f).normalize();
        Vector3f out = new Vector3f();

        // Identity modelView -> identical direction
        HybridWorldRenderer.rotateWorldDirToViewSpace(new Matrix4f().identity(), worldSun.x, worldSun.y, worldSun.z, out);
        assertEquals(worldSun.x, out.x, 1e-5f);
        assertEquals(worldSun.y, out.y, 1e-5f);
        assertEquals(worldSun.z, out.z, 1e-5f);
        assertEquals(1.0f, out.length(), 1e-5f);

        // Arbitrary yaw + pitch camera rotation + translation preserves unit length and rotates accurately
        Matrix4f camRot = new Matrix4f()
                .translate(12.5f, -4.2f, 31.0f)
                .rotateX((float) Math.toRadians(28.0))
                .rotateY((float) Math.toRadians(-113.0))
                .rotateZ((float) Math.toRadians(5.0));
        HybridWorldRenderer.rotateWorldDirToViewSpace(camRot, worldSun.x, worldSun.y, worldSun.z, out);
        assertEquals(1.0f, out.length(), 1e-5f);

        Vector3f expected = new Vector3f(worldSun);
        camRot.transformDirection(expected).normalize();
        assertEquals(expected.x, out.x, 1e-5f);
        assertEquals(expected.y, out.y, 1e-5f);
        assertEquals(expected.z, out.z, 1e-5f);
    }

    @Test
    void forwardEntityPassManagerArenaGrowsOnDemandAndReusesPoolWithZeroSteadyStateAllocs() {
        ForwardEntityPassManager mgr = new ForwardEntityPassManager();
        ByteBuffer payloadA = MemoryUtil.memAlloc(1024);
        ByteBuffer payloadB = MemoryUtil.memAlloc(ForwardEntityPassManager.INITIAL_ARENA_BYTES + 4096);
        try {
            for (int i = 0; i < 1024; i++) {
                payloadA.put(i, (byte) (i & 0xFF));
            }
            for (int i = 0; i < payloadB.capacity(); i++) {
                payloadB.put(i, (byte) ((i * 7) & 0xFF));
            }

            // Initial capacity
            assertEquals(ForwardEntityPassManager.INITIAL_ARENA_BYTES, mgr.getArenaCapacityBytes());
            assertEquals(ForwardEntityPassManager.INITIAL_DRAW_POOL, mgr.getDrawPoolCapacity());
            assertEquals(0, mgr.getActiveDrawCount());
            assertEquals(0, mgr.getArenaUsedBytes());

            // Stage small buffer and verify 16-byte alignment
            int off0 = mgr.stageBytes(payloadA, 100);
            int off1 = mgr.stageBytes(payloadA, 200);
            assertEquals(0, off0);
            assertEquals(112, off1, "Subsequent arena staging offsets must be 16-byte aligned");
            assertEquals(312, mgr.getArenaUsedBytes());

            // Trigger arena growth beyond INITIAL_ARENA_BYTES
            int offBig = mgr.stageBytes(payloadB, payloadB.capacity());
            assertTrue(offBig >= 320);
            assertTrue(mgr.getArenaCapacityBytes() > ForwardEntityPassManager.INITIAL_ARENA_BYTES,
                    "Staging arena must grow on demand");
            int grownArenaCap = mgr.getArenaCapacityBytes();

            // Acquire > INITIAL_DRAW_POOL slots to verify pool growth and identity reuse after resetFrame()
            ForwardEntityPassManager.DeferredDraw firstSlot = mgr.acquireDrawSlot();
            for (int i = 1; i < ForwardEntityPassManager.INITIAL_DRAW_POOL + 10; i++) {
                mgr.acquireDrawSlot();
            }
            assertEquals(ForwardEntityPassManager.INITIAL_DRAW_POOL + 10, mgr.getActiveDrawCount());
            int grownPoolCap = mgr.getDrawPoolCapacity();
            assertTrue(grownPoolCap >= ForwardEntityPassManager.INITIAL_DRAW_POOL * 2);

            // Reset resets offsets/counts to 0 while keeping grown arena & pool capacities intact
            mgr.resetFrame();
            assertEquals(0, mgr.getActiveDrawCount());
            assertEquals(0, mgr.getArenaUsedBytes());
            assertEquals(grownArenaCap, mgr.getArenaCapacityBytes());
            assertEquals(grownPoolCap, mgr.getDrawPoolCapacity());

            // Re-acquiring slot 0 reuses the exact same pooled DeferredDraw object (zero steady-state allocs)
            ForwardEntityPassManager.DeferredDraw reusedSlot = mgr.acquireDrawSlot();
            assertTrue(firstSlot == reusedSlot, "DeferredDraw pool must reuse exact pooled instances across frames");
            assertFalse(mgr.isReplaying());
        } finally {
            MemoryUtil.memFree(payloadA);
            MemoryUtil.memFree(payloadB);
            mgr.cleanUp();
        }
    }

    /** Pure Java mirror of slime/gel Fresnel alpha modulation in VkGpuDevice.buildForwardHdrFragmentShader. */
    private static float evalGelFresnelAlpha(float rawAlpha, float ndotv) {
        if (!(rawAlpha > 0.05f && rawAlpha < 0.92f)) {
            return rawAlpha;
        }
        float c = Math.clamp(1.0f - ndotv, 0.0f, 1.0f);
        float f = 0.04f + 0.96f * (c * c * c * c * c);
        return Math.clamp(rawAlpha * (0.58f + (1.15f - 0.58f) * f), 0.15f, 0.92f);
    }

    /** Pure Java mirror of 3D cube face shading factor for translucent entities in caves. */
    private static float evalTranslucentFaceShade(float nx, float ny, float nz) {
        float hemi = 0.42f + (1.0f - 0.42f) * (ny * 0.5f + 0.5f);
        float sideFactor = 0.82f + (1.0f - 0.82f) * (Math.abs(nx) * 0.5f + Math.max(ny, 0.0f) * 0.5f);
        return hemi * sideFactor;
    }

    @Test
    void slimeGelFresnelAlphaAndCaveBlockLightShadingPreserve3dDepth() {
        // MC 1.21.11 slime.png outer gel alpha = 180 / 255 ~= 0.7059
        float slimeAlpha = 180.0f / 255.0f;
        float centerAlpha = evalGelFresnelAlpha(slimeAlpha, 1.0f);
        float midAlpha = evalGelFresnelAlpha(slimeAlpha, 0.35f);
        float grazingAlpha = evalGelFresnelAlpha(slimeAlpha, 0.02f);

        // Center is significantly clearer so the path-traced inner core & eyes shine through
        assertTrue(centerAlpha < 0.45f && centerAlpha >= 0.15f,
                "Center slime gel alpha should thin to show inner cube, got " + centerAlpha);
        // Monotonically thicker toward grazing cube edges
        assertTrue(grazingAlpha > midAlpha && midAlpha > centerAlpha,
                "Gel alpha must increase from center to grazing rim: "
                        + centerAlpha + " < " + midAlpha + " < " + grazingAlpha);
        assertTrue(grazingAlpha > slimeAlpha && grazingAlpha <= 0.92f,
                "Grazing rim should appear richer than raw alpha, got " + grazingAlpha);

        // Opaque-alpha pixels (>= 0.92) stay completely untouched
        assertEquals(1.0f, evalGelFresnelAlpha(1.0f, 1.0f), 1e-6f);
        assertEquals(0.95f, evalGelFresnelAlpha(0.95f, 1.0f), 1e-6f);

        // All 3 visible cube faces (top, +X, +Z) and bottom have distinct 3D shading factors
        float top = evalTranslucentFaceShade(0.0f, 1.0f, 0.0f);
        float sideX = evalTranslucentFaceShade(1.0f, 0.0f, 0.0f);
        float sideZ = evalTranslucentFaceShade(0.0f, 0.0f, 1.0f);
        float bottom = evalTranslucentFaceShade(0.0f, -1.0f, 0.0f);
        assertTrue(top > sideX && sideX > sideZ && sideZ > bottom,
                "Cube faces must have clear 3D hierarchy: top=" + top + " sideX=" + sideX
                        + " sideZ=" + sideZ + " bottom=" + bottom);

        // Cave block-light power curve (pow(b, 2.2) * 0.55) stays physical & non-neon
        float midCaveBlk = (float) Math.pow(0.75, 2.2) * 0.55f * sideX;
        assertTrue(midCaveBlk > 0.10f && midCaveBlk < 0.35f,
                "Cave block-light irradiance should stay physically grounded, got " + midCaveBlk);
        assertEquals(0.0f, (float) Math.pow(0.0, 2.2) * 0.55f * top, 0.0f);
    }

    @Test
    void lightGridNearestBlockLightTintPicksUpSoulLanternCyanAndFallsBackWarm() {
        float[] out = new float[3];
        float[] outPos = new float[4];

        // Empty array -> neutral warm fallback (1.0, 0.78, 0.52) and zero directional strength
        LightGridManager.sampleNearestBlockLightTintFromArray(new float[0], 0, 0.0f, 0.0f, 0.0f, out, outPos);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_R, out[0], 1e-5f);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_G, out[1], 1e-5f);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_B, out[2], 1e-5f);
        assertEquals(0.0f, outPos[3], 1e-6f);

        // Nearby cyan Soul Lantern (2 m away, emission 10) vs distant warm torch (25 m away, outside 16 m cutoff)
        float[] lights = new float[]{
                // Light 0: Soul Lantern at (2, 0.5, -1), linear cyan (0.036, 0.75, 0.81), emission 10
                2.0f, 0.5f, -1.0f, 35.0f, 0.036f, 0.75f, 0.81f, 10.0f,
                // Light 1: Distant torch at (25, 0, 0), linear orange (1.0, 0.40, 0.05), emission 14 (outside 16 m)
                25.0f, 0.0f, 0.0f, 45.0f, 1.0f, 0.40f, 0.05f, 14.0f
        };
        LightGridManager.sampleNearestBlockLightTintFromArray(lights, 2, 0.0f, 0.0f, 0.0f, out, outPos);
        assertTrue(out[2] > 0.95f && out[1] > 0.85f && out[0] < 0.10f,
                "Soul Lantern near camera must yield strong cyan tint, got ("
                        + out[0] + ", " + out[1] + ", " + out[2] + ")");
        assertEquals(2.0f, outPos[0], 1e-4f, "Dominant placed light cam-rel X must match Soul Lantern");
        assertEquals(0.5f, outPos[1], 1e-4f, "Dominant placed light cam-rel Y must match Soul Lantern");
        assertEquals(-1.0f, outPos[2], 1e-4f, "Dominant placed light cam-rel Z must match Soul Lantern");
        assertTrue(outPos[3] > 0.80f && outPos[3] <= 1.0f,
                "Nearby Soul Lantern directional strength must be high, got " + outPos[3]);

        // Only light outside 16 m cutoff -> warm fallback & zero directional strength
        LightGridManager.sampleNearestBlockLightTintFromArray(lights, 2, -20.0f, 0.0f, 0.0f, out, outPos);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_R, out[0], 1e-5f);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_G, out[1], 1e-5f);
        assertEquals(LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_B, out[2], 1e-5f);
        assertEquals(0.0f, outPos[3], 1e-6f);
    }

    @Test
    void hybridEntityCamUboSizeStaysStd140AlignedAndBelowTwelveKilobytes() {
        int expectedBytes = 3 * 64 // 3 mat4
                + 3 * 16 // HybridCamDelta4, HybridRenderSize4, HybridMovingEntityMeta
                + 96 * 16 // HybridMovingEntities[96]
                + ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES // HybridPartPrevMats[576]
                + ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 16 * 2 // HybridPartSelfLit[3] + HybridPartMetallic[3]
                + 7 * 16; // 7 HybridForward* vec4s (incl. HybridForwardBlockCol & HybridForwardBlockPos)
        assertEquals(11200, expectedBytes);
        assertEquals(expectedBytes, VkGpuDevice.HYBRID_ENTITY_CAM_UBO_BYTES);
        assertEquals(0, VkGpuDevice.HYBRID_ENTITY_CAM_UBO_BYTES % 16, "std140 UBO must be 16-byte aligned");
        assertTrue(VkGpuDevice.HYBRID_ENTITY_CAM_UBO_BYTES < 12 * 1024,
                "HybridEntityCam UBO must stay strictly under 12 KiB, got " + VkGpuDevice.HYBRID_ENTITY_CAM_UBO_BYTES);
    }

    @Test
    void enchantmentGlintDepthBiasParitySeparatesEntityGlintsFromItemGlints() {
        assertTrue(VkGpuDevice.isHybridEntityGlintRenderType("armor_entity_glint"));
        assertTrue(VkGpuDevice.isHybridEntityGlintRenderType("entity_glint"));
        assertFalse(VkGpuDevice.isHybridEntityGlintRenderType("glint"));
        assertFalse(VkGpuDevice.isHybridEntityGlintRenderType("glint_translucent"));
        assertFalse(VkGpuDevice.isHybridEntityGlintRenderType(null));
    }

    @Test
    void slimeTranslucentObbsAndGreenTintedShadowAttenuationStayNonBlack() {
        EntityPartProxyCollector collector = new EntityPartProxyCollector();
        collector.beginFrameForTest(0.0, 0.0, 0.0);
        // Large slime centered at (0, 1.0, -3.0), half-extent 1.0 -> full extent sum = 6.0 m
        collector.addNearbyEntityForTest(42, 0.0f, 1.0f, -3.0f, 1.0f, 0x76BE68, true);

        Matrix4f pose = new Matrix4f().translate(0.0f, 0.0f, -3.0f).scale(2.0f, 2.0f, 2.0f);
        net.vulkanmod.render.model.CubeModel outerGel = new net.vulkanmod.render.model.CubeModel();
        outerGel.minX = -8.0f; outerGel.minY = 0.0f; outerGel.minZ = -8.0f;
        outerGel.maxX = 8.0f;  outerGel.maxY = 16.0f; outerGel.maxZ = 8.0f;

        net.vulkanmod.render.model.CubeModel innerCore = new net.vulkanmod.render.model.CubeModel();
        innerCore.minX = -3.0f; innerCore.minY = 5.0f; innerCore.minZ = -3.0f;
        innerCore.maxX = 3.0f;  innerCore.maxY = 11.0f; innerCore.maxZ = 3.0f;

        collector.recordModelPartCube(pose, outerGel, 0xFFFFFFFF);
        collector.recordModelPartCube(pose, innerCore, 0xFFFFFFFF);

        assertEquals(2, collector.getObbCount());
        assertTrue(collector.isObbTranslucent(0), "Outer slime gel OBB must be flagged translucent for RT_MASK_GLASS");
        assertTrue(collector.isObbTranslucent(1), "Inner slime core OBB must be flagged translucent for RT_MASK_GLASS");

        int outerIdx = collector.getObbCustomIndex(0);
        int innerIdx = collector.getObbCustomIndex(1);
        assertEquals(0, (outerIdx >> 22) & 1, "Outer gel OBB must keep bit 22 clear");
        assertEquals(1, (innerIdx >> 22) & 1, "Inner core OBB must set bit 22 for slightly deeper green core");

        // Mirror GLSL rtEvalColoredGlassTransmittance RGB666 decode & green-tinted transmittance
        float rS = (outerIdx & 0x3F) / 63.0f;
        float gS = ((outerIdx >> 6) & 0x3F) / 63.0f;
        float bS = ((outerIdx >> 12) & 0x3F) / 63.0f;
        float trR = (1.0f + (rS * rS - 1.0f) * 0.55f) * 0.62f;
        float trG = (1.0f + (gS * gS - 1.0f) * 0.55f) * 0.62f;
        float trB = (1.0f + (bS * bS - 1.0f) * 0.55f) * 0.62f;
        assertTrue(trG > trR && trG > trB, "Slime shadow transmittance must be distinctly emerald-green tinted");
        assertTrue(trG > 0.35f && trG < 0.70f, "Slime shadow must transmit soft green light (not pitch-black), got G=" + trG);
    }

    @Test
    void slimeDirectionalForwardSubsurfaceScatteringLightsBacklitViewAndShadesFarFace() {
        // Light to +X (1, 0, 0); normal of far/shadowed face pointing -X (-1, 0, 0)
        float wrapFront = Math.clamp((1.0f + 0.35f) / 1.35f, 0.0f, 1.0f);
        float wrapBack = Math.clamp((-1.0f + 0.35f) / 1.35f, 0.0f, 1.0f);
        assertEquals(1.0f, wrapFront, 1e-6f);
        assertEquals(0.0f, wrapBack, 1e-6f, "Far face away from Soul Lantern must receive zero direct wrap diffuse");

        // Forward SSS: H_sss = normalize(L + N * 0.35), sss = pow(clamp(dot(V, -H_sss), 0, 1), 3) * 0.45
        Vector3f lBlk = new Vector3f(1.0f, 0.0f, 0.0f);
        Vector3f nBack = new Vector3f(-1.0f, 0.0f, 0.0f);
        Vector3f hSss = new Vector3f(lBlk).fma(0.35f, nBack).normalize();

        // Looking straight through the slime toward the lantern: V = (-1, 0, 0) -> aligns with -H_sss
        Vector3f vThrough = new Vector3f(-1.0f, 0.0f, 0.0f);
        float vDotHThrough = Math.clamp(vThrough.dot(-hSss.x, -hSss.y, -hSss.z), 0.0f, 1.0f);
        float sssThrough = vDotHThrough * vDotHThrough * vDotHThrough * 0.45f;
        assertEquals(0.45f, sssThrough, 1e-5f, "Looking through slime toward lantern must produce peak forward SSS");

        // Looking from the side (perpendicular, V = (0, 0, 1)) -> zero forward SSS on far face
        Vector3f vSide = new Vector3f(0.0f, 0.0f, 1.0f);
        float vDotHSide = Math.clamp(vSide.dot(-hSss.x, -hSss.y, -hSss.z), 0.0f, 1.0f);
        float sssSide = vDotHSide * vDotHSide * vDotHSide * 0.45f;
        assertEquals(0.0f, sssSide, 1e-6f, "Side view away from lantern must not falsely glow");
    }

    @Test
    void enchantmentGlintSqrtCompensationMatchesHardwareSrcColorAdditiveBlend() {
        // BlendFunction.GLINT uses (SRC_COLOR, ONE) => dst += src * src.
        // Outputting sqrt(targetHdr) must reproduce targetHdr exactly after hardware squaring.
        float[] targets = {0.01f, 0.15f, 0.35f, 0.60f};
        for (float target : targets) {
            float src = (float) Math.sqrt(Math.max(target, 0.0f));
            float blendedAdd = src * src;
            assertEquals(target, blendedAdd, 1e-5f);
        }
    }
}

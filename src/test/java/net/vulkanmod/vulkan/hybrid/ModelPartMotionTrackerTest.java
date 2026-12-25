package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.render.vertex.format.I32_SNorm;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelPartMotionTrackerTest {

    @Test
    void normalTagEncodingIsBijectiveAcrossAllSlotsAndMatchesGlslSnormDecode() {
        for (int slot = 0; slot <= I32_SNorm.MAX_NORMAL_TAG_SLOT; slot++) {
            int tagByte = I32_SNorm.encodeNormalTagByte(slot);
            assertTrue(tagByte >= -127 && tagByte <= 127,
                    "Tag byte must stay in [-127, 127] to avoid Vulkan SNORM -128 aliasing, got " + tagByte);
            assertNotEquals(-128, tagByte);

            int packed = I32_SNorm.packNormalWithTag(0.25f, -0.5f, 0.829f, slot);
            assertEquals(slot, I32_SNorm.unpackNormalTagSlot(packed),
                    "Java unpackNormalTagSlot mismatch for slot=" + slot);

            // Simulate Vulkan VK_FORMAT_R8G8B8A8_SNORM hardware fetch + GLSL decode:
            //   float normalW = max(float(signedByte) / 127.0, -1.0);
            //   int rawTag = int(round(normalW * 127.0));
            //   uint partSlot = (rawTag >= 0) ? uint(rawTag) : uint(rawTag + 255);
            byte signedByte = (byte) ((packed >> 24) & 0xFF);
            float normalW = Math.max(signedByte / 127.0f, -1.0f);
            int rawTag = Math.round(normalW * 127.0f);
            int glslSlot = (rawTag >= 0) ? rawTag : (rawTag + 255);
            assertEquals(slot, glslSlot, "GLSL SNORM decode mismatch for slot=" + slot);

            // Ensure XYZ normal components were not corrupted by byte 3 tag.
            assertEquals(0.25f, I32_SNorm.unpackX(packed), 1.0f / 127.0f + 1e-4f);
            assertEquals(-0.5f, I32_SNorm.unpackY(packed), 1.0f / 127.0f + 1e-4f);
            assertEquals(0.829f, I32_SNorm.unpackZ(packed), 1.0f / 127.0f + 1e-4f);
        }

        // Untagged packNormal leaves byte 3 as 0 -> slot 0.
        int untagged = I32_SNorm.packNormal(0.0f, 1.0f, 0.0f);
        assertEquals(0, I32_SNorm.unpackNormalTagSlot(untagged));
        assertEquals(0, I32_SNorm.encodeNormalTagByte(-1));
        assertEquals(0, I32_SNorm.encodeNormalTagByte(255));
    }

    @Test
    void currToPrevAffineMatrixRecoversExactPreviousLimbPosition() {
        // Articulated limb: translation + Euler rotation + non-uniform scale on both prev & curr frames.
        Matrix4f prevCamRel = new Matrix4f()
                .translate(4.25f, -1.10f, -7.80f)
                .rotateY(0.45f)
                .rotateX(-0.62f)
                .rotateZ(0.18f)
                .scale(1.0f, 1.25f, 0.9f);

        Matrix4f currCamRel = new Matrix4f()
                .translate(4.55f, -0.95f, -7.40f)
                .rotateY(0.58f)
                .rotateX(0.35f)
                .rotateZ(-0.12f)
                .scale(1.0f, 1.25f, 0.9f);

        Matrix4f invScratch = new Matrix4f();
        Matrix4f currToPrev = new Matrix4f();
        assertTrue(ModelPartMotionTracker.computeCurrToPrev(currCamRel, prevCamRel, invScratch, currToPrev));

        // Pack into 48 bytes as 3 row-major vec4s and evaluate using exact GLSL dot-product formula.
        ByteBuffer buf = MemoryUtil.memAlloc(48);
        try {
            long ptr = MemoryUtil.memAddress(buf);
            ModelPartMotionTracker.writeAffineRowMajor3x4(ptr, currToPrev);

            Vector3f[] localPoints = {
                    new Vector3f(0.0f, 0.0f, 0.0f),
                    new Vector3f(0.25f, -0.75f, 0.125f),
                    new Vector3f(-0.375f, 0.5f, -0.25f),
                    new Vector3f(0.5f, 1.125f, 0.375f)
            };
            Vector3f pCurr = new Vector3f();
            Vector3f pPrevExpected = new Vector3f();

            for (Vector3f localPt : localPoints) {
                currCamRel.transformPosition(localPt, pCurr);
                prevCamRel.transformPosition(localPt, pPrevExpected);

                float rx = MemoryUtil.memGetFloat(ptr) * pCurr.x
                        + MemoryUtil.memGetFloat(ptr + 4L) * pCurr.y
                        + MemoryUtil.memGetFloat(ptr + 8L) * pCurr.z
                        + MemoryUtil.memGetFloat(ptr + 12L);
                float ry = MemoryUtil.memGetFloat(ptr + 16L) * pCurr.x
                        + MemoryUtil.memGetFloat(ptr + 20L) * pCurr.y
                        + MemoryUtil.memGetFloat(ptr + 24L) * pCurr.z
                        + MemoryUtil.memGetFloat(ptr + 28L);
                float rz = MemoryUtil.memGetFloat(ptr + 32L) * pCurr.x
                        + MemoryUtil.memGetFloat(ptr + 36L) * pCurr.y
                        + MemoryUtil.memGetFloat(ptr + 40L) * pCurr.z
                        + MemoryUtil.memGetFloat(ptr + 44L);

                assertEquals(pPrevExpected.x, rx, 1e-4f);
                assertEquals(pPrevExpected.y, ry, 1e-4f);
                assertEquals(pPrevExpected.z, rz, 1e-4f);
            }
        } finally {
            MemoryUtil.memFree(buf);
        }
    }

    @Test
    void singularMatrixIsRejectedCleanly() {
        Matrix4f singular = new Matrix4f().scale(0.0f, 1.0f, 1.0f);
        Matrix4f prev = new Matrix4f().identity();
        Matrix4f invScratch = new Matrix4f();
        Matrix4f out = new Matrix4f();

        assertFalse(ModelPartMotionTracker.computeCurrToPrev(singular, prev, invScratch, out));
    }

    @Test
    void teleportGuardTriggersAboveFourMeters() {
        assertFalse(ModelPartMotionTracker.isTeleportJump(0.0f, 0.0f, 0.0f));
        assertFalse(ModelPartMotionTracker.isTeleportJump(2.0f, 2.0f, 2.0f)); // sqrt(12) < 4.0
        assertFalse(ModelPartMotionTracker.isTeleportJump(4.0f, 0.0f, 0.0f)); // exactly 4.0m
        assertTrue(ModelPartMotionTracker.isTeleportJump(4.01f, 0.0f, 0.0f)); // > 4.0m
        assertTrue(ModelPartMotionTracker.isTeleportJump(3.0f, 3.0f, 0.0f));  // sqrt(18) > 4.0m
        assertTrue(ModelPartMotionTracker.isTeleportJump(Float.NaN, 0.0f, 0.0f));
    }

    @Test
    void movingEntityYawWrappingHandlesBoundaryCrossings() {
        assertEquals(10.0f, MovingEntityTracker.wrapDegrees(10.0f), 1e-5f);
        assertEquals(20.0f, MovingEntityTracker.wrapDegrees(-340.0f), 1e-5f);
        assertEquals(-20.0f, MovingEntityTracker.wrapDegrees(340.0f), 1e-5f);
        assertEquals(-180.0f, MovingEntityTracker.wrapDegrees(180.0f), 1e-5f);
    }

    @Test
    void nearest128EvictionRetainsCloseMobBehindDistantEntities() {
        ModelPartMotionTracker tracker = new ModelPartMotionTracker();
        MappedBuffer mats = new MappedBuffer(ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES);
        MappedBuffer flags = new MappedBuffer(ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4 * Float.BYTES);
        try {
            // Frame 0: 140 distant mobs (30..50m) appear BEFORE a close mob at 2.0m.
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, false, mats, flags);
            for (int i = 0; i < 140; i++) {
                tracker.addNearbyEntityForTest(1000 + i, 30.0f + (i * 0.1f), 0.0f, 10.0f, 0.3f);
            }
            tracker.addNearbyEntityForTest(42, 0.0f, 0.0f, 2.0f, 0.3f);

            Matrix4f pose0 = new Matrix4f().translation(0.0f, 0.0f, 2.0f);
            int slot0 = tracker.recordPartPose(7, pose0, 0.0f, 0.0f, 0.0f);
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, slot0,
                    "Close mob must be retained despite >128 distant entities and not classified as static BlockEntity");
            tracker.endFrame();

            // Frame 1: close mob walks 0.25m in +X; must receive a valid part matrix slot 1..192.
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, true, mats, flags);
            for (int i = 0; i < 140; i++) {
                tracker.addNearbyEntityForTest(1000 + i, 30.0f + (i * 0.1f), 0.0f, 10.0f, 0.3f);
            }
            tracker.addNearbyEntityForTest(42, 0.25f, 0.0f, 2.0f, 0.3f);

            Matrix4f pose1 = new Matrix4f().translation(0.25f, 0.0f, 2.0f);
            int slot1 = tracker.recordPartPose(7, pose1, 0.0f, 0.0f, 0.0f);
            assertTrue(slot1 >= 1 && slot1 <= ModelPartMotionTracker.MAX_PART_SLOTS,
                    "Close mob must get an active affine motion slot on frame 1, got " + slot1);
            long base = mats.ptr + (long) (slot1 - 1) * 48L;
            assertEquals(-0.25f, MemoryUtil.memGetFloat(base + 12L), 1e-4f,
                    "currToPrev translation X must recover exact previous position");
            tracker.endFrame();
        } finally {
            MemoryUtil.memFree(mats.buffer);
            MemoryUtil.memFree(flags.buffer);
        }
    }

    @Test
    void crowdedMobsDoNotStealEachOthersPartSlotWhileMultiLayerReusesSlot() {
        ModelPartMotionTracker tracker = new ModelPartMotionTracker();
        MappedBuffer mats = new MappedBuffer(ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES);
        MappedBuffer flags = new MappedBuffer(ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4 * Float.BYTES);
        try {
            // Two crowded chickens (ids 10 and 11) standing only 0.25m apart, sharing the same ModelPart id 5.
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, false, mats, flags);
            tracker.addNearbyEntityForTest(10, 0.00f, 0.0f, 2.0f, 0.3f);
            tracker.addNearbyEntityForTest(11, 0.25f, 0.0f, 2.0f, 0.3f);
            Matrix4f poseA0 = new Matrix4f().translation(0.00f, 0.0f, 2.0f);
            Matrix4f poseB0 = new Matrix4f().translation(0.25f, 0.0f, 2.0f);
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, tracker.recordPartPose(5, poseA0, 0.0f, 0.0f, 0.0f));
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, tracker.recordPartPose(5, poseB0, 0.0f, 0.0f, 0.0f));
            tracker.endFrame();

            // Frame 1: Chicken A moves +0.10m in +X, Chicken B moves -0.15m in +X (so B's part is even closer to A!).
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, true, mats, flags);
            tracker.addNearbyEntityForTest(10, 0.10f, 0.0f, 2.0f, 0.3f);
            tracker.addNearbyEntityForTest(11, 0.10f, 0.0f, 2.0f, 0.3f);

            Matrix4f poseA1 = new Matrix4f().translation(0.10f, 0.0f, 2.0f);
            Matrix4f poseB1 = new Matrix4f().translation(0.10f, 0.12f, 2.0f);
            int slotA = tracker.recordPartPose(5, poseA1, 0.0f, 0.0f, 0.0f);
            // Multi-layer pass on Chicken A (identical pose) must reuse slotA.
            int slotAOverlay = tracker.recordPartPose(5, poseA1, 0.0f, 0.0f, 0.0f);
            assertEquals(slotA, slotAOverlay, "Multi-layer pass on same mob must reuse its motion slot");

            // Scaled armor/wool/saddle overlay pass on Chicken A (same center, 1.12x scale) must also reuse slotA.
            Matrix4f poseAArmor = new Matrix4f().translation(0.10f, 0.0f, 2.0f).scale(1.12f, 1.12f, 1.12f);
            int slotAArmor = tracker.recordPartPose(5, poseAArmor, 0.0f, 0.0f, 0.0f);
            assertEquals(slotA, slotAArmor, "Scaled multi-layer armor/wool/saddle pass must reuse its mob's motion slot");

            // Chicken B (different pose) must NOT steal slotA and must get its own distinct slot.
            int slotB = tracker.recordPartPose(5, poseB1, 0.0f, 0.0f, 0.0f);
            assertTrue(slotA >= 1 && slotB >= 1 && slotA != slotB,
                    "Crowded mobs must receive distinct part motion slots (got slotA=" + slotA + ", slotB=" + slotB + ")");
            tracker.endFrame();
        } finally {
            MemoryUtil.memFree(mats.buffer);
            MemoryUtil.memFree(flags.buffer);
        }
    }

    @Test
    void uboRawCopySourceSnapshotsShadowBytesAndZeroesTail() {
        UBO ubo = new UBO("Projection", 0, 1, 64, null);
        ByteBuffer src = MemoryUtil.memAlloc(64);
        ByteBuffer dst = MemoryUtil.memCalloc(64);
        try {
            long srcPtr = MemoryUtil.memAddress(src);
            long dstPtr = MemoryUtil.memAddress(dst);

            Matrix4f projA = new Matrix4f().perspective((float) Math.toRadians(70.0), 16.0f / 9.0f, 0.05f, Float.POSITIVE_INFINITY);
            projA.getToAddress(srcPtr);

            ubo.setRawCopySource(srcPtr, 64);
            ubo.update(dstPtr);
            for (int i = 0; i < 16; i++) {
                assertEquals(MemoryUtil.memGetFloat(srcPtr + (long) i * 4L),
                        MemoryUtil.memGetFloat(dstPtr + (long) i * 4L), 0.0f);
            }

            // Mutating src after update must not affect already-snapshotted dst (frame-N isolation).
            float saved0 = MemoryUtil.memGetFloat(dstPtr);
            MemoryUtil.memPutFloat(srcPtr, 999.0f);
            assertEquals(saved0, MemoryUtil.memGetFloat(dstPtr), 0.0f);

            // Partial slice copies exact prefix and zeroes trailing bytes.
            MemoryUtil.memPutFloat(srcPtr, 42.0f);
            MemoryUtil.memPutFloat(dstPtr + 60L, 123.0f);
            ubo.setRawCopySource(srcPtr, 16);
            ubo.update(dstPtr);
            assertEquals(42.0f, MemoryUtil.memGetFloat(dstPtr), 0.0f);
            assertEquals(0.0f, MemoryUtil.memGetFloat(dstPtr + 60L), 0.0f);

            // Clearing raw copy source leaves dst untouched on subsequent update when uniform list is empty.
            ubo.clearRawCopySource();
            MemoryUtil.memPutFloat(srcPtr, -7.0f);
            ubo.update(dstPtr);
            assertEquals(42.0f, MemoryUtil.memGetFloat(dstPtr), 0.0f);
        } finally {
            MemoryUtil.memFree(src);
            MemoryUtil.memFree(dst);
        }
    }

    @Test
    void glowSquidTentaclesAtAllOrientationsMatchSelfLitBitsetInsteadOfStaticBlockEntity() {
        ModelPartMotionTracker tracker = new ModelPartMotionTracker();
        MappedBuffer mats = new MappedBuffer(ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES);
        MappedBuffer selfLitFlags = new MappedBuffer(ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4 * Float.BYTES);
        try {
            // GlowSquid 0.8^3 AABB centered at (0, 0.4, -3.0), halfExtent = 0.4, with Squid tentacle padding.
            float padXZ = (float) ModelPartMotionTracker.SQUID_ENTITY_PAD_XZ;
            float padYMin = (float) ModelPartMotionTracker.SQUID_ENTITY_PAD_Y_MIN;
            float padYMax = (float) ModelPartMotionTracker.SQUID_ENTITY_PAD_Y_MAX;

            // Tentacle centers in SquidModel:
            //   - Upright (xBodyRot = 0): center at ey - 0.70 = (0.0, -0.70, -3.0)
            //   - Horizontal flopping on floor (xBodyRot = 90): center 1.30 m behind body = (1.30, 0.45, -3.0)
            Matrix4f bodyPose = new Matrix4f().translation(0.0f, 0.30f, -3.0f);
            Matrix4f uprightTentaclePose = new Matrix4f().translation(0.0f, -0.70f, -3.0f);
            Matrix4f horizTentaclePose = new Matrix4f().translation(1.30f, 0.45f, -3.0f);

            // Frame 0: initial registration must classify body AND both tentacle orientations as dynamic entity (NOT static BE)
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, false, mats, selfLitFlags);
            tracker.addNearbyEntityForTest(77, 0.0f, 0.4f, -3.0f, 0.4f, padXZ, padYMin, padYMax, true, false);
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, tracker.recordPartPose(10, bodyPose, 0.0f, 0.0f, 0.0f));
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, tracker.recordPartPose(11, uprightTentaclePose, 0.0f, 0.0f, 0.0f));
            assertEquals(ModelPartMotionTracker.SLOT_FIRST_FRAME, tracker.recordPartPose(12, horizTentaclePose, 0.0f, 0.0f, 0.0f));
            tracker.endFrame();

            // Frame 1: steady-state slots must all be in 1..192 AND have their HybridPartSelfLit bit set
            tracker.beginFrameForTest(0.0, 64.0, 0.0, 0.0, 64.0, 0.0, true, mats, selfLitFlags);
            tracker.addNearbyEntityForTest(77, 0.0f, 0.4f, -3.0f, 0.4f, padXZ, padYMin, padYMax, true, false);
            int bodySlot = tracker.recordPartPose(10, bodyPose, 0.0f, 0.0f, 0.0f);
            int uprightSlot = tracker.recordPartPose(11, uprightTentaclePose, 0.0f, 0.0f, 0.0f);
            int horizSlot = tracker.recordPartPose(12, horizTentaclePose, 0.0f, 0.0f, 0.0f);
            tracker.endFrame();

            for (int slot : new int[]{bodySlot, uprightSlot, horizSlot}) {
                assertTrue(slot >= 1 && slot <= ModelPartMotionTracker.MAX_PART_SLOTS,
                        "GlowSquid part must get an active dynamic slot, got " + slot);
                int bit = slot - 1;
                int word = Math.round(MemoryUtil.memGetFloat(selfLitFlags.ptr + (long) (bit >> 4) * 4L));
                assertTrue((word & (1 << (bit & 15))) != 0,
                        "GlowSquid part slot " + slot + " must have HybridPartSelfLit bit set");
            }
        } finally {
            MemoryUtil.memFree(mats.buffer);
            MemoryUtil.memFree(selfLitFlags.buffer);
        }
    }
}

package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.rt.RtBufferUtil;
import net.vulkanmod.vulkan.hybrid.rt.SectionBlasPool;
import net.vulkanmod.vulkan.hybrid.rt.SectionVertexMetaBuffer;
import net.vulkanmod.vulkan.hybrid.rt.TlasBuilder;
import org.joml.Matrix3f;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class EntityPartProxyCollectorTest {

    @Test
    void packEntityCustomIndexMatchesGlslUnpackBitLayout() {
        int[][] cases = {
                {0, 0, 0, 0, 0},
                {255, 255, 255, 15, 1},
                {242, 169, 34, 12, 0},   // Blaze
                {200, 196, 188, 0, 1},   // IronGolem (glossy)
                {77, 168, 68, 0, 0},     // Creeper
                {56, 214, 196, 9, 0},    // GlowSquid
                {232, 144, 255, 14, 1},  // EndCrystal
                {158, 139, 122, 3, 0}    // Default entity
        };

        for (int[] tc : cases) {
            int r8 = tc[0], g8 = tc[1], b8 = tc[2], emit4 = tc[3];
            boolean glossy = tc[4] != 0;

            int packed = EntityPartProxyCollector.packEntityCustomIndex(r8, g8, b8, emit4, glossy);

            // Must fit in 24-bit VkAccelerationStructureInstanceKHR.instanceCustomIndex
            assertEquals(0, packed & 0xFF000000, "Packed customIndex must fit in 24 bits");
            // Bit 23 must be set and >= RT_MAX_META_SLOTS (16384)
            assertNotEquals(0, packed & EntityPartProxyCollector.ENTITY_INDEX_BIT, "Bit 23 entity marker must be set");
            assertTrue(packed >= SectionVertexMetaBuffer.MAX_SLOTS, "Entity customIndex must be >= RT_MAX_META_SLOTS");

            // Exact GLSL rtUnpackEntityPart mirror:
            float rSrgb = (packed & 0x3F) * (1.0f / 63.0f);
            float gSrgb = ((packed >> 6) & 0x3F) * (1.0f / 63.0f);
            float bSrgb = ((packed >> 12) & 0x3F) * (1.0f / 63.0f);
            float emitStrength = ((packed >> 18) & 0xF) * (3.0f / 15.0f);
            boolean decodedGlossy = ((packed >> 22) & 1) != 0;

            float expR = r8 / 255.0f;
            float expG = g8 / 255.0f;
            float expB = b8 / 255.0f;
            assertEquals(expR, rSrgb, 1.0f / 63.0f, "R6 roundtrip");
            assertEquals(expG, gSrgb, 1.0f / 63.0f, "G6 roundtrip");
            assertEquals(expB, bSrgb, 1.0f / 63.0f, "B6 roundtrip");
            assertEquals(expR * expR, rSrgb * rSrgb, 0.035f, "Linear R roundtrip");
            assertEquals(expG * expG, gSrgb * gSrgb, 0.035f, "Linear G roundtrip");
            assertEquals(expB * expB, bSrgb * bSrgb, 0.035f, "Linear B roundtrip");
            assertEquals(emit4 * (3.0f / 15.0f), emitStrength, 1e-6f, "Emit4 roundtrip");
            assertEquals(glossy, decodedGlossy, "Glossy flag roundtrip");
        }
    }

    @Test
    void terrainInvalidCustomIndexNeverCollidesWithEntityBitOrMetaSlots() {
        assertEquals(SectionBlasPool.MAX_ENTRIES, SectionVertexMetaBuffer.MAX_SLOTS,
                "SectionVertexMetaBuffer.MAX_SLOTS must match SectionBlasPool.MAX_ENTRIES to prevent slot exhaustion");
        assertEquals(0, RtBufferUtil.INVALID_TERRAIN_CUSTOM_INDEX & EntityPartProxyCollector.ENTITY_INDEX_BIT,
                "INVALID_TERRAIN_CUSTOM_INDEX must have bit 23 clear so rtIsEntityHit() never returns true for terrain");
        assertEquals(0, RtBufferUtil.INVALID_TERRAIN_CUSTOM_INDEX & 0xFF000000,
                "INVALID_TERRAIN_CUSTOM_INDEX must fit in 24-bit instanceCustomIndex");
        assertTrue(RtBufferUtil.INVALID_TERRAIN_CUSTOM_INDEX >= SectionVertexMetaBuffer.MAX_SLOTS,
                "INVALID_TERRAIN_CUSTOM_INDEX must be >= SectionVertexMetaBuffer.MAX_SLOTS");
    }

    @Test
    void obbMatrixTransformsLocalCubeCornersAndRotatedNonUniformNormalsAccurately() {
        // Pose with translation, arbitrary 3D rotation, and mirrored negative X scale (e.g. mirrored limb)
        Matrix4f pose = new Matrix4f()
                .translate(4.25f, -1.5f, 9.75f)
                .rotateY((float) Math.toRadians(37.0))
                .rotateX((float) Math.toRadians(-24.0))
                .rotateZ((float) Math.toRadians(13.0))
                .scale(-1.0f, 1.0f, 1.0f);

        float minX = -4.0f, minY = 0.0f, minZ = -2.0f;
        float maxX = 4.0f, maxY = 12.0f, maxZ = 2.0f;

        float[] mat12 = new float[12];
        assertTrue(EntityPartProxyCollector.computeCubeObbMatrix(pose, minX, minY, minZ, maxX, maxY, maxZ, mat12, 0));

        // 1. Verify all 8 unit-cube corners [0,1]^3 map identically to pose * localCorner
        Vector3f expected = new Vector3f();
        for (int ci = 0; ci < 8; ci++) {
            float u = (ci & 1) != 0 ? 1.0f : 0.0f;
            float v = (ci & 2) != 0 ? 1.0f : 0.0f;
            float w = (ci & 4) != 0 ? 1.0f : 0.0f;

            float lx = (minX + u * (maxX - minX)) / 16.0f;
            float ly = (minY + v * (maxY - minY)) / 16.0f;
            float lz = (minZ + w * (maxZ - minZ)) / 16.0f;
            pose.transformPosition(lx, ly, lz, expected);

            float wx = mat12[0] * u + mat12[1] * v + mat12[2] * w + mat12[3];
            float wy = mat12[4] * u + mat12[5] * v + mat12[6] * w + mat12[7];
            float wz = mat12[8] * u + mat12[9] * v + mat12[10] * w + mat12[11];

            assertEquals(expected.x, wx, 1e-5f, "Corner X mismatch for ci=" + ci);
            assertEquals(expected.y, wy, 1e-5f, "Corner Y mismatch for ci=" + ci);
            assertEquals(expected.z, wz, 1e-5f, "Corner Z mismatch for ci=" + ci);
        }

        // 2. Verify GLSL `normalize(mat3(objToWorld) * objFaceN)` matches exact `normalize(inverse(transpose(M3)) * objFaceN)`
        //    (up to sign, which GLSL orients against incoming rayDir) for all 6 cardinal unit-cube face normals.
        Matrix3f m3 = new Matrix3f(
                mat12[0], mat12[4], mat12[8],   // col 0
                mat12[1], mat12[5], mat12[9],   // col 1
                mat12[2], mat12[6], mat12[10]   // col 2
        );
        Matrix3f invTranspose = new Matrix3f(m3).invert().transpose();

        Vector3f[] cardinalFaces = {
                new Vector3f(0, 0, -1),
                new Vector3f(0, 0, 1),
                new Vector3f(-1, 0, 0),
                new Vector3f(1, 0, 0),
                new Vector3f(0, -1, 0),
                new Vector3f(0, 1, 0)
        };

        for (Vector3f axis : cardinalFaces) {
            Vector3f fastN = m3.transform(new Vector3f(axis)).normalize();
            Vector3f exactN = invTranspose.transform(new Vector3f(axis)).normalize();
            float absDot = Math.abs(fastN.dot(exactN));
            assertEquals(1.0f, absDot, 1e-5f, "Rotated non-uniform OBB normal must match inverse-transpose for axis " + axis);
        }
    }

    @Test
    void unitCubeIndicesMatchGlslSixEntryFaceNormalLut() {
        short[] indices = TlasBuilder.UNIT_CUBE_INDICES;
        float[] verts = TlasBuilder.UNIT_CUBE_VERTS;
        assertEquals(36, indices.length, "Unit cube must have 12 triangles (36 indices)");

        // Must match RT_UNIT_CUBE_FACE_NORMALS[6] in rt_hit_fetch.glsl
        Vector3f[] expectedFaceNormals = {
                new Vector3f(0.0f, 0.0f, -1.0f), // face 0: prim 0, 1 (-Z)
                new Vector3f(0.0f, 0.0f, 1.0f),  // face 1: prim 2, 3 (+Z)
                new Vector3f(-1.0f, 0.0f, 0.0f), // face 2: prim 4, 5 (-X)
                new Vector3f(1.0f, 0.0f, 0.0f),  // face 3: prim 6, 7 (+X)
                new Vector3f(0.0f, -1.0f, 0.0f), // face 4: prim 8, 9 (-Y)
                new Vector3f(0.0f, 1.0f, 0.0f)   // face 5: prim 10, 11 (+Y)
        };

        for (int prim = 0; prim < 12; prim++) {
            int i0 = indices[prim * 3];
            int i1 = indices[prim * 3 + 1];
            int i2 = indices[prim * 3 + 2];

            Vector3f v0 = new Vector3f(verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2]);
            Vector3f v1 = new Vector3f(verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2]);
            Vector3f v2 = new Vector3f(verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2]);

            Vector3f e1 = v1.sub(v0, new Vector3f());
            Vector3f e2 = v2.sub(v0, new Vector3f());
            Vector3f triN = e1.cross(e2, new Vector3f()).normalize();

            Vector3f lutN = expectedFaceNormals[prim >> 1];
            assertEquals(lutN.x, triN.x, 1e-5f, "Normal X mismatch for prim=" + prim);
            assertEquals(lutN.y, triN.y, 1e-5f, "Normal Y mismatch for prim=" + prim);
            assertEquals(lutN.z, triN.z, 1e-5f, "Normal Z mismatch for prim=" + prim);
        }
    }

    @Test
    void flatPlanesThickenAndMicroCubesSkipSafely() {
        Matrix4f id = new Matrix4f().identity();
        float[] mat12 = new float[12];

        // Degenerate micro-cube (< 0.04m max dim) must be rejected
        assertFalse(EntityPartProxyCollector.computeCubeObbMatrix(id, 0, 0, 0, 0.5f, 0.5f, 0.5f, mat12, 0));

        // Flat cape/wing (dz = 0, dx = 10/16 = 0.625, dy = 16/16 = 1.0) must thicken to 0.02m centered
        assertTrue(EntityPartProxyCollector.computeCubeObbMatrix(id, -5.0f, 0.0f, 0.0f, 5.0f, 16.0f, 0.0f, mat12, 0));
        assertEquals(0.02f, mat12[10], 1e-6f, "Thin Z axis must thicken to 0.02m");
        assertEquals(-0.01f, mat12[11], 1e-6f, "Thickened thin axis must stay centered at z=0");
    }

    @Test
    void firstPersonPivotedHeadHasFullMinecraftCubeProportionsAndRightHandedBasis() {
        float[] mat12 = new float[12];
        float neckY = -1.62f + 0.703f + 0.703f; // -0.214f (1.406 m above feet)
        float size = 0.469f;

        // Looking level along +Z (yaw = 0, pitch = 0): full 0.469^3 cube rising above eye (0.0) to +0.255
        EntityPartProxyCollector.computePivotedHeadObbMatrix(0.0f, neckY, 0.0f, size, 0.0f, 0.0f, mat12, 0);
        float bottomCenterY = mat12[4] * 0.5f + mat12[5] * 0.0f + mat12[6] * 0.5f + mat12[7];
        float topCenterY = mat12[4] * 0.5f + mat12[5] * 1.0f + mat12[6] * 0.5f + mat12[7];
        assertEquals(neckY, bottomCenterY, 1e-5f, "Head bottom-center must sit on neck");
        assertEquals(neckY + size, topCenterY, 1e-5f, "Head crown must reach full 1.875m height");
        assertTrue(topCenterY > 0.24f, "Standing head crown must extend above camera eye");

        // Rotated head (yaw = 35 deg, pitch = +30 deg looking down): orthonormal right-handed basis, bottom-center still at neck
        float yaw = (float) Math.toRadians(35.0);
        float pitch = (float) Math.toRadians(30.0);
        EntityPartProxyCollector.computePivotedHeadObbMatrix(1.0f, neckY, -2.0f, size, yaw, pitch, mat12, 0);

        Vector3f colX = new Vector3f(mat12[0], mat12[4], mat12[8]);
        Vector3f colY = new Vector3f(mat12[1], mat12[5], mat12[9]);
        Vector3f colZ = new Vector3f(mat12[2], mat12[6], mat12[10]);
        assertEquals(size, colX.length(), 1e-5f);
        assertEquals(size, colY.length(), 1e-5f);
        assertEquals(size, colZ.length(), 1e-5f);
        assertEquals(0.0f, colX.dot(colY), 1e-5f);
        assertEquals(0.0f, colX.dot(colZ), 1e-5f);
        assertEquals(0.0f, colY.dot(colZ), 1e-5f);
        assertTrue(colX.cross(colY, new Vector3f()).dot(colZ) > 0.0f, "Head OBB basis must be right-handed (det > 0)");

        float pNeckX = mat12[0] * 0.5f + mat12[2] * 0.5f + mat12[3];
        float pNeckY = mat12[4] * 0.5f + mat12[6] * 0.5f + mat12[7];
        float pNeckZ = mat12[8] * 0.5f + mat12[10] * 0.5f + mat12[11];
        assertEquals(1.0f, pNeckX, 1e-5f);
        assertEquals(neckY, pNeckY, 1e-5f);
        assertEquals(-2.0f, pNeckZ, 1e-5f);
    }

    @Test
    void signCubesRecordCapturedBlockKeyEvenWhenOverlappingNearbyEntityAndDeduplicate() {
        EntityPartProxyCollector collector = new EntityPartProxyCollector();
        // Camera at (10.2, 65.6, -4.3), standing right next to a sign at block (10, 64, -5).
        collector.beginFrameForTest(10.2, 65.6, -4.3);
        // Nearby mob overlapping the sign block at cam-relative (-0.2, -1.1, -0.7).
        collector.addNearbyEntityForTest(99, -0.2f, -1.1f, -0.7f, 0.45f);

        net.vulkanmod.render.model.CubeModel signBoard = new net.vulkanmod.render.model.CubeModel();
        signBoard.minX = -12.0f; signBoard.minY = -14.0f; signBoard.minZ = -1.0f;
        signBoard.maxX = 12.0f;  signBoard.maxY = -2.0f;  signBoard.maxZ = 1.0f;

        net.vulkanmod.render.model.CubeModel signPost = new net.vulkanmod.render.model.CubeModel();
        signPost.minX = -1.0f; signPost.minY = -2.0f; signPost.minZ = -1.0f;
        signPost.maxX = 1.0f;  signPost.maxY = 12.0f; signPost.maxZ = 1.0f;

        // StandingSignRenderer pose: translate to block center (10.5, 64.5, -4.5) cam-rel, rotate Y, scale (2/3, -2/3, -2/3).
        Matrix4f signPose = new Matrix4f()
                .translate((float) (10.5 - 10.2), (float) (64.5 - 65.6), (float) (-4.5 - (-4.3)))
                .rotateY((float) Math.toRadians(22.5))
                .scale(0.6666667f, -0.6666667f, -0.6666667f);

        collector.recordModelPartCube(signPose, signBoard, 0xFFFFFFFF);
        collector.recordModelPartCube(signPose, signPost, 0xFFFFFFFF);

        assertTrue(collector.isBlockAlreadyCaptured(10, 64, -5),
                "Sign block must be marked captured even when a nearby entity overlaps it");
        assertEquals(1, collector.getCapturedBeKeyCount(),
                "Multiple cubes inside the same block must deduplicate to a single capturedBeKey");
        assertEquals(2, collector.getObbCount(),
                "Both sign board and post OBBs must be captured");
    }
}

package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.EntityPartProxyCollector;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;

import static org.lwjgl.vulkan.KHRAccelerationStructure.*;
import static org.lwjgl.vulkan.KHRRayTracingPositionFetch.VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/**
 * Per-frame ring-buffered TLAS builder with a 64-block snapped anchor,
 * fixed TLAS handles for zero descriptor churn, and a shared unit-cube BLAS
 * for dynamic entity/block-entity proxy AABBs.
 */
public final class TlasBuilder {

    public static final int INITIAL_INSTANCE_CAPACITY = 4096;
    public static final int MAX_ENTITY_PROXIES = 512;
    public static final float ANCHOR_SNAP_BLOCKS = 64.0f;
    public static final float ANCHOR_RECENTER_DIST = 128.0f;

    private static final int INSTANCE_SIZE = VkAccelerationStructureInstanceKHR.SIZEOF;
    // 6 chunks (96m = 80m + 16m chunk padding) deterministic distance gate for RT_FLAG_HAS_COLORED_GLASS
    private static final int COLORED_GLASS_NEARBY_CHUNKS = 6;
    private static final int COLORED_GLASS_NEARBY_CHUNKS_SQ =
            COLORED_GLASS_NEARBY_CHUNKS * COLORED_GLASS_NEARBY_CHUNKS;

    private static final int AS_STORAGE_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int INPUT_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int SCRATCH_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    public static final float[] UNIT_CUBE_VERTS = {
            0f, 0f, 0f,
            1f, 0f, 0f,
            1f, 1f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f,
            1f, 0f, 1f,
            1f, 1f, 1f,
            0f, 1f, 1f
    };

    public static final short[] UNIT_CUBE_INDICES = {
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
            0, 1, 5, 0, 5, 4, // -Y
            3, 7, 6, 3, 6, 2  // +Y
    };

    private int framesNum = 0;
    private long[] tlasHandles;
    private long[] tlasDevAddrs;
    private Buffer[] tlasBuffers;
    private Buffer[] instanceBuffers;
    private int[] instanceCapacities;
    private long[] tlasGeneration;
    private long[] builtSlotGen;
    private boolean[] slotHasNearbyColoredGlass;
    private int[] slotInstanceCount;

    private Buffer scratchBuffer;
    private long scratchSize = 0L;

    // Shared unit-cube [0,1]^3 BLAS for entity/BE proxies
    private long entityBoxBlasHandle = VK_NULL_HANDLE;
    private long entityBoxBlasDevAddr = 0L;
    private Buffer entityBoxBlasBuffer;
    private Buffer entityBoxVertBuffer;
    private Buffer entityBoxIdxBuffer;
    private boolean entityBoxBuilt = false;

    private double anchorX = 0.0;
    private double anchorY = 0.0;
    private double anchorZ = 0.0;
    private boolean anchorInitialized = false;
    private float camOffsetX = 0.0f;
    private float camOffsetY = 0.0f;
    private float camOffsetZ = 0.0f;
    private int lastInstanceCount = 0;
    private boolean loggedFirstNonEmptyTlas = false;
    private long lastSceneSig = Long.MIN_VALUE;
    private boolean hasNearbyColoredGlass = false;

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0 || DeviceManager.vkDevice == null || !DeviceManager.rayQuerySupported) {
            return;
        }
        this.framesNum = framesNum;
        this.tlasHandles = new long[framesNum];
        this.tlasDevAddrs = new long[framesNum];
        this.tlasBuffers = new Buffer[framesNum];
        this.instanceBuffers = new Buffer[framesNum];
        this.instanceCapacities = new int[framesNum];
        this.tlasGeneration = new long[framesNum];
        this.builtSlotGen = new long[framesNum];
        Arrays.fill(this.builtSlotGen, Long.MIN_VALUE);
        this.slotHasNearbyColoredGlass = new boolean[framesNum];
        this.slotInstanceCount = new int[framesNum];
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;

        this.scratchSize = 4L * 1024L * 1024L;
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtTlasScratch",
                this.scratchSize,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );

        for (int i = 0; i < framesNum; i++) {
            this.instanceCapacities[i] = INITIAL_INSTANCE_CAPACITY;
            this.instanceBuffers[i] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtInstances_" + i,
                    (long) INITIAL_INSTANCE_CAPACITY * INSTANCE_SIZE,
                    INPUT_USAGE,
                    MemoryTypes.HOST_MEM,
                    false
            );
            allocateTlasForFrame(i, INITIAL_INSTANCE_CAPACITY);
        }

        createUnitCubeBuffers();
    }

    public void recreateForFrames(int framesNum) {
        init(framesNum);
    }

    public void resetAnchor() {
        this.anchorInitialized = false;
        this.camOffsetX = 0.0f;
        this.camOffsetY = 0.0f;
        this.camOffsetZ = 0.0f;
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;
        if (this.builtSlotGen != null) {
            Arrays.fill(this.builtSlotGen, Long.MIN_VALUE);
        }
    }

    /**
     * Updates the per-frame TLAS if scene geometry, snapped chunk window, anchor, or entity proxies
     * changed since this ring slot was last built.
     *
     * @return {@code true} if an acceleration structure build was recorded on {@code cmd}
     */
    public boolean build(
            VkCommandBuffer cmd,
            int frameIndex,
            SectionBlasPool blasPool,
            double camX,
            double camY,
            double camZ,
            EntityPartProxyCollector proxyCollector
    ) {
        if (this.framesNum <= 0 || frameIndex < 0 || frameIndex >= this.framesNum || DeviceManager.vkDevice == null) {
            return false;
        }

        updateAnchor(camX, camY, camZ);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            boolean builtAny = false;
            if (!this.entityBoxBuilt) {
                buildUnitCubeBlas(cmd, stack);
                if (this.entityBoxBuilt) {
                    builtAny = true;
                }
            }

            // Snap culling & nearby colored-glass checks to chunk coordinates (the RT_RADIUS_CHUNKS + 1
            // margin already pads by a full chunk) so static/intra-chunk frames skip redundant TLAS builds.
            int camSecX = Math.floorDiv((int) Math.floor(camX), 16);
            int camSecY = Math.floorDiv((int) Math.floor(camY), 16);
            int camSecZ = Math.floorDiv((int) Math.floor(camZ), 16);
            int rtRadius = HybridConfig.RT_RADIUS_CHUNKS;
            int radiusChunks = rtRadius + 1;
            int radiusChunksSq = radiusChunks * radiusChunks;

            int rawProxyCount = (proxyCollector != null) ? proxyCollector.getObbCount() : 0;
            int maxProxies = (this.entityBoxBuilt && rawProxyCount > 0)
                    ? Math.min(rawProxyCount, MAX_ENTITY_PROXIES)
                    : 0;
            long blasGen = (blasPool != null) ? blasPool.getChangeGeneration() : 0L;
            long sceneSig = computeSceneSignature(
                    blasGen, camSecX, camSecY, camSecZ, rtRadius, maxProxies, proxyCollector);

            if (sceneSig == this.lastSceneSig
                    && this.builtSlotGen != null
                    && this.builtSlotGen[frameIndex] == sceneSig
                    && this.tlasHandles[frameIndex] != VK_NULL_HANDLE) {
                this.hasNearbyColoredGlass = this.slotHasNearbyColoredGlass[frameIndex];
                this.lastInstanceCount = this.slotInstanceCount[frameIndex];
                return builtAny;
            }

            // Grow instance buffer if needed.
            int maxTerrain = blasPool != null ? blasPool.getActiveEntryCount() : 0;
            int maxNeeded = Math.min(
                    maxTerrain + maxProxies,
                    (int) Math.min(Integer.MAX_VALUE, DeviceManager.rtCapabilities.maxInstanceCount())
            );
            if (maxNeeded > this.instanceCapacities[frameIndex]) {
                growInstanceBuffer(frameIndex, maxNeeded);
            }

            long dstBase = this.instanceBuffers[frameIndex].getDataPtr();
            int instanceCount = 0;
            int cap = this.instanceCapacities[frameIndex];
            boolean nearbyColoredGlass = false;

            if (dstBase != 0L && blasPool != null) {
                for (int i = 0; i < maxTerrain && instanceCount < cap; i++) {
                    int e = blasPool.getActiveEntryIndex(i);
                    if (!blasPool.isEntryReady(e)) {
                        continue;
                    }
                    int secX = blasPool.getEntrySecX(e);
                    int secY = blasPool.getEntrySecY(e);
                    int secZ = blasPool.getEntrySecZ(e);
                    int dSecX = secX - camSecX;
                    int dSecZ = secZ - camSecZ;
                    if (dSecX * dSecX + dSecZ * dSecZ > radiusChunksSq) {
                        continue;
                    }

                    long blasAddr = blasPool.getEntryAsDevAddr(e);
                    if (blasAddr == 0L) {
                        continue;
                    }
                    int layer = blasPool.getEntryLayer(e);
                    if (layer == SectionBlasPool.LAYER_COLORED_GLASS && !nearbyColoredGlass) {
                        int dSecY = secY - camSecY;
                        if (dSecX * dSecX + dSecY * dSecY + dSecZ * dSecZ <= COLORED_GLASS_NEARBY_CHUNKS_SQ) {
                            nearbyColoredGlass = true;
                        }
                    }
                    int mask = switch (layer) {
                        case SectionBlasPool.LAYER_CUTOUT -> RtBufferUtil.MASK_LEAVES;
                        case SectionBlasPool.LAYER_COLORED_GLASS -> RtBufferUtil.MASK_COLORED_GLASS;
                        default -> RtBufferUtil.MASK_SOLID;
                    };
                    int rawSlot = blasPool.getEntrySlot(e);
                    int slot = (rawSlot >= 0 && rawSlot < SectionVertexMetaBuffer.MAX_SLOTS)
                            ? rawSlot
                            : RtBufferUtil.INVALID_TERRAIN_CUSTOM_INDEX;

                    float tx = (float) (secX * 16.0 - this.anchorX) + RtBufferUtil.SECTION_POS_OFFSET;
                    float ty = (float) (secY * 16.0 - this.anchorY) + RtBufferUtil.SECTION_POS_OFFSET;
                    float tz = (float) (secZ * 16.0 - this.anchorZ) + RtBufferUtil.SECTION_POS_OFFSET;

                    writeInstanceRaw(
                            dstBase + (long) instanceCount * INSTANCE_SIZE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            RtBufferUtil.SNORM_POSITION_SCALE,
                            tx, ty, tz,
                            slot,
                            mask,
                            0,
                            VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
                            blasAddr
                    );
                    instanceCount++;
                }

                if (maxProxies > 0 && proxyCollector != null && this.entityBoxBlasDevAddr != 0L) {
                    float[] mats = proxyCollector.getObbMatrices();
                    for (int p = 0; p < maxProxies && instanceCount < cap; p++) {
                        int off = p * 12;
                        float r00 = mats[off], r01 = mats[off + 1], r02 = mats[off + 2];
                        float r03 = mats[off + 3] + this.camOffsetX;
                        float r10 = mats[off + 4], r11 = mats[off + 5], r12 = mats[off + 6];
                        float r13 = mats[off + 7] + this.camOffsetY;
                        float r20 = mats[off + 8], r21 = mats[off + 9], r22 = mats[off + 10];
                        float r23 = mats[off + 11] + this.camOffsetZ;
                        if (!Float.isFinite(r00) || !Float.isFinite(r01) || !Float.isFinite(r02) || !Float.isFinite(r03)
                                || !Float.isFinite(r10) || !Float.isFinite(r11) || !Float.isFinite(r12) || !Float.isFinite(r13)
                                || !Float.isFinite(r20) || !Float.isFinite(r21) || !Float.isFinite(r22) || !Float.isFinite(r23)) {
                            continue;
                        }
                        int customIndex = proxyCollector.getObbCustomIndex(p);
                        boolean isTranslucent = proxyCollector.isObbTranslucent(p);
                        if (isTranslucent) {
                            nearbyColoredGlass = true;
                        }
                        int instanceMask = isTranslucent
                                ? RtBufferUtil.MASK_COLORED_GLASS
                                : RtBufferUtil.MASK_ENTITY;
                        writeInstanceAffineRaw(
                                dstBase + (long) instanceCount * INSTANCE_SIZE,
                                r00, r01, r02, r03,
                                r10, r11, r12, r13,
                                r20, r21, r22, r23,
                                customIndex,
                                instanceMask,
                                0,
                                VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
                                this.entityBoxBlasDevAddr
                        );
                        instanceCount++;
                    }
                }
            }

            this.lastInstanceCount = instanceCount;
            this.hasNearbyColoredGlass = nearbyColoredGlass;
            if (instanceCount > 0 && !this.loggedFirstNonEmptyTlas) {
                Initializer.LOGGER.info(
                        "[TlasBuilder] First non-empty TLAS built: instances={}, anchor=({}, {}, {}), entityProxies={}",
                        instanceCount, this.anchorX, this.anchorY, this.anchorZ, maxProxies);
                this.loggedFirstNonEmptyTlas = true;
            }

            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR)
                    .flags(0);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);
            geomBuf.get(0).geometry().instances().data()
                    .deviceAddress(this.instanceBuffers[frameIndex].getDeviceAddress());

            VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
            VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
            buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                    .flags(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                    .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                    .geometryCount(1)
                    .pGeometries(geomBuf);

            IntBuffer maxPrimCount = stack.ints(instanceCount);
            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    maxPrimCount,
                    sizesInfo
            );

            if (this.tlasBuffers[frameIndex] == null
                    || sizesInfo.accelerationStructureSize() > this.tlasBuffers[frameIndex].getBufferSize()) {
                allocateTlasForFrame(frameIndex, Math.max(this.instanceCapacities[frameIndex], Math.max(instanceCount, 1)));
            }
            if (this.tlasHandles[frameIndex] == VK_NULL_HANDLE) {
                return builtAny;
            }
            if (sizesInfo.buildScratchSize() > this.scratchSize) {
                growScratchBuffer(Math.max(this.scratchSize * 2L, sizesInfo.buildScratchSize()));
            }

            long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
            long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);
            if (scratchAddr - this.scratchBuffer.getDeviceAddress() + sizesInfo.buildScratchSize() > this.scratchSize) {
                growScratchBuffer(sizesInfo.buildScratchSize() + scratchAlign);
                scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);
            }

            buildInfo.dstAccelerationStructure(this.tlasHandles[frameIndex]);
            buildInfo.scratchData().deviceAddress(scratchAddr);

            VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                    .primitiveCount(instanceCount)
                    .primitiveOffset(0)
                    .firstVertex(0)
                    .transformOffset(0);
            PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

            vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
            // AS_BUILD -> COMPUTE/FRAGMENT barrier is deferred to RtAccelerationManager.recordPendingAsReadBarrier()
            // right before Window A so GBUFFER fragment shaders overlap with RT_AS_BUILD.
            this.lastSceneSig = sceneSig;
            this.builtSlotGen[frameIndex] = sceneSig;
            this.slotHasNearbyColoredGlass[frameIndex] = nearbyColoredGlass;
            this.slotInstanceCount[frameIndex] = instanceCount;
            return true;
        }
    }

    public long getCurrentTlasHandle(int frameIndex) {
        if (this.tlasHandles == null || frameIndex < 0 || frameIndex >= this.tlasHandles.length) {
            return VK_NULL_HANDLE;
        }
        return this.tlasHandles[frameIndex];
    }

    public long getCurrentTlasGeneration(int frameIndex) {
        if (this.tlasGeneration == null || frameIndex < 0 || frameIndex >= this.tlasGeneration.length) {
            return 0L;
        }
        return this.tlasGeneration[frameIndex];
    }

    public float getCamOffsetX() {
        return this.camOffsetX;
    }

    public float getCamOffsetY() {
        return this.camOffsetY;
    }

    public float getCamOffsetZ() {
        return this.camOffsetZ;
    }

    public int getLastInstanceCount() {
        return this.lastInstanceCount;
    }

    public boolean hasNearbyColoredGlass() {
        return this.hasNearbyColoredGlass;
    }

    public void cleanUp() {
        if (DeviceManager.vkDevice != null) {
            if (this.tlasHandles != null) {
                for (int i = 0; i < this.tlasHandles.length; i++) {
                    if (this.tlasHandles[i] != VK_NULL_HANDLE) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.tlasHandles[i], null);
                        this.tlasHandles[i] = VK_NULL_HANDLE;
                    }
                }
            }
            if (this.entityBoxBlasHandle != VK_NULL_HANDLE) {
                vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.entityBoxBlasHandle, null);
                this.entityBoxBlasHandle = VK_NULL_HANDLE;
            }
        }
        if (this.tlasBuffers != null) {
            for (Buffer b : this.tlasBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.tlasBuffers = null;
        }
        if (this.instanceBuffers != null) {
            for (Buffer b : this.instanceBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.instanceBuffers = null;
        }
        if (this.scratchBuffer != null) {
            this.scratchBuffer.scheduleFree();
            this.scratchBuffer = null;
        }
        if (this.entityBoxBlasBuffer != null) {
            this.entityBoxBlasBuffer.scheduleFree();
            this.entityBoxBlasBuffer = null;
        }
        if (this.entityBoxVertBuffer != null) {
            this.entityBoxVertBuffer.scheduleFree();
            this.entityBoxVertBuffer = null;
        }
        if (this.entityBoxIdxBuffer != null) {
            this.entityBoxIdxBuffer.scheduleFree();
            this.entityBoxIdxBuffer = null;
        }
        this.tlasHandles = null;
        this.tlasDevAddrs = null;
        this.instanceCapacities = null;
        this.tlasGeneration = null;
        this.builtSlotGen = null;
        this.slotHasNearbyColoredGlass = null;
        this.slotInstanceCount = null;
        this.scratchSize = 0L;
        this.entityBoxBlasDevAddr = 0L;
        this.entityBoxBuilt = false;
        this.framesNum = 0;
        this.anchorInitialized = false;
        this.lastInstanceCount = 0;
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;
    }

    private void updateAnchor(double camX, double camY, double camZ) {
        if (!this.anchorInitialized
                || Math.abs(camX - this.anchorX) > ANCHOR_RECENTER_DIST
                || Math.abs(camY - this.anchorY) > ANCHOR_RECENTER_DIST
                || Math.abs(camZ - this.anchorZ) > ANCHOR_RECENTER_DIST) {
            this.anchorX = Math.floor(camX / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorY = Math.floor(camY / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorZ = Math.floor(camZ / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorInitialized = true;
        }
        this.camOffsetX = (float) (camX - this.anchorX);
        this.camOffsetY = (float) (camY - this.anchorY);
        this.camOffsetZ = (float) (camZ - this.anchorZ);
    }

    private void allocateTlasForFrame(int frameIndex, int capacity) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);

            VkAccelerationStructureBuildGeometryInfoKHR buildInfo =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                            .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                            .flags(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                            .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                            .geometryCount(1)
                            .pGeometries(geomBuf);

            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    stack.ints(Math.max(1, capacity)),
                    sizesInfo
            );

            long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
            long oldTlasHandle = this.tlasHandles[frameIndex];
            if (oldTlasHandle != VK_NULL_HANDLE) {
                MemoryManager.getInstance().addFrameOp(() -> {
                    if (DeviceManager.vkDevice != null) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, oldTlasHandle, null);
                    }
                });
            }
            if (this.tlasBuffers[frameIndex] != null) {
                this.tlasBuffers[frameIndex].scheduleFree();
            }

            Buffer buf = RtBufferUtil.createRtBuffer(
                    "Hybrid RtTlas_" + frameIndex,
                    asSize,
                    AS_STORAGE_USAGE,
                    MemoryTypes.GPU_MEM,
                    false
            );
            VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                    .buffer(buf.getId())
                    .offset(0L)
                    .size(asSize)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
            LongBuffer pAs = stack.mallocLong(1);
            int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
            if (res != VK_SUCCESS) {
                Initializer.LOGGER.warn("[TlasBuilder] Failed to create TLAS for frame {}: {}", frameIndex, res);
                buf.scheduleFree();
                this.tlasBuffers[frameIndex] = null;
                this.tlasHandles[frameIndex] = VK_NULL_HANDLE;
                this.tlasDevAddrs[frameIndex] = 0L;
                return;
            }
            this.tlasBuffers[frameIndex] = buf;
            this.tlasHandles[frameIndex] = pAs.get(0);
            this.tlasDevAddrs[frameIndex] = RtBufferUtil.getAsDeviceAddress(this.tlasHandles[frameIndex]);
            this.tlasGeneration[frameIndex]++;
            if (this.builtSlotGen != null) {
                this.builtSlotGen[frameIndex] = Long.MIN_VALUE;
            }
        }
    }

    private void growInstanceBuffer(int frameIndex, int neededCapacity) {
        int newCap = Math.max(INITIAL_INSTANCE_CAPACITY, this.instanceCapacities[frameIndex]);
        while (newCap < neededCapacity) {
            newCap *= 2;
        }
        if (this.instanceBuffers[frameIndex] != null) {
            this.instanceBuffers[frameIndex].scheduleFree();
        }
        this.instanceBuffers[frameIndex] = RtBufferUtil.createRtBuffer(
                "Hybrid RtInstances_" + frameIndex,
                (long) newCap * INSTANCE_SIZE,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.instanceCapacities[frameIndex] = newCap;
    }

    private void growScratchBuffer(long newSize) {
        long aligned = RtBufferUtil.alignUp(newSize, Math.max(256L, DeviceManager.rtCapabilities.minScratchOffsetAlignment()));
        if (this.scratchBuffer != null) {
            this.scratchBuffer.scheduleFree();
        }
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtTlasScratch",
                aligned,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );
        this.scratchSize = aligned;
    }

    private void createUnitCubeBuffers() {
        long vertBytes = (long) UNIT_CUBE_VERTS.length * Float.BYTES;
        long idxBytes = (long) UNIT_CUBE_INDICES.length * Short.BYTES;
        this.entityBoxVertBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeVB",
                vertBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.entityBoxIdxBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeIB",
                idxBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        long vPtr = this.entityBoxVertBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_VERTS.length; i++) {
            MemoryUtil.memPutFloat(vPtr + (long) i * Float.BYTES, UNIT_CUBE_VERTS[i]);
        }
        long iPtr = this.entityBoxIdxBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_INDICES.length; i++) {
            MemoryUtil.memPutShort(iPtr + (long) i * Short.BYTES, UNIT_CUBE_INDICES[i]);
        }
    }

    private void buildUnitCubeBlas(VkCommandBuffer cmd, MemoryStack stack) {
        if (this.entityBoxVertBuffer == null || this.entityBoxIdxBuffer == null) {
            return;
        }
        VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
        VkAccelerationStructureGeometryKHR geom = geomBuf.get(0);
        geom.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
        geom.geometry().triangles()
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                .vertexFormat(VK_FORMAT_R32G32B32_SFLOAT)
                .vertexStride(12L)
                .maxVertex(7)
                .indexType(VK_INDEX_TYPE_UINT16);
        geom.geometry().triangles().vertexData().deviceAddress(this.entityBoxVertBuffer.getDeviceAddress());
        geom.geometry().triangles().indexData().deviceAddress(this.entityBoxIdxBuffer.getDeviceAddress());
        geom.geometry().triangles().transformData().deviceAddress(0L);

        int unitBlasFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (HybridConfig.useRtPositionFetch()) {
            unitBlasFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
        }
        VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
        VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
        buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
                .flags(unitBlasFlags)
                .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                .geometryCount(1)
                .pGeometries(geomBuf);

        VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(
                DeviceManager.vkDevice,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                buildInfo,
                stack.ints(12),
                sizesInfo
        );

        long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
        this.entityBoxBlasBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeBLAS",
                asSize,
                AS_STORAGE_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );

        VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                .buffer(this.entityBoxBlasBuffer.getId())
                .offset(0L)
                .size(asSize)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
        LongBuffer pAs = stack.mallocLong(1);
        int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
        if (res != VK_SUCCESS) {
            Initializer.LOGGER.warn("[TlasBuilder] Failed to create unit-cube BLAS: {}", res);
            return;
        }
        this.entityBoxBlasHandle = pAs.get(0);
        this.entityBoxBlasDevAddr = RtBufferUtil.getAsDeviceAddress(this.entityBoxBlasHandle);

        long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
        if (sizesInfo.buildScratchSize() + scratchAlign > this.scratchSize) {
            growScratchBuffer(sizesInfo.buildScratchSize() + scratchAlign);
        }
        long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffer.getDeviceAddress(), scratchAlign);

        buildInfo.dstAccelerationStructure(this.entityBoxBlasHandle);
        buildInfo.scratchData().deviceAddress(scratchAddr);

        VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                .primitiveCount(12)
                .primitiveOffset(0)
                .firstVertex(0)
                .transformOffset(0);
        PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

        vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
        RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
        this.entityBoxBuilt = true;
    }

    private static void writeInstanceRaw(
            long addr,
            float sx, float sy, float sz,
            float tx, float ty, float tz,
            int customIndex,
            int mask,
            int sbtOffset,
            int flags,
            long blasDevAddr
    ) {
        long tPtr = addr + VkAccelerationStructureInstanceKHR.TRANSFORM;
        MemoryUtil.memPutFloat(tPtr + 0L, sx);
        MemoryUtil.memPutFloat(tPtr + 4L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 8L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 12L, tx);
        MemoryUtil.memPutFloat(tPtr + 16L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 20L, sy);
        MemoryUtil.memPutFloat(tPtr + 24L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 28L, ty);
        MemoryUtil.memPutFloat(tPtr + 32L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 36L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 40L, sz);
        MemoryUtil.memPutFloat(tPtr + 44L, tz);
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD0,
                (customIndex & 0x00FFFFFF) | ((mask & 0xFF) << 24));
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD1,
                (sbtOffset & 0x00FFFFFF) | ((flags & 0xFF) << 24));
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }

    private static void writeInstanceAffineRaw(
            long addr,
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23,
            int customIndex,
            int mask,
            int sbtOffset,
            int flags,
            long blasDevAddr
    ) {
        long tPtr = addr + VkAccelerationStructureInstanceKHR.TRANSFORM;
        MemoryUtil.memPutFloat(tPtr + 0L, r00);
        MemoryUtil.memPutFloat(tPtr + 4L, r01);
        MemoryUtil.memPutFloat(tPtr + 8L, r02);
        MemoryUtil.memPutFloat(tPtr + 12L, r03);
        MemoryUtil.memPutFloat(tPtr + 16L, r10);
        MemoryUtil.memPutFloat(tPtr + 20L, r11);
        MemoryUtil.memPutFloat(tPtr + 24L, r12);
        MemoryUtil.memPutFloat(tPtr + 28L, r13);
        MemoryUtil.memPutFloat(tPtr + 32L, r20);
        MemoryUtil.memPutFloat(tPtr + 36L, r21);
        MemoryUtil.memPutFloat(tPtr + 40L, r22);
        MemoryUtil.memPutFloat(tPtr + 44L, r23);
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD0,
                (customIndex & 0x00FFFFFF) | ((mask & 0xFF) << 24));
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD1,
                (sbtOffset & 0x00FFFFFF) | ((flags & 0xFF) << 24));
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }

    private long computeSceneSignature(
            long blasGen,
            int camSecX,
            int camSecY,
            int camSecZ,
            int rtRadius,
            int maxProxies,
            EntityPartProxyCollector proxyCollector
    ) {
        long h = 0xcbf29ce484222325L;
        h = mixHash(h, blasGen);
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorX));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorY));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorZ));
        h = mixHash(h, camSecX);
        h = mixHash(h, camSecY);
        h = mixHash(h, camSecZ);
        h = mixHash(h, rtRadius);
        h = mixHash(h, this.entityBoxBuilt ? 1L : 0L);
        h = mixHash(h, maxProxies);
        if (maxProxies > 0 && proxyCollector != null && this.entityBoxBlasDevAddr != 0L) {
            float[] mats = proxyCollector.getObbMatrices();
            for (int p = 0; p < maxProxies; p++) {
                int off = p * 12;
                float r00 = mats[off], r01 = mats[off + 1], r02 = mats[off + 2];
                float r03 = mats[off + 3] + this.camOffsetX;
                float r10 = mats[off + 4], r11 = mats[off + 5], r12 = mats[off + 6];
                float r13 = mats[off + 7] + this.camOffsetY;
                float r20 = mats[off + 8], r21 = mats[off + 9], r22 = mats[off + 10];
                float r23 = mats[off + 11] + this.camOffsetZ;
                if (!Float.isFinite(r00) || !Float.isFinite(r01) || !Float.isFinite(r02) || !Float.isFinite(r03)
                        || !Float.isFinite(r10) || !Float.isFinite(r11) || !Float.isFinite(r12) || !Float.isFinite(r13)
                        || !Float.isFinite(r20) || !Float.isFinite(r21) || !Float.isFinite(r22) || !Float.isFinite(r23)) {
                    h = mixHash(h, 0x55AA55AAL);
                    continue;
                }
                h = mixHash(h, Math.round(r00 * 256.0f));
                h = mixHash(h, Math.round(r01 * 256.0f));
                h = mixHash(h, Math.round(r02 * 256.0f));
                h = mixHash(h, Math.round(r03 * 256.0f));
                h = mixHash(h, Math.round(r10 * 256.0f));
                h = mixHash(h, Math.round(r11 * 256.0f));
                h = mixHash(h, Math.round(r12 * 256.0f));
                h = mixHash(h, Math.round(r13 * 256.0f));
                h = mixHash(h, Math.round(r20 * 256.0f));
                h = mixHash(h, Math.round(r21 * 256.0f));
                h = mixHash(h, Math.round(r22 * 256.0f));
                h = mixHash(h, Math.round(r23 * 256.0f));
                h = mixHash(h, proxyCollector.getObbCustomIndex(p));
                h = mixHash(h, proxyCollector.isObbTranslucent(p) ? 1L : 0L);
            }
        }
        return (h == Long.MIN_VALUE) ? 0L : h;
    }

    private static long mixHash(long h, long v) {
        h ^= v;
        h *= 0x100000001b3L;
        return h;
    }
}

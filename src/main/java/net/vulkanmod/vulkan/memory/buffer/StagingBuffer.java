package net.vulkanmod.vulkan.memory.buffer;

import net.vulkanmod.render.chunk.buffer.UploadManager;
import net.vulkanmod.render.chunk.util.Util;
import net.vulkanmod.render.texture.ImageUploadHelper;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;

import static org.lwjgl.system.libc.LibCString.nmemcpy;
import static org.lwjgl.vulkan.VK10.*;

public class StagingBuffer extends Buffer {
    private static final long DEFAULT_SIZE = 64 * 1024 * 1024;
    private final StagingBuffers owner;

    public StagingBuffer() {
        this(DEFAULT_SIZE, null);
    }

    public StagingBuffer(long size) {
        this(size, null);
    }

    StagingBuffer(StagingBuffers owner) {
        this(DEFAULT_SIZE, owner);
    }

    private StagingBuffer(long size, StagingBuffers owner) {
        super("Staging buffer", VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
        this.owner = owner;
        this.createBuffer(size);
    }

    public void copyBuffer(int size, ByteBuffer byteBuffer) {
        this.copyBuffer(size, MemoryUtil.memAddress(byteBuffer));
    }

    public void copyBuffer(int size, long scrPtr) {
        if (size > this.bufferSize) {
            throw new IllegalArgumentException("Upload size is greater than staging buffer size.");
        }

        if (size > this.bufferSize - this.usedBytes) {
            if (this.owner == null || !this.owner.rotateOverflow(this)) {
                submitUploads();
            }
        }

        nmemcpy(this.dataPtr + this.usedBytes, scrPtr, size);

        this.offset = this.usedBytes;
        this.usedBytes += size;
    }

    public void align(int alignment) {
        long alignedOffset = Util.align(usedBytes, alignment);

        if (alignedOffset > this.bufferSize) {
            if (this.owner == null || !this.owner.rotateOverflow(this)) {
                submitUploads();
            }
            alignedOffset = 0;
        }

        this.usedBytes = alignedOffset;
    }

    void swapBackingWith(StagingBuffer fresh) {
        long oldId = this.id;
        long oldAllocation = this.allocation;
        long oldBufferSize = this.bufferSize;
        long oldDataPtr = this.dataPtr;
        long oldDeviceAddress = this.deviceAddress;
        long oldUsedBytes = this.usedBytes;
        long oldOffset = this.offset;

        this.id = fresh.id;
        this.allocation = fresh.allocation;
        this.bufferSize = fresh.bufferSize;
        this.dataPtr = fresh.dataPtr;
        this.deviceAddress = fresh.deviceAddress;
        this.usedBytes = 0;
        this.offset = 0;

        fresh.id = oldId;
        fresh.allocation = oldAllocation;
        fresh.bufferSize = oldBufferSize;
        fresh.dataPtr = oldDataPtr;
        fresh.deviceAddress = oldDeviceAddress;
        fresh.usedBytes = oldUsedBytes;
        fresh.offset = oldOffset;
    }

    private void submitUploads() {
        // Submit and wait all recorded uploads before resetting the buffer
        UploadManager.INSTANCE.submitUploads();
        ImageUploadHelper.INSTANCE.submitCommands(false);
        Renderer.getInstance().flushCmds();
        Synchronization.INSTANCE.waitFences();

        this.reset();
    }
}

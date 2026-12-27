package net.vulkanmod.vulkan.memory.buffer;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;

public class StagingBuffers {
    private static final int MAX_OVERFLOW_ROTATIONS_PER_FRAME = 8;

    final ObjectArrayList<StagingBuffer> availableBuffers = new ObjectArrayList<>();
    final ObjectArrayList<StagingBuffer> pendingInterFrameBuffers = new ObjectArrayList<>();

    ObjectArrayList<StagingBuffer>[] usedBuffersByFrame;
    StagingBuffer currentBuffer;
    boolean inFrame = false;
    int currentFrame = 0;
    int overflowRotationsThisFrame = 0;

    public void updateFrameCount(int frames) {
        // Here we are sure every upload has finished,
        // every buffer can return available
        if (usedBuffersByFrame != null) {
            for (var bufferList : usedBuffersByFrame) {
                for (var buffer : bufferList) {
                    buffer.reset();
                    availableBuffers.push(buffer);
                }
                bufferList.clear();
            }
            if (!pendingInterFrameBuffers.isEmpty()) {
                for (var buffer : pendingInterFrameBuffers) {
                    buffer.reset();
                    availableBuffers.push(buffer);
                }
                pendingInterFrameBuffers.clear();
            }
            if (currentBuffer != null) {
                currentBuffer.reset();
                availableBuffers.push(currentBuffer);
            }
        }
        else {
            for (int i = 0; i < frames + 1; i++) {
                availableBuffers.push(new StagingBuffer(this));
            }
        }

        currentBuffer = null;
        inFrame = false;
        currentFrame = 0;
        overflowRotationsThisFrame = 0;

        usedBuffersByFrame = new ObjectArrayList[frames];

        for (int i = 0; i < frames; i++) {
            usedBuffersByFrame[i] = new ObjectArrayList<>();
        }
    }

    public StagingBuffer getStagingBuffer() {
        if (currentBuffer == null) {
            if (availableBuffers.isEmpty()) {
                availableBuffers.push(new StagingBuffer(this));
            }

            currentBuffer = availableBuffers.pop();
            currentBuffer.reset();
        }

        return currentBuffer;
    }

    boolean rotateOverflow(StagingBuffer active) {
        if (active != this.currentBuffer || this.overflowRotationsThisFrame >= MAX_OVERFLOW_ROTATIONS_PER_FRAME) {
            return false;
        }

        StagingBuffer fresh = availableBuffers.isEmpty() ? new StagingBuffer(this) : availableBuffers.pop();
        fresh.reset();

        // Keep caller's StagingBuffer reference valid while retiring the full VkBuffer
        // until the current frame's fence completes.
        active.swapBackingWith(fresh);

        if (this.inFrame && this.usedBuffersByFrame != null) {
            this.usedBuffersByFrame[this.currentFrame].push(fresh);
        } else {
            this.pendingInterFrameBuffers.push(fresh);
        }
        this.overflowRotationsThisFrame++;
        return true;
    }

    public void beginFrame(int frame) {
        this.currentFrame = frame;
        this.overflowRotationsThisFrame = 0;

        var usedBuffers = usedBuffersByFrame[frame];
        for (StagingBuffer buffer : usedBuffers) {
            buffer.reset();
            availableBuffers.push(buffer);
        }

        usedBuffers.clear();

        // Release excess idle staging buffers allocated during transient burst spikes.
        int maxIdleBuffers = usedBuffersByFrame.length + 2;
        while (availableBuffers.size() > maxIdleBuffers) {
            availableBuffers.pop().scheduleFree();
        }

        // Inter-frame overflow buffers
        if (!pendingInterFrameBuffers.isEmpty()) {
            for (StagingBuffer buffer : pendingInterFrameBuffers) {
                usedBuffers.push(buffer);
            }
            pendingInterFrameBuffers.clear();
        }

        // Inter-frame buffer
        if (currentBuffer != null) {
            usedBuffers.push(currentBuffer);
        }

        if (availableBuffers.isEmpty()) {
            availableBuffers.push(new StagingBuffer(this));
        }

        currentBuffer = availableBuffers.pop();
        currentBuffer.reset();
        inFrame = true;
    }

    public void endFrame(int frame) {
        if (this.currentBuffer != null) {
            usedBuffersByFrame[frame].push(this.currentBuffer);
            this.currentBuffer = null;
        }

        inFrame = false;
        overflowRotationsThisFrame = 0;
    }

    public void free() {
        if (usedBuffersByFrame != null) {
            for (var bufferList : usedBuffersByFrame) {
                for (var buffer : bufferList) {
                    buffer.scheduleFree();
                }
                bufferList.clear();
            }
        }

        for (var buffer : pendingInterFrameBuffers) {
            buffer.scheduleFree();
        }
        pendingInterFrameBuffers.clear();

        while (!availableBuffers.isEmpty()) {
            availableBuffers.pop().scheduleFree();
        }

        if (this.currentBuffer != null) {
            this.currentBuffer.scheduleFree();
            this.currentBuffer = null;
        }
    }


}

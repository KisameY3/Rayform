package net.vulkanmod.vulkan.shader.descriptor;

import net.vulkanmod.vulkan.memory.buffer.BufferSlice;
import net.vulkanmod.vulkan.shader.layout.AlignedStruct;
import net.vulkanmod.vulkan.shader.layout.Uniform;
import org.lwjgl.system.MemoryUtil;

import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

public class UBO extends AlignedStruct implements Descriptor {
    public final String name;
    public final int binding;
    public final int stages;
    public final BufferSlice bufferSlice;
    private boolean useGlobalBuffer;
    private boolean update;
    private long rawCopyPtr = 0L;
    private int rawCopySize = 0;

    public UBO(String name, int binding, int stages, int size, List<Uniform.Info> infoList) {
        super(infoList, size);
        this.name = name;
        this.binding = binding;
        this.stages = stages;
        this.update = true;

        this.bufferSlice = new BufferSlice();
    }

    @Override
    public String toString() {
        return "UBO{" +
               "name='" + name + '\'' +
               ", binding=" + binding +
               ", useGlobalBuffer=" + useGlobalBuffer +
               '}';
    }

    public int getBinding() {
        return binding;
    }

    @Override
    public int getType() {
        return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    }

    public int getStages() {
        return stages;
    }

    public BufferSlice getBufferSlice() {
        return bufferSlice;
    }

    public boolean useGlobalBuffer() {
        return useGlobalBuffer;
    }

    public void setUseGlobalBuffer(boolean useGlobalBuffer) {
        this.useGlobalBuffer = useGlobalBuffer;
    }

    public boolean shouldUpdate() {
        return update;
    }

    public void setUpdate(boolean update) {
        this.update = update;
    }

    public void setRawCopySource(long ptr, int size) {
        this.rawCopyPtr = ptr;
        this.rawCopySize = size;
    }

    public void clearRawCopySource() {
        this.rawCopyPtr = 0L;
        this.rawCopySize = 0;
    }

    @Override
    public void update(long ptr) {
        if (this.rawCopyPtr != 0L) {
            int copyBytes = Math.min(Math.max(this.rawCopySize, 0), this.size);
            if (copyBytes > 0) {
                MemoryUtil.memCopy(this.rawCopyPtr, ptr, copyBytes);
            }
            if (copyBytes < this.size) {
                MemoryUtil.memSet(ptr + copyBytes, 0, this.size - copyBytes);
            }
            return;
        }
        super.update(ptr);
    }
}

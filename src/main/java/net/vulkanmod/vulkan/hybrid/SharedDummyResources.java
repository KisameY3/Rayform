package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Single-owner, lazily-allocated shared dummy resources for disabled/optional descriptors across
 * hybrid pass managers, preventing type-mismatched or undersized fallback descriptor bindings.
 *
 * <ul>
 *     <li>{@link #getZeroBuffer()}: {@value #ZERO_BUFFER_BYTES}-byte zero-initialized host-coherent
 *         SSBO (covers all fixed-size optional SSBOs including {@code RainRippleGridBuf} (144 KiB),
 *         {@code DynamicLightsBuf} (1552 B), {@code EntityCapsulesBuf} (1040 B),
 *         {@code AtmosphereParams} (512 B), {@code WeatherParams} (256 B), plus all unsized SSBOs).</li>
 *     <li>{@link #getBlack2D()}: 1×1 {@code RGBA16F} image cleared to {@code (0, 0, 0, 0)}.</li>
 *     <li>{@link #getWhite2D()}: 1×1 {@code RGBA8_UNORM} image cleared to {@code (1, 1, 1, 1)}.</li>
 *     <li>{@link #getZero3D()}: 1×1×2 true {@code VK_IMAGE_TYPE_3D} {@code RGBA16F} image cleared to
 *         {@code (0, 0, 0, 0)}.</li>
 * </ul>
 */
public final class SharedDummyResources {

    /**
     * Size in bytes of the shared zeroed fallback SSBO. Sized to {@code 147,456} bytes (144 KiB)
     * so even statically-sized {@code RainRippleGridBuf} ({@code 4096*4 + 8192*16}) passes Vulkan
     * descriptor bounds validation alongside all smaller/unsized optional SSBOs.
     */
    public static final long ZERO_BUFFER_BYTES = 147456L;

    private static StorageBuffer zeroBuffer;
    private static VulkanImage black2D;
    private static VulkanImage white2D;
    private static VulkanImage zero3D;
    private static boolean imagesCleared = false;

    private SharedDummyResources() {
    }

    /**
     * Returns a lazily-allocated, zero-filled host-coherent {@link StorageBuffer} valid immediately
     * for GPU reads without requiring a GPU clear command.
     */
    public static StorageBuffer getZeroBuffer() {
        if (zeroBuffer == null) {
            StorageBuffer buf = new StorageBuffer("Hybrid SharedDummyZeroBuf", ZERO_BUFFER_BYTES, MemoryTypes.HOST_MEM);
            long ptr = buf.getDataPtr();
            if (ptr != 0L) {
                MemoryUtil.memSet(ptr, 0, ZERO_BUFFER_BYTES);
            }
            zeroBuffer = buf;
        }
        return zeroBuffer;
    }

    /**
     * Returns a lazily-allocated 1×1 {@code R16G16B16A16_SFLOAT} image (cleared to 0 by {@link #ensureCleared}).
     */
    public static VulkanImage getBlack2D() {
        if (black2D == null) {
            black2D = VulkanImage.builder(1, 1)
                    .setName("Hybrid SharedDummyBlack2D")
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
            imagesCleared = false;
        }
        return black2D;
    }

    /**
     * Returns a lazily-allocated 1×1 {@code R8G8B8A8_UNORM} image (cleared to 1 by {@link #ensureCleared}).
     */
    public static VulkanImage getWhite2D() {
        if (white2D == null) {
            white2D = VulkanImage.builder(1, 1)
                    .setName("Hybrid SharedDummyWhite2D")
                    .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
            imagesCleared = false;
        }
        return white2D;
    }

    /**
     * Returns a lazily-allocated 1×1×2 {@code VK_IMAGE_TYPE_3D} {@code R16G16B16A16_SFLOAT} image
     * (cleared to 0 by {@link #ensureCleared}). Depth is 2 because {@code VulkanImage.Builder} and
     * {@code MemoryManager.createImage} require {@code depth > 1} to select 3D image/view types.
     */
    public static VulkanImage getZero3D() {
        if (zero3D == null) {
            zero3D = VulkanImage.builder(1, 1, 2)
                    .setName("Hybrid SharedDummyZero3D")
                    .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(true)
                    .setClamp(true)
                    .createVulkanImage();
            imagesCleared = false;
        }
        return zero3D;
    }

    /**
     * Idempotently allocates, clears, and transitions {@code black2D}, {@code white2D}, and
     * {@code zero3D} to {@code VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL} once.
     *
     * <p><strong>CRITICAL:</strong> Must only be called outside active render passes. Once cleared,
     * subsequent calls execute an O(1) boolean check with zero allocations and zero GPU commands.
     */
    public static void ensureCleared(VkCommandBuffer cmd) {
        if (imagesCleared || cmd == null) {
            return;
        }
        VulkanImage blk = getBlack2D();
        VulkanImage wht = getWhite2D();
        VulkanImage z3d = getZero3D();

        try (MemoryStack stack = stackPush()) {
            // 1. Batched transition: UNDEFINED (or prior) -> TRANSFER_DST_OPTIMAL
            VkImageMemoryBarrier2KHR.Buffer toDst = VkImageMemoryBarrier2KHR.calloc(3, stack);
            fillTransitionToTransferDst(toDst.get(0), blk);
            fillTransitionToTransferDst(toDst.get(1), wht);
            fillTransitionToTransferDst(toDst.get(2), z3d);

            VkDependencyInfoKHR depToDst = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toDst);
            vkCmdPipelineBarrier2KHR(cmd, depToDst);

            // 2. Clear color values
            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);

            VkClearColorValue clearZero = VkClearColorValue.calloc(stack);
            clearZero.float32(0, 0.0f);
            clearZero.float32(1, 0.0f);
            clearZero.float32(2, 0.0f);
            clearZero.float32(3, 0.0f);

            VkClearColorValue clearOne = VkClearColorValue.calloc(stack);
            clearOne.float32(0, 1.0f);
            clearOne.float32(1, 1.0f);
            clearOne.float32(2, 1.0f);
            clearOne.float32(3, 1.0f);

            vkCmdClearColorImage(cmd, blk.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearZero, range);
            vkCmdClearColorImage(cmd, wht.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearOne, range);
            vkCmdClearColorImage(cmd, z3d.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearZero, range);

            // 3. Batched transition: TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL (compute + fragment)
            VkImageMemoryBarrier2KHR.Buffer toRead = VkImageMemoryBarrier2KHR.calloc(3, stack);
            fillTransitionToShaderRead(toRead.get(0), blk);
            fillTransitionToShaderRead(toRead.get(1), wht);
            fillTransitionToShaderRead(toRead.get(2), z3d);

            VkDependencyInfoKHR depToRead = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toRead);
            vkCmdPipelineBarrier2KHR(cmd, depToRead);
        }

        imagesCleared = true;
    }

    private static void fillTransitionToTransferDst(VkImageMemoryBarrier2 b, VulkanImage img) {
        int oldLayout = img.getCurrentLayout();
        long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                   | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
        long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? 0L
                : (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);

        b.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .oldLayout(oldLayout)
                .newLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(img.getId());
        b.subresourceRange()
                .aspectMask(img.aspect)
                .baseMipLevel(0)
                .levelCount(VK_REMAINING_MIP_LEVELS)
                .baseArrayLayer(0)
                .layerCount(VK_REMAINING_ARRAY_LAYERS);
        img.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }

    private static void fillTransitionToShaderRead(VkImageMemoryBarrier2 b, VulkanImage img) {
        b.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                .oldLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                .newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(img.getId());
        b.subresourceRange()
                .aspectMask(img.aspect)
                .baseMipLevel(0)
                .levelCount(VK_REMAINING_MIP_LEVELS)
                .baseArrayLayer(0)
                .layerCount(VK_REMAINING_ARRAY_LAYERS);
        img.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    /**
     * Frees all shared dummy resources and resets initialization state for clean hybrid OFF→ON
     * runtime toggles.
     */
    public static void cleanUp() {
        if (zeroBuffer != null) {
            zeroBuffer.scheduleFree();
            zeroBuffer = null;
        }
        black2D = HybridResourceUtil.freeImage(black2D);
        white2D = HybridResourceUtil.freeImage(white2D);
        zero3D = HybridResourceUtil.freeImage(zero3D);
        imagesCleared = false;
    }
}

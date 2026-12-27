package net.vulkanmod.vulkan;

/** Canonical render-target signatures baked into {@link net.vulkanmod.vulkan.shader.PipelineState}. */
public final class RenderTargetKind {
    public static final int SWAPCHAIN = 0;
    public static final int MRT_GBUFFER = 1;
    public static final int SHADOW_MAP = 2;
    public static final int LINEAR_HDR_FORWARD = 3;

    private RenderTargetKind() {}
}

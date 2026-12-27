package net.vulkanmod.render.profiling.hud;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.minecraft.client.gui.navigation.ScreenRectangle;
import net.minecraft.client.gui.render.TextureSetup;
import net.minecraft.client.gui.render.state.GuiElementRenderState;
import net.minecraft.client.renderer.RenderPipelines;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix3x2f;
import org.joml.Matrix3x2fc;

import java.util.Arrays;
import java.util.Objects;

/**
 * Reusable batched quad mesh for 2D performance HUD rendering.
 *
 * <p>Uses {@link RenderPipelines#GUI} ({@code VertexFormat.Mode.QUADS}, {@code POSITION_COLOR},
 * translucent blend, no depth test) so all HUD geometry submits cleanly in a single Vulkan draw
 * call and avoids {@code GuiRendererMixin}'s non-triangle index conversion bug.</p>
 *
 * <p>Steady-state rendering performs zero heap allocations by reusing flat primitive vertex arrays
 * and caching transformed {@link ScreenRectangle} bounds when extents, pose, and scissor match the
 * previous frame.</p>
 */
public final class MetricsQuadMeshState implements GuiElementRenderState {

    public static final int DEFAULT_INITIAL_QUADS = 2048;

    private static final TextureSetup NO_TEXTURE = TextureSetup.noTexture();

    private float[] xy;
    private int[] argb;
    private int quadCount;

    private final Matrix3x2f pose = new Matrix3x2f();
    private @Nullable ScreenRectangle scissorArea;
    private @Nullable ScreenRectangle bounds;

    private float minX;
    private float minY;
    private float maxX;
    private float maxY;

    // Steady-state ScreenRectangle cache (avoids per-frame record allocation when layout is static)
    private boolean hasCachedBounds;
    private int cachedX;
    private int cachedY;
    private int cachedW;
    private int cachedH;
    private final Matrix3x2f cachedPose = new Matrix3x2f();
    private @Nullable ScreenRectangle cachedScissor;
    private @Nullable ScreenRectangle cachedBounds;

    public MetricsQuadMeshState() {
        this(DEFAULT_INITIAL_QUADS);
    }

    public MetricsQuadMeshState(int initialQuadCapacity) {
        int cap = Math.max(16, initialQuadCapacity);
        this.xy = new float[cap * 8];
        this.argb = new int[cap * 4];
    }

    /**
     * Resets this mesh for a new batch pass, capturing a copy of the current 2D pose and scissor.
     */
    public void reset(Matrix3x2fc poseCopy, @Nullable ScreenRectangle scissor) {
        this.pose.set(poseCopy);
        this.scissorArea = scissor;
        this.bounds = null;
        this.quadCount = 0;
        this.minX = Float.POSITIVE_INFINITY;
        this.minY = Float.POSITIVE_INFINITY;
        this.maxX = Float.NEGATIVE_INFINITY;
        this.maxY = Float.NEGATIVE_INFINITY;
    }

    /**
     * Appends a single quad with per-vertex ARGB colors.
     *
     * <p>Expected screen-space front-facing winding (matching Minecraft's
     * {@code ColoredRectangleRenderState}): v0 = top-left, v1 = bottom-left, v2 = bottom-right,
     * v3 = top-right.</p>
     */
    public void addQuad(
            float x0, float y0, int c0,
            float x1, float y1, int c1,
            float x2, float y2, int c2,
            float x3, float y3, int c3
    ) {
        int q = this.quadCount;
        ensureCapacity(q + 1);

        int vi = q << 3;
        float[] coords = this.xy;
        coords[vi]     = x0;
        coords[vi + 1] = y0;
        coords[vi + 2] = x1;
        coords[vi + 3] = y1;
        coords[vi + 4] = x2;
        coords[vi + 5] = y2;
        coords[vi + 6] = x3;
        coords[vi + 7] = y3;

        int ci = q << 2;
        int[] colors = this.argb;
        colors[ci]     = c0;
        colors[ci + 1] = c1;
        colors[ci + 2] = c2;
        colors[ci + 3] = c3;

        this.quadCount = q + 1;

        float qMinX = Math.min(Math.min(x0, x1), Math.min(x2, x3));
        float qMaxX = Math.max(Math.max(x0, x1), Math.max(x2, x3));
        float qMinY = Math.min(Math.min(y0, y1), Math.min(y2, y3));
        float qMaxY = Math.max(Math.max(y0, y1), Math.max(y2, y3));

        if (qMinX < this.minX) this.minX = qMinX;
        if (qMaxX > this.maxX) this.maxX = qMaxX;
        if (qMinY < this.minY) this.minY = qMinY;
        if (qMaxY > this.maxY) this.maxY = qMaxY;
    }

    /**
     * Appends a single solid-colored quad.
     */
    public void addQuad(
            float x0, float y0,
            float x1, float y1,
            float x2, float y2,
            float x3, float y3,
            int argbColor
    ) {
        addQuad(x0, y0, argbColor, x1, y1, argbColor, x2, y2, argbColor, x3, y3, argbColor);
    }

    /**
     * Finalizes the transformed {@link ScreenRectangle} bounds (intersected with {@link #scissorArea})
     * after all quads have been added.
     *
     * @return the computed screen bounds, or {@code null} if empty or fully clipped by scissor.
     */
    @Nullable
    public ScreenRectangle finishBounds() {
        if (this.quadCount == 0
                || !Float.isFinite(this.minX) || !Float.isFinite(this.minY)
                || !Float.isFinite(this.maxX) || !Float.isFinite(this.maxY)) {
            this.bounds = null;
            return null;
        }

        double floorMinX = Math.floor(this.minX);
        double floorMinY = Math.floor(this.minY);
        int bx = (int) floorMinX;
        int by = (int) floorMinY;
        int bw = Math.max(1, (int) Math.ceil(this.maxX - floorMinX));
        int bh = Math.max(1, (int) Math.ceil(this.maxY - floorMinY));

        if (this.hasCachedBounds
                && bx == this.cachedX
                && by == this.cachedY
                && bw == this.cachedW
                && bh == this.cachedH
                && samePose(this.pose, this.cachedPose)
                && Objects.equals(this.scissorArea, this.cachedScissor)) {
            this.bounds = this.cachedBounds;
            return this.bounds;
        }

        ScreenRectangle transformed = new ScreenRectangle(bx, by, bw, bh).transformMaxBounds(this.pose);
        ScreenRectangle finalBounds = (this.scissorArea != null)
                ? this.scissorArea.intersection(transformed)
                : transformed;

        this.cachedX = bx;
        this.cachedY = by;
        this.cachedW = bw;
        this.cachedH = bh;
        this.cachedPose.set(this.pose);
        this.cachedScissor = this.scissorArea;
        this.cachedBounds = finalBounds;
        this.hasCachedBounds = true;

        this.bounds = finalBounds;
        return finalBounds;
    }

    public int quadCount() {
        return this.quadCount;
    }

    public boolean isEmpty() {
        return this.quadCount == 0;
    }

    public Matrix3x2fc pose() {
        return this.pose;
    }

    @Override
    public void buildVertices(VertexConsumer vc) {
        final float[] coords = this.xy;
        final int[] colors = this.argb;
        final Matrix3x2f p = this.pose;
        final int count = this.quadCount;

        for (int q = 0; q < count; q++) {
            int vi = q << 3;
            int ci = q << 2;
            vc.addVertexWith2DPose(p, coords[vi],     coords[vi + 1]).setColor(colors[ci]);
            vc.addVertexWith2DPose(p, coords[vi + 2], coords[vi + 3]).setColor(colors[ci + 1]);
            vc.addVertexWith2DPose(p, coords[vi + 4], coords[vi + 5]).setColor(colors[ci + 2]);
            vc.addVertexWith2DPose(p, coords[vi + 6], coords[vi + 7]).setColor(colors[ci + 3]);
        }
    }

    @Override
    public RenderPipeline pipeline() {
        return RenderPipelines.GUI;
    }

    @Override
    public TextureSetup textureSetup() {
        return NO_TEXTURE;
    }

    @Override
    public @Nullable ScreenRectangle scissorArea() {
        return this.scissorArea;
    }

    @Override
    public @Nullable ScreenRectangle bounds() {
        return this.bounds;
    }

    private void ensureCapacity(int requiredQuads) {
        int currentCap = this.argb.length >>> 2;
        if (requiredQuads <= currentCap) {
            return;
        }
        int newCap = Math.max(requiredQuads, currentCap << 1);
        this.xy = Arrays.copyOf(this.xy, newCap * 8);
        this.argb = Arrays.copyOf(this.argb, newCap * 4);
    }

    private static boolean samePose(Matrix3x2fc a, Matrix3x2fc b) {
        return Float.floatToRawIntBits(a.m00()) == Float.floatToRawIntBits(b.m00())
                && Float.floatToRawIntBits(a.m01()) == Float.floatToRawIntBits(b.m01())
                && Float.floatToRawIntBits(a.m10()) == Float.floatToRawIntBits(b.m10())
                && Float.floatToRawIntBits(a.m11()) == Float.floatToRawIntBits(b.m11())
                && Float.floatToRawIntBits(a.m20()) == Float.floatToRawIntBits(b.m20())
                && Float.floatToRawIntBits(a.m21()) == Float.floatToRawIntBits(b.m21());
    }
}

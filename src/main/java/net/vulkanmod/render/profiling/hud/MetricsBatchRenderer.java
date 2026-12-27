package net.vulkanmod.render.profiling.hud;

import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.navigation.ScreenRectangle;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix3x2f;

import java.util.Arrays;

/**
 * High-level zero-allocation 2D vector chart and panel renderer for the Performance Metrics HUD.
 *
 * <p>Batches all primitives (panels, outlines, lines, dashed reference rules, progress/stacked
 * bars, area fills, polylines, histograms) into reusable {@link MetricsQuadMeshState} instances
 * submitted via {@code GuiRenderState.submitGuiElement}.</p>
 *
 * <p>A small per-frame mesh pool ensures multiple {@link #begin(GuiGraphics)}/{@link #flush(GuiGraphics)}
 * pairs within the same frame never overwrite previously submitted meshes before Minecraft's
 * {@code GuiRenderer} consumes them.</p>
 */
public final class MetricsBatchRenderer {

    private static final int INITIAL_POOL_SIZE = 4;
    private static final int PRIMARY_QUAD_CAPACITY = MetricsQuadMeshState.DEFAULT_INITIAL_QUADS;
    private static final int OVERFLOW_QUAD_CAPACITY = 512;

    private MetricsQuadMeshState[] pool;
    private int poolCursor;
    private @Nullable GuiGraphics lastGuiGraphics;
    private @Nullable MetricsQuadMeshState activeMesh;
    private final Matrix3x2f scratchPose = new Matrix3x2f();

    public MetricsBatchRenderer() {
        this.pool = new MetricsQuadMeshState[INITIAL_POOL_SIZE];
        this.pool[0] = new MetricsQuadMeshState(PRIMARY_QUAD_CAPACITY);
    }

    /**
     * Begins a new batched 2D draw pass, snapshotting {@code guiGraphics.pose()} and
     * {@code guiGraphics.scissorStack.peek()} into a reusable {@link MetricsQuadMeshState}.
     */
    public void begin(GuiGraphics guiGraphics) {
        if (guiGraphics != this.lastGuiGraphics) {
            this.lastGuiGraphics = guiGraphics;
            this.poolCursor = 0;
        }

        if (this.poolCursor >= this.pool.length) {
            this.pool = Arrays.copyOf(this.pool, this.pool.length << 1);
        }

        MetricsQuadMeshState mesh = this.pool[this.poolCursor];
        if (mesh == null) {
            int cap = (this.poolCursor == 0) ? PRIMARY_QUAD_CAPACITY : OVERFLOW_QUAD_CAPACITY;
            mesh = new MetricsQuadMeshState(cap);
            this.pool[this.poolCursor] = mesh;
        }

        this.scratchPose.set(guiGraphics.pose());
        ScreenRectangle scissor = guiGraphics.scissorStack.peek();
        mesh.reset(this.scratchPose, scissor);
        this.activeMesh = mesh;
    }

    /**
     * Finalizes bounds and submits the batched quad mesh to {@code guiGraphics.guiRenderState}
     * if at least one quad was emitted and not fully clipped by the active scissor.
     */
    public void flush(GuiGraphics guiGraphics) {
        MetricsQuadMeshState mesh = this.activeMesh;
        if (mesh == null) {
            return;
        }
        this.activeMesh = null;

        if (mesh.quadCount() > 0) {
            ScreenRectangle bounds = mesh.finishBounds();
            if (bounds != null) {
                guiGraphics.guiRenderState.submitGuiElement(mesh);
                this.poolCursor++;
            }
        }
    }

    /**
     * Returns the number of quads queued in the currently active batch, or {@code 0} if idle.
     */
    public int currentQuadCount() {
        return this.activeMesh != null ? this.activeMesh.quadCount() : 0;
    }

    // -------------------------------------------------------------------------
    // Basic shapes & panels
    // -------------------------------------------------------------------------

    /**
     * Draws a solid axis-aligned rectangle.
     */
    public void addRect(float x, float y, float w, float h, int argb) {
        MetricsQuadMeshState mesh = this.activeMesh;
        if (mesh == null || w <= 0f || h <= 0f || (argb >>> 24) == 0) {
            return;
        }
        float x1 = x + w;
        float y1 = y + h;
        mesh.addQuad(x, y, argb, x, y1, argb, x1, y1, argb, x1, y, argb);
    }

    /**
     * Draws an axis-aligned rectangle with a vertical gradient from {@code topArgb} to {@code bottomArgb}.
     */
    public void addGradientRect(float x, float y, float w, float h, int topArgb, int bottomArgb) {
        MetricsQuadMeshState mesh = this.activeMesh;
        if (mesh == null || w <= 0f || h <= 0f
                || ((topArgb >>> 24) == 0 && (bottomArgb >>> 24) == 0)) {
            return;
        }
        float x1 = x + w;
        float y1 = y + h;
        mesh.addQuad(x, y, topArgb, x, y1, bottomArgb, x1, y1, bottomArgb, x1, y, topArgb);
    }

    /**
     * Draws a rectangular outline using 4 non-overlapping edge quads (safe for translucent alpha).
     */
    public void addOutline(float x, float y, float w, float h, float thickness, int argb) {
        if (this.activeMesh == null || w <= 0f || h <= 0f || thickness <= 0f || (argb >>> 24) == 0) {
            return;
        }
        if (thickness * 2f >= w || thickness * 2f >= h) {
            addRect(x, y, w, h, argb);
            return;
        }
        // Top & bottom full-width bars
        addRect(x, y, w, thickness, argb);
        addRect(x, y + h - thickness, w, thickness, argb);
        // Left & right interior vertical bars (non-overlapping)
        float innerH = h - 2f * thickness;
        addRect(x, y + thickness, thickness, innerH, argb);
        addRect(x + w - thickness, y + thickness, thickness, innerH, argb);
    }

    /**
     * Draws a dark glass HUD panel with a 1px border outline and colored top accent bar.
     */
    public void addPanel(
            float x, float y, float w, float h,
            int bgArgb, int borderArgb, int topAccentArgb, float accentHeight
    ) {
        if (this.activeMesh == null || w <= 0f || h <= 0f) {
            return;
        }
        addRect(x, y, w, h, bgArgb);
        addOutline(x, y, w, h, 1f, borderArgb);
        if (accentHeight > 0f && (topAccentArgb >>> 24) != 0) {
            addRect(x, y, w, Math.min(accentHeight, h), topAccentArgb);
        }
    }

    /**
     * Draws a crisp horizontal line starting at {@code (x, y)}.
     */
    public void addHLine(float x, float y, float width, float thickness, int argb) {
        addRect(x, y, width, thickness, argb);
    }

    /**
     * Draws a crisp vertical line starting at {@code (x, y)}.
     */
    public void addVLine(float x, float y, float height, float thickness, int argb) {
        addRect(x, y, thickness, height, argb);
    }

    /**
     * Draws a dashed horizontal line (e.g., 70 FPS / 60 FPS target reference lines).
     */
    public void addDashedHLine(
            float x, float y, float width,
            float dashLen, float gapLen, float thickness, int argb
    ) {
        if (this.activeMesh == null || width <= 0f || thickness <= 0f || dashLen <= 0f || (argb >>> 24) == 0) {
            return;
        }
        if (gapLen <= 0f) {
            addRect(x, y, width, thickness, argb);
            return;
        }
        float curX = x;
        float endX = x + width;
        float step = dashLen + gapLen;
        while (curX < endX) {
            float segW = Math.min(dashLen, endX - curX);
            addRect(curX, y, segW, thickness, argb);
            curX += step;
        }
    }

    /**
     * Draws a crisp small square legend badge centered at {@code (cx, cy)} with half-extent {@code radius}.
     */
    public void addColorDot(float cx, float cy, float radius, int argb) {
        if (radius <= 0f || (argb >>> 24) == 0) {
            return;
        }
        float size = radius * 2f;
        addRect(cx - radius, cy - radius, size, size, argb);
    }

    // -------------------------------------------------------------------------
    // Bars & Charts
    // -------------------------------------------------------------------------

    /**
     * Draws a horizontal progress bar with background track and clamped fill fraction {@code [0, 1]}.
     */
    public void addProgressBar(
            float x, float y, float w, float h,
            float fraction, int trackArgb, int fillArgb
    ) {
        if (this.activeMesh == null || w <= 0f || h <= 0f) {
            return;
        }
        addRect(x, y, w, h, trackArgb);
        float f = clamp01(fraction);
        if (f > 0f) {
            addRect(x, y, w * f, h, fillArgb);
        }
    }

    /**
     * Draws a horizontal stacked bar (e.g., GPU pass breakdown) scaled against {@code totalScale}.
     */
    public void addStackedBar(
            float x, float y, float w, float h,
            float[] values, int[] colors, int count,
            float totalScale, int trackArgb
    ) {
        if (this.activeMesh == null || w <= 0f || h <= 0f) {
            return;
        }
        addRect(x, y, w, h, trackArgb);
        if (values == null || colors == null || count <= 0 || !(totalScale > 0f)) {
            return;
        }

        int n = Math.min(count, Math.min(values.length, colors.length));
        float curX = x;
        float maxX = x + w;
        float invScale = w / totalScale;

        for (int i = 0; i < n && curX < maxX; i++) {
            float v = values[i];
            if (!(v > 0f) || !Float.isFinite(v)) {
                continue;
            }
            float segW = v * invScale;
            if (curX + segW > maxX) {
                segW = maxX - curX;
            }
            if (segW > 0f) {
                addRect(curX, y, segW, h, colors[i]);
                curX += segW;
            }
        }
    }

    /**
     * Renders a right-aligned time-series area fill under the curve using vertical trapezoid quads.
     *
     * <p>Ring buffer convention: {@code cursor} is the next-write index in {@code [0, ringValues.length)},
     * {@code count} is the number of valid samples ({@code <= ringValues.length}). The oldest sample
     * is at {@code floorMod(cursor - n, cap)} and the newest sample is anchored at {@code x + w}.</p>
     */
    public void addAreaFill(
            float[] ringValues, int count, int cursor,
            float x, float y, float w, float h,
            float maxY, int topArgb, int bottomArgb
    ) {
        MetricsQuadMeshState mesh = this.activeMesh;
        if (mesh == null || ringValues == null || ringValues.length < 2 || count < 2
                || w <= 0f || h <= 0f || !(maxY > 0f)
                || ((topArgb >>> 24) == 0 && (bottomArgb >>> 24) == 0)) {
            return;
        }

        int cap = ringValues.length;
        int n = Math.min(count, cap);
        int startIdx = Math.floorMod(cursor - n, cap);

        float stepX = w / (float) (cap - 1);
        float rightEdge = x + w;
        float yBot = y + h;
        float invMaxY = 1.0f / maxY;

        int idx0 = startIdx;
        float px0 = rightEdge - (n - 1) * stepX;
        float py0 = valueToY(ringValues[idx0], y, h, maxY, invMaxY);

        for (int i = 1; i < n; i++) {
            int idx1 = startIdx + i;
            if (idx1 >= cap) {
                idx1 -= cap;
            }
            float px1 = rightEdge - (n - 1 - i) * stepX;
            float py1 = valueToY(ringValues[idx1], y, h, maxY, invMaxY);

            if (py0 < yBot || py1 < yBot) {
                mesh.addQuad(
                        px0, py0, topArgb,
                        px0, yBot, bottomArgb,
                        px1, yBot, bottomArgb,
                        px1, py1, topArgb
                );
            }

            px0 = px1;
            py0 = py1;
        }
    }

    /**
     * Renders a right-aligned continuous time-series polyline by extruding each segment along its
     * perpendicular unit normal by {@code ±thickness * 0.5f}.
     *
     * <p>Values are clamped cleanly to {@code [y, y + h]}. When {@code spikeMarkerArgb != 0} and a
     * raw sample exceeds {@code maxY}, a crisp 2×2 indicator pip is drawn along the top edge
     * {@code y} so out-of-scale frame spikes remain clearly visible.</p>
     */
    public void addPolyline(
            float[] ringValues, int count, int cursor,
            float x, float y, float w, float h,
            float maxY, float thickness, int argb, int spikeMarkerArgb
    ) {
        MetricsQuadMeshState mesh = this.activeMesh;
        if (mesh == null || ringValues == null || ringValues.length < 2 || count < 2
                || w <= 0f || h <= 0f || !(maxY > 0f) || thickness <= 0f) {
            return;
        }
        boolean drawLine = (argb >>> 24) != 0;
        boolean drawSpikes = (spikeMarkerArgb >>> 24) != 0;
        if (!drawLine && !drawSpikes) {
            return;
        }

        int cap = ringValues.length;
        int n = Math.min(count, cap);
        int startIdx = Math.floorMod(cursor - n, cap);

        float stepX = w / (float) (cap - 1);
        float rightEdge = x + w;
        float invMaxY = 1.0f / maxY;
        float halfT = thickness * 0.5f;
        float pipSize = Math.min(2f, Math.min(w, h));
        float maxPipX = x + w - pipSize;

        float raw0 = ringValues[startIdx];
        float px0 = rightEdge - (n - 1) * stepX;
        float py0 = valueToY(raw0, y, h, maxY, invMaxY);

        if (drawSpikes && Float.isFinite(raw0) && raw0 > maxY) {
            float pipX = Math.max(x, Math.min(px0 - pipSize * 0.5f, maxPipX));
            addRect(pipX, y, pipSize, pipSize, spikeMarkerArgb);
        }

        for (int i = 1; i < n; i++) {
            int idx1 = startIdx + i;
            if (idx1 >= cap) {
                idx1 -= cap;
            }
            float raw1 = ringValues[idx1];
            float px1 = rightEdge - (n - 1 - i) * stepX;
            float py1 = valueToY(raw1, y, h, maxY, invMaxY);

            if (drawLine) {
                float dx = px1 - px0;
                float dy = py1 - py0;
                float lenSq = dx * dx + dy * dy;
                if (lenSq > 1e-8f) {
                    float scale = halfT / (float) Math.sqrt(lenSq);
                    float nx = -dy * scale;
                    float ny = dx * scale;
                    mesh.addQuad(
                            px0 - nx, py0 - ny, argb,
                            px0 + nx, py0 + ny, argb,
                            px1 + nx, py1 + ny, argb,
                            px1 - nx, py1 - ny, argb
                    );
                }
            }

            if (drawSpikes && Float.isFinite(raw1) && raw1 > maxY) {
                float pipX = Math.max(x, Math.min(px1 - pipSize * 0.5f, maxPipX));
                addRect(pipX, y, pipSize, pipSize, spikeMarkerArgb);
            }

            px0 = px1;
            py0 = py1;
        }
    }

    /**
     * Renders a multi-bucket vertical bar histogram with subtle per-column track backgrounds.
     * Any non-zero bucket renders with at least a 1px bar height so rare frame-time spikes stay visible.
     */
    public void addHistogram(
            int[] buckets, int totalSamples, int[] colors,
            float x, float y, float w, float h, int trackArgb
    ) {
        if (this.activeMesh == null || buckets == null || colors == null || w <= 0f || h <= 0f) {
            return;
        }
        int n = Math.min(buckets.length, colors.length);
        if (n <= 0) {
            return;
        }

        float gap = (n > 1) ? (w >= n * 4f ? 2f : 1f) : 0f;
        float barW = (w - gap * (n - 1)) / (float) n;
        if (barW <= 0f) {
            return;
        }

        float invTotal = (totalSamples > 0) ? (1.0f / (float) totalSamples) : 0f;
        for (int i = 0; i < n; i++) {
            float bx = x + i * (barW + gap);
            addRect(bx, y, barW, h, trackArgb);

            int count = buckets[i];
            if (totalSamples > 0 && count > 0) {
                float frac = clamp01(count * invTotal);
                float barH = Math.min(h, Math.max(1f, frac * h));
                addRect(bx, y + h - barH, barW, barH, colors[i]);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Color & Math Helpers
    // -------------------------------------------------------------------------

    /**
     * Replaces the alpha channel of {@code rgbOrArgb} with {@code alpha0To255} (clamped to {@code [0, 255]}).
     */
    public static int withAlpha(int rgbOrArgb, int alpha0To255) {
        int a = Math.max(0, Math.min(255, alpha0To255));
        return (a << 24) | (rgbOrArgb & 0x00FFFFFF);
    }

    /**
     * Linearly interpolates all 4 ARGB channels between {@code c0} and {@code c1} by {@code t} in {@code [0, 1]}.
     */
    public static int lerpColor(int c0, int c1, float t) {
        float u = clamp01(t);
        int a0 = (c0 >>> 24) & 0xFF;
        int r0 = (c0 >>> 16) & 0xFF;
        int g0 = (c0 >>> 8) & 0xFF;
        int b0 = c0 & 0xFF;

        int a1 = (c1 >>> 24) & 0xFF;
        int r1 = (c1 >>> 16) & 0xFF;
        int g1 = (c1 >>> 8) & 0xFF;
        int b1 = c1 & 0xFF;

        int a = Math.round(a0 + (a1 - a0) * u);
        int r = Math.round(r0 + (r1 - r0) * u);
        int g = Math.round(g0 + (g1 - g0) * u);
        int b = Math.round(b0 + (b1 - b0) * u);
        return ((a & 0xFF) << 24) | ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF);
    }

    private static float clamp01(float v) {
        if (!Float.isFinite(v) || v <= 0f) {
            return 0f;
        }
        return Math.min(v, 1f);
    }

    private static float valueToY(float rawValue, float y, float h, float maxY, float invMaxY) {
        if (!Float.isFinite(rawValue) || rawValue <= 0f) {
            return y + h;
        }
        if (rawValue >= maxY) {
            return y;
        }
        float norm = rawValue * invMaxY;
        return y + h * (1.0f - norm);
    }
}

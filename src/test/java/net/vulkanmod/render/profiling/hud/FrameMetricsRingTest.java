package net.vulkanmod.render.profiling.hud;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FrameMetricsRingTest {

    @Test
    void emptyRingAndClearResetAllState() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();

        assertEquals(0, ring.getCount());
        assertEquals(0, ring.getCpuCount());
        assertEquals(0, ring.getGpuCount());
        assertEquals(0.0f, ring.getLastFrameTimeMs(), 1e-6f);
        assertEquals(0.0f, ring.getLastGpuTotalMs(), 1e-6f);
        assertEquals(0.0f, ring.getLastVramUsedMb(), 1e-6f);
        assertEquals(0.0f, ring.getFrameTimeMs(0), 1e-6f);
        assertEquals(0.0f, ring.getFrameTimeMs(-1), 1e-6f);
        assertEquals(0.0f, ring.getGpuTotalMs(0), 1e-6f);
        assertEquals(0.0f, ring.getGpuGroupMs(0, 0), 1e-6f);
        assertEquals(0.0f, ring.getGpuGroupMs(-1, 0), 1e-6f);
        assertEquals(0.0f, ring.getGpuGroupMs(FrameMetricsRing.GPU_GROUP_COUNT, 0), 1e-6f);
        assertEquals(0.0f, ring.getGpuGroupMs((FrameMetricsRing.GpuPassGroup) null, 0), 1e-6f);

        ring.computeStats(stats, false, 0);
        assertEquals(0, stats.sampleCount);
        assertEquals(0, stats.gpuSampleCount);
        assertEquals(0.0f, stats.avgFrameMs, 1e-6f);
        assertEquals(0.0f, stats.avgFps, 1e-6f);
        assertEquals(0.0f, stats.onePercentLowFps, 1e-6f);
        assertEquals(0.0f, stats.pointOnePercentLowFps, 1e-6f);
        assertEquals(0.0f, stats.medianFrameMs, 1e-6f);
        assertEquals(0.0f, stats.p99FrameMs, 1e-6f);
        assertEquals(0.0f, stats.maxFrameMs, 1e-6f);
        assertEquals(0.0f, stats.jitterSigmaMs, 1e-6f);
        assertEquals(0.0f, stats.avgGpuMs, 1e-6f);
        assertEquals(16.7f, stats.yAxisMaxMs, 1e-4f);
        assertEquals(FrameMetricsRing.Bottleneck.BALANCED, stats.bottleneck);
        assertArrayEquals(new int[FrameMetricsRing.HISTOGRAM_BUCKET_COUNT], stats.histogramBuckets);
        assertArrayEquals(new float[FrameMetricsRing.GPU_GROUP_COUNT], stats.avgGpuGroupMs, 1e-6f);

        // Populate data and trigger Y-axis step-up, then clear
        float[] groups = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        ring.recordAlignedFrame(45.0f, 36.0f, groups, 8.0f, 4.0f, 0.5f, 2048.0f);
        ring.computeStats(stats, false, 0);
        assertEquals(1, stats.sampleCount);
        assertEquals(50.0f, ring.getCurrentYAxisScale(), 1e-4f);

        ring.clear();
        assertEquals(0, ring.getCount());
        assertEquals(0, ring.getCpuCount());
        assertEquals(0, ring.getGpuCount());
        assertEquals(0.0f, ring.getLastFrameTimeMs(), 1e-6f);
        assertEquals(0.0f, ring.getLastGpuTotalMs(), 1e-6f);
        assertEquals(0.0f, ring.getLastVramUsedMb(), 1e-6f);
        assertEquals(16.7f, ring.getCurrentYAxisScale(), 1e-4f);

        ring.computeStats(stats, false, 0);
        assertEquals(0, stats.sampleCount);
        assertEquals(0, stats.gpuSampleCount);
        assertEquals(0.0f, stats.avgFrameMs, 1e-6f);
        assertEquals(16.7f, stats.yAxisMaxMs, 1e-4f);
    }

    @Test
    void wrapAroundBeyondCapacityPreservesChronologicalOrdering() {
        FrameMetricsRing ring = new FrameMetricsRing();
        int totalFrames = FrameMetricsRing.CAPACITY + 50;
        float[] groups = new float[FrameMetricsRing.GPU_GROUP_COUNT];

        for (int i = 0; i < totalFrames; i++) {
            float frameMs = 1.0f + i * 0.1f;
            float gpuMs = 0.5f + i * 0.05f;
            groups[0] = 0.2f + i * 0.01f;
            ring.recordAlignedFrame(frameMs, gpuMs, groups, 0.4f + i * 0.02f, 0.1f, 0.05f, 1000.0f + i);
        }

        assertEquals(FrameMetricsRing.CAPACITY, ring.getCount());
        assertEquals(FrameMetricsRing.CAPACITY, ring.getCpuCount());
        assertEquals(FrameMetricsRing.CAPACITY, ring.getGpuCount());

        int oldestFrame = totalFrames - FrameMetricsRing.CAPACITY; // 50
        int newestFrame = totalFrames - 1; // 289

        for (int i = 0; i < FrameMetricsRing.CAPACITY; i++) {
            int expectedFrame = oldestFrame + i;
            assertEquals(1.0f + expectedFrame * 0.1f, ring.getFrameTimeMs(i), 1e-4f);
            assertEquals(0.5f + expectedFrame * 0.05f, ring.getGpuTotalMs(i), 1e-4f);
            assertEquals(0.2f + expectedFrame * 0.01f, ring.getGpuGroupMs(FrameMetricsRing.GpuPassGroup.SHADOW, i), 1e-4f);
            assertEquals(1000.0f + expectedFrame, ring.getVramUsedMb(i), 1e-3f);
        }

        assertEquals(1.0f + newestFrame * 0.1f, ring.getLastFrameTimeMs(), 1e-4f);
        assertEquals(0.5f + newestFrame * 0.05f, ring.getLastGpuTotalMs(), 1e-4f);
        assertEquals(1000.0f + newestFrame, ring.getLastVramUsedMb(), 1e-3f);
        assertEquals(0.0f, ring.getFrameTimeMs(-1), 1e-6f);
        assertEquals(0.0f, ring.getFrameTimeMs(FrameMetricsRing.CAPACITY), 1e-6f);
        assertEquals(0.0f, ring.getGpuTotalMs(FrameMetricsRing.CAPACITY), 1e-6f);
    }

    @Test
    void percentileMedianAvgFpsAndJitterSigmaAccuracy() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();

        // 100 frames: 98 at 10.0ms, 1 at 20.0ms, 1 at 40.0ms (unsorted insertion order)
        for (int i = 0; i < 100; i++) {
            float ft;
            if (i == 0) {
                ft = 40.0f;
            } else if (i == 50) {
                ft = 20.0f;
            } else {
                ft = 10.0f;
            }
            ring.recordCpuFrame(ft, 4.0f, 1.0f, 0.2f, 3072.0f);
        }

        ring.computeStats(stats, false, 0);

        float expectedAvg = (98 * 10.0f + 20.0f + 40.0f) / 100.0f; // 10.4ms
        float expectedAvgFps = 1000.0f / expectedAvg;
        double variance = (98.0 * Math.pow(10.0 - expectedAvg, 2)
                + Math.pow(20.0 - expectedAvg, 2)
                + Math.pow(40.0 - expectedAvg, 2)) / 100.0;
        float expectedSigma = (float) Math.sqrt(variance);

        assertEquals(100, stats.sampleCount);
        assertEquals(expectedAvg, stats.avgFrameMs, 1e-4f);
        assertEquals(expectedAvgFps, stats.avgFps, 1e-3f);
        assertEquals(10.0f, stats.medianFrameMs, 1e-4f);
        assertEquals(20.0f, stats.p99FrameMs, 1e-4f);
        assertEquals(40.0f, stats.maxFrameMs, 1e-4f);
        assertEquals(50.0f, stats.onePercentLowFps, 1e-3f);
        assertEquals(25.0f, stats.pointOnePercentLowFps, 1e-3f);
        assertEquals(expectedSigma, stats.jitterSigmaMs, 1e-4f);
        assertEquals(3072.0f, stats.lastVramUsedMb, 1e-4f);

        // Verify odd sample count median
        ring.clear();
        float[] oddSamples = {10.0f, 50.0f, 20.0f, 40.0f, 30.0f};
        for (float ft : oddSamples) {
            ring.recordCpuFrame(ft, 5.0f, 0.5f, 0.1f, 512.0f);
        }
        ring.computeStats(stats, false, 0);
        assertEquals(30.0f, stats.medianFrameMs, 1e-4f);
    }

    @Test
    void frametimeDistributionHistogramFiveBuckets() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();

        float[] samples = {
                0.5f, 7.99f,            // bucket 0: < 8.0ms (2)
                8.0f, 12.0f, 14.29f,    // bucket 1: [8.0, 14.3) (3)
                14.3f, 16.69f,          // bucket 2: [14.3, 16.7) (2)
                16.7f, 24.99f,          // bucket 3: [16.7, 25.0) (2)
                25.0f, 60.0f            // bucket 4: >= 25.0ms (2)
        };
        for (float ft : samples) {
            ring.recordCpuFrame(ft, 4.0f, 1.0f, 0.1f, 1024.0f);
        }

        ring.computeStats(stats, false, 0);
        assertArrayEquals(new int[]{2, 3, 2, 2, 2}, stats.histogramBuckets);
    }

    @Test
    void yAxisHysteresisStepsUpImmediatelyAndStepsDownAfter120Samples() {
        FrameMetricsRing ring = new FrameMetricsRing();
        assertEquals(16.7f, ring.getCurrentYAxisScale(), 1e-4f);

        // Below 0.95 * 16.7 = 15.865 -> stays at 16.7
        assertEquals(16.7f, ring.updateYAxisScale(15.5f), 1e-4f);

        // Above 0.95 * 16.7 -> immediate step-up to 25.0
        assertEquals(25.0f, ring.updateYAxisScale(16.0f), 1e-4f);

        // Prev step is 16.7, threshold = 0.70 * 16.7 = 11.69
        // 119 samples below threshold must NOT step down
        for (int i = 0; i < 119; i++) {
            assertEquals(25.0f, ring.updateYAxisScale(11.0f), 1e-4f, "Premature step-down at sample " + (i + 1));
        }
        // 120th consecutive sample below threshold steps down to 16.7
        assertEquals(16.7f, ring.updateYAxisScale(11.0f), 1e-4f);

        // Interrupted streak resets counter
        assertEquals(25.0f, ring.updateYAxisScale(16.2f), 1e-4f);
        for (int i = 0; i < 100; i++) {
            assertEquals(25.0f, ring.updateYAxisScale(10.0f), 1e-4f);
        }
        // Value in hysteresis deadband (>= 11.69 and <= 23.75) resets streak
        assertEquals(25.0f, ring.updateYAxisScale(12.5f), 1e-4f);
        for (int i = 0; i < 119; i++) {
            assertEquals(25.0f, ring.updateYAxisScale(10.0f), 1e-4f);
        }
        assertEquals(16.7f, ring.updateYAxisScale(10.0f), 1e-4f);

        // Multi-step jump straight to 50.0 and 100.0
        assertEquals(50.0f, ring.updateYAxisScale(40.0f), 1e-4f);
        assertEquals(100.0f, ring.updateYAxisScale(98.0f), 1e-4f);
    }

    @Test
    void yAxisHysteresisTracksElapsedFramesDuringThrottledComputeStats() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();

        // Trigger step-up to 25.0 ms
        for (int i = 0; i < 15; i++) {
            ring.recordCpuFrame(18.0f, 8.0f, 4.0f, 0.1f, 2000.0f);
        }
        ring.computeStats(stats, false, 0);
        assertEquals(25.0f, stats.yAxisMaxMs, 1e-4f);

        // Flush high frames out of the 240-frame window with 240 low frames while calling computeStats only every 15 frames
        for (int batch = 0; batch < 16; batch++) {
            for (int f = 0; f < 15; f++) {
                ring.recordCpuFrame(9.0f, 4.0f, 1.0f, 0.1f, 2000.0f);
            }
            ring.computeStats(stats, false, 0);
        }
        // Now the window p99 is 9.0ms (< 0.70 * 16.7 = 11.69); 8 throttled ticks of 15 frames = 120 frames must step down
        for (int batch = 0; batch < 8; batch++) {
            for (int f = 0; f < 15; f++) {
                ring.recordCpuFrame(9.0f, 4.0f, 1.0f, 0.1f, 2000.0f);
            }
            ring.computeStats(stats, false, 0);
        }
        assertEquals(16.7f, stats.yAxisMaxMs, 1e-4f);
    }

    @Test
    void bottleneckClassifierIdentifiesGpuCpuVsyncAndBalanced() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();
        float[] groups = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

        // GPU_BOUND: gpuMs >= 0.82 * frameMs
        ring.clear();
        for (int i = 0; i < 10; i++) {
            ring.recordAlignedFrame(15.0f, 13.5f, groups, 5.0f, 6.0f, 0.2f, 2000.0f);
        }
        ring.computeStats(stats, false, 0);
        assertEquals(FrameMetricsRing.Bottleneck.GPU_BOUND, stats.bottleneck);

        // CPU_BOUND: cpuMs >= 0.82 * frameMs
        ring.clear();
        for (int i = 0; i < 10; i++) {
            ring.recordAlignedFrame(15.0f, 6.0f, groups, 13.5f, 0.3f, 0.2f, 2000.0f);
        }
        ring.computeStats(stats, false, 0);
        assertEquals(FrameMetricsRing.Bottleneck.CPU_BOUND, stats.bottleneck);

        // VSYNC_CAP via VSync acquire wait
        ring.clear();
        for (int i = 0; i < 10; i++) {
            ring.recordAlignedFrame(16.67f, 8.0f, groups, 6.0f, 1.0f, 6.0f, 2000.0f);
        }
        ring.computeStats(stats, true, 0);
        assertEquals(FrameMetricsRing.Bottleneck.VSYNC_CAP, stats.bottleneck);

        // VSYNC_CAP via finite FPS cap
        ring.clear();
        for (int i = 0; i < 10; i++) {
            ring.recordAlignedFrame(16.67f, 8.0f, groups, 6.0f, 0.5f, 0.1f, 2000.0f);
        }
        ring.computeStats(stats, false, 60);
        assertEquals(FrameMetricsRing.Bottleneck.VSYNC_CAP, stats.bottleneck);

        // BALANCED: neither GPU nor CPU dominates and no VSync/cap
        ring.clear();
        for (int i = 0; i < 10; i++) {
            ring.recordAlignedFrame(15.0f, 10.0f, groups, 9.5f, 1.0f, 0.2f, 2000.0f);
        }
        ring.computeStats(stats, false, 0);
        assertEquals(FrameMetricsRing.Bottleneck.BALANCED, stats.bottleneck);
    }

    @Test
    void nanInfinityAndNegativeInputsAreSanitizedToZero() {
        FrameMetricsRing ring = new FrameMetricsRing();
        FrameMetricsRing.SummaryStats stats = new FrameMetricsRing.SummaryStats();
        float[] badGroups = {
                Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -1.0f,
                -0.01f, Float.NaN, Float.POSITIVE_INFINITY, -99.0f
        };

        ring.recordAlignedFrame(Float.NaN, Float.POSITIVE_INFINITY, badGroups,
                Float.NEGATIVE_INFINITY, -5.0f, Float.NaN, -100.0f);
        ring.recordAlignedFrame(-10.0f, -2.5f, badGroups,
                Float.POSITIVE_INFINITY, Float.NaN, -0.5f, Float.POSITIVE_INFINITY);

        assertEquals(2, ring.getCpuCount());
        assertEquals(2, ring.getGpuCount());
        for (int i = 0; i < 2; i++) {
            assertEquals(0.0f, ring.getFrameTimeMs(i), 1e-6f);
            assertEquals(0.0f, ring.getCpuActiveMs(i), 1e-6f);
            assertEquals(0.0f, ring.getFenceWaitMs(i), 1e-6f);
            assertEquals(0.0f, ring.getAcquireMs(i), 1e-6f);
            assertEquals(0.0f, ring.getVramUsedMb(i), 1e-6f);
            assertEquals(0.0f, ring.getGpuTotalMs(i), 1e-6f);
            for (int g = 0; g < FrameMetricsRing.GPU_GROUP_COUNT; g++) {
                assertEquals(0.0f, ring.getGpuGroupMs(g, i), 1e-6f);
            }
        }

        ring.computeStats(stats, false, 0);
        assertTrue(Float.isFinite(stats.avgFrameMs));
        assertTrue(Float.isFinite(stats.avgFps));
        assertTrue(Float.isFinite(stats.jitterSigmaMs));
        assertEquals(0.0f, stats.avgFrameMs, 1e-6f);
        assertEquals(0.0f, stats.avgFps, 1e-6f);
        assertEquals(0.0f, stats.avgGpuMs, 1e-6f);

        assertEquals(16.7f, ring.updateYAxisScale(Float.NaN), 1e-4f);
        assertEquals(16.7f, ring.updateYAxisScale(Float.POSITIVE_INFINITY), 1e-4f);
        assertEquals(16.7f, ring.updateYAxisScale(-50.0f), 1e-4f);
    }
}

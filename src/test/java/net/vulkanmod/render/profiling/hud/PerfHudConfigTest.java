package net.vulkanmod.render.profiling.hud;

import net.vulkanmod.config.Config;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PerfHudConfigTest {

    private PerfHudMode savedMode;
    private PerfHudMode savedLastActiveMode;
    private PerfHudCorner savedCorner;
    private int savedOpacity;
    private int savedScale;
    private int savedRefreshMs;
    private boolean savedShowInF3;
    private boolean savedForceInBench;

    @BeforeEach
    void saveState() {
        savedMode = PerfHudConfig.MODE;
        savedLastActiveMode = PerfHudConfig.getLastActiveMode();
        savedCorner = PerfHudConfig.CORNER;
        savedOpacity = PerfHudConfig.OPACITY;
        savedScale = PerfHudConfig.SCALE_PERCENT;
        savedRefreshMs = PerfHudConfig.REFRESH_MS;
        savedShowInF3 = PerfHudConfig.SHOW_IN_F3;
        savedForceInBench = PerfHudConfig.FORCE_IN_BENCH;

        PerfHudConfig.reloadFromConfig(new Config());
        PerfHudConfig.setMode(PerfHudMode.STANDARD);
        PerfHudConfig.setMode(PerfHudMode.OFF);
    }

    @AfterEach
    void restoreState() {
        PerfHudConfig.setMode(savedLastActiveMode != null ? savedLastActiveMode : PerfHudMode.STANDARD);
        PerfHudConfig.setMode(savedMode);
        PerfHudConfig.setCorner(savedCorner);
        PerfHudConfig.setOpacity(savedOpacity);
        PerfHudConfig.setScalePercent(savedScale);
        PerfHudConfig.setRefreshMs(savedRefreshMs);
        PerfHudConfig.setShowInF3(savedShowInF3);
        PerfHudConfig.FORCE_IN_BENCH = savedForceInBench;
    }

    @Test
    void modeFromStringAndNextCycle() {
        assertEquals(PerfHudMode.OFF, PerfHudMode.fromString(null));
        assertEquals(PerfHudMode.OFF, PerfHudMode.fromString(""));
        assertEquals(PerfHudMode.OFF, PerfHudMode.fromString("   "));
        assertEquals(PerfHudMode.OFF, PerfHudMode.fromString("invalid"));
        assertEquals(PerfHudMode.OFF, PerfHudMode.fromString("off"));

        assertEquals(PerfHudMode.COMPACT, PerfHudMode.fromString("compact"));
        assertEquals(PerfHudMode.COMPACT, PerfHudMode.fromString("  COMPACT "));
        assertEquals(PerfHudMode.STANDARD, PerfHudMode.fromString("Standard"));
        assertEquals(PerfHudMode.DETAILED, PerfHudMode.fromString("detailed"));

        assertEquals(PerfHudMode.COMPACT, PerfHudMode.OFF.nextCycle());
        assertEquals(PerfHudMode.STANDARD, PerfHudMode.COMPACT.nextCycle());
        assertEquals(PerfHudMode.DETAILED, PerfHudMode.STANDARD.nextCycle());
        assertEquals(PerfHudMode.OFF, PerfHudMode.DETAILED.nextCycle());
    }

    @Test
    void cornerFromStringHandlesAliasesAndFallbacks() {
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudCorner.fromString(null));
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudCorner.fromString(""));
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudCorner.fromString("unknown"));
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudCorner.fromString("top_left"));

        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudCorner.fromString("top_right"));
        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudCorner.fromString("  TOP_RIGHT "));
        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudCorner.fromString("topright"));
        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudCorner.fromString("Right"));
    }

    @Test
    void settersClampRangesAndHandleNullDefaults() {
        PerfHudConfig.setOpacity(10);
        assertEquals(PerfHudConfig.MIN_OPACITY, PerfHudConfig.OPACITY);
        PerfHudConfig.setOpacity(150);
        assertEquals(PerfHudConfig.MAX_OPACITY, PerfHudConfig.OPACITY);
        PerfHudConfig.setOpacity(65);
        assertEquals(65, PerfHudConfig.OPACITY);

        PerfHudConfig.setScalePercent(20);
        assertEquals(PerfHudConfig.MIN_SCALE_PERCENT, PerfHudConfig.SCALE_PERCENT);
        PerfHudConfig.setScalePercent(250);
        assertEquals(PerfHudConfig.MAX_SCALE_PERCENT, PerfHudConfig.SCALE_PERCENT);
        PerfHudConfig.setScalePercent(100);
        assertEquals(100, PerfHudConfig.SCALE_PERCENT);

        PerfHudConfig.setRefreshMs(10);
        assertEquals(PerfHudConfig.MIN_REFRESH_MS, PerfHudConfig.REFRESH_MS);
        PerfHudConfig.setRefreshMs(2000);
        assertEquals(PerfHudConfig.MAX_REFRESH_MS, PerfHudConfig.REFRESH_MS);
        PerfHudConfig.setRefreshMs(250);
        assertEquals(250, PerfHudConfig.REFRESH_MS);

        PerfHudConfig.setCorner(PerfHudCorner.TOP_RIGHT);
        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudConfig.CORNER);
        PerfHudConfig.setCorner(null);
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudConfig.CORNER);

        PerfHudConfig.setMode(PerfHudMode.DETAILED);
        PerfHudConfig.setMode(null);
        assertEquals(PerfHudMode.OFF, PerfHudConfig.MODE);
    }

    @Test
    void togglePreservesLastActiveModeAndCycleModeWrapsAround() {
        // Default lastActiveMode is STANDARD
        assertEquals(PerfHudMode.OFF, PerfHudConfig.MODE);
        assertEquals(PerfHudMode.STANDARD, PerfHudConfig.getLastActiveMode());

        // Toggle OFF -> STANDARD -> OFF
        assertEquals(PerfHudMode.STANDARD, PerfHudConfig.toggle());
        assertEquals(PerfHudMode.STANDARD, PerfHudConfig.MODE);
        assertEquals(PerfHudMode.OFF, PerfHudConfig.toggle());
        assertEquals(PerfHudMode.OFF, PerfHudConfig.MODE);

        // Select DETAILED, then toggle OFF and back ON -> restores DETAILED
        PerfHudConfig.setMode(PerfHudMode.DETAILED);
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.getLastActiveMode());
        assertEquals(PerfHudMode.OFF, PerfHudConfig.toggle());
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.toggle());
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.MODE);

        // Cycle: DETAILED -> OFF -> COMPACT -> STANDARD -> DETAILED
        assertEquals(PerfHudMode.OFF, PerfHudConfig.cycleMode());
        assertEquals(PerfHudMode.COMPACT, PerfHudConfig.cycleMode());
        assertEquals(PerfHudMode.STANDARD, PerfHudConfig.cycleMode());
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.cycleMode());
    }

    @Test
    void isVisibleRespectsModeAndShowInF3() {
        PerfHudConfig.FORCE_IN_BENCH = true;

        PerfHudConfig.setMode(PerfHudMode.OFF);
        PerfHudConfig.setShowInF3(false);
        assertFalse(PerfHudConfig.isVisible(false));
        assertFalse(PerfHudConfig.isVisible(true));

        PerfHudConfig.setMode(PerfHudMode.COMPACT);
        assertTrue(PerfHudConfig.isVisible(false));
        assertFalse(PerfHudConfig.isVisible(true));

        PerfHudConfig.setShowInF3(true);
        assertTrue(PerfHudConfig.isVisible(false));
        assertTrue(PerfHudConfig.isVisible(true));
    }

    @Test
    void reloadFromConfigAppliesDefaultsAndCustomValues() {
        Config custom = new Config();
        custom.perfHudMode = "DETAILED";
        custom.perfHudCorner = "TOP_RIGHT";
        custom.perfHudOpacity = 90;
        custom.perfHudScale = 110;
        custom.perfHudRefreshMs = 350;
        custom.perfHudShowInF3 = true;

        PerfHudConfig.reloadFromConfig(custom);
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.MODE);
        assertEquals(PerfHudMode.DETAILED, PerfHudConfig.getLastActiveMode());
        assertEquals(PerfHudCorner.TOP_RIGHT, PerfHudConfig.CORNER);
        assertEquals(90, PerfHudConfig.OPACITY);
        assertEquals(110, PerfHudConfig.SCALE_PERCENT);
        assertEquals(350, PerfHudConfig.REFRESH_MS);
        assertTrue(PerfHudConfig.SHOW_IN_F3);

        PerfHudConfig.reloadFromConfig(new Config());
        assertEquals(PerfHudMode.OFF, PerfHudConfig.MODE);
        assertEquals(PerfHudCorner.TOP_LEFT, PerfHudConfig.CORNER);
        assertEquals(PerfHudConfig.DEFAULT_OPACITY, PerfHudConfig.OPACITY);
        assertEquals(PerfHudConfig.DEFAULT_SCALE_PERCENT, PerfHudConfig.SCALE_PERCENT);
        assertEquals(PerfHudConfig.DEFAULT_REFRESH_MS, PerfHudConfig.REFRESH_MS);
        assertFalse(PerfHudConfig.SHOW_IN_F3);
    }
}

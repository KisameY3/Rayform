package net.vulkanmod.render.profiling.hud;

import java.util.Locale;

/**
 * Display density modes for the real-time Performance Metrics HUD.
 */
public enum PerfHudMode {
    OFF,
    COMPACT,
    STANDARD,
    DETAILED;

    public static PerfHudMode fromString(String value) {
        if (value == null || value.isBlank()) {
            return OFF;
        }
        return switch (value.trim().toUpperCase(Locale.ROOT)) {
            case "COMPACT" -> COMPACT;
            case "STANDARD" -> STANDARD;
            case "DETAILED" -> DETAILED;
            default -> OFF;
        };
    }

    public String toConfigString() {
        return name();
    }

    public PerfHudMode nextCycle() {
        return switch (this) {
            case OFF -> COMPACT;
            case COMPACT -> STANDARD;
            case STANDARD -> DETAILED;
            case DETAILED -> OFF;
        };
    }
}

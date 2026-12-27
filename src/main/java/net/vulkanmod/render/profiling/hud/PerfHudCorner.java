package net.vulkanmod.render.profiling.hud;

import java.util.Locale;

/**
 * Screen anchor corners supported by the Performance Metrics HUD.
 */
public enum PerfHudCorner {
    TOP_LEFT,
    TOP_RIGHT;

    public static PerfHudCorner fromString(String value) {
        if (value == null || value.isBlank()) {
            return TOP_LEFT;
        }
        return switch (value.trim().toUpperCase(Locale.ROOT)) {
            case "TOP_RIGHT", "TOPRIGHT", "RIGHT" -> TOP_RIGHT;
            default -> TOP_LEFT;
        };
    }

    public String toConfigString() {
        return name();
    }
}

package net.vulkanmod.render.vertex.format;

public abstract class I32_SNorm {
    private static final float NORM_INV = 1.0f / 127.0f;
    public static final int MAX_NORMAL_TAG_SLOT = 254;

    public static int packNormal(float x, float y, float z) {
        int ix = Math.round(Math.max(-1.0f, Math.min(1.0f, x)) * 127.0f);
        int iy = Math.round(Math.max(-1.0f, Math.min(1.0f, y)) * 127.0f);
        int iz = Math.round(Math.max(-1.0f, Math.min(1.0f, z)) * 127.0f);

        return (ix & 0xFF) | ((iy & 0xFF) << 8) | ((iz & 0xFF) << 16);
    }

    /**
     * Encodes an unsigned slot in {@code [0, 254]} into a signed SNORM byte in {@code [-127, 127]}
     * (never {@code -128}, which aliases {@code -127} under {@code VK_FORMAT_R8G8B8A8_SNORM}).
     * Slot {@code 0} maps to byte {@code 0} so untagged vertices remain slot {@code 0}.
     */
    public static int encodeNormalTagByte(int slot) {
        if (slot <= 0 || slot > MAX_NORMAL_TAG_SLOT) {
            return 0;
        }
        return (slot <= 127) ? slot : (slot - 255);
    }

    public static int packNormalWithTag(float x, float y, float z, int slot) {
        int tagByte = encodeNormalTagByte(slot);
        return packNormal(x, y, z) | ((tagByte & 0xFF) << 24);
    }

    /** Decodes the slot packed into byte 3 using the exact Vulkan SNORM round-trip rule. */
    public static int unpackNormalTagSlot(int packedNormal) {
        int raw = (byte) ((packedNormal >> 24) & 0xFF);
        if (raw == -128) {
            raw = -127;
        }
        return (raw >= 0) ? raw : (raw + 255);
    }

    public static int packNormal(int x, int y, int z) {
        return (x & 0xFF) | (y & 0xFF) << 8|  (z & 0xFF) << 16;
    }

    public static float unpackX(int i) {
        return (byte)(i & 0xFF) * NORM_INV;
    }

    public static float unpackY(int i) {
        return (byte)((i >> 8) & 0xFF) * NORM_INV;
    }

    public static float unpackZ(int i) {
        return (byte)((i >> 16) & 0xFF) * NORM_INV;
    }
}

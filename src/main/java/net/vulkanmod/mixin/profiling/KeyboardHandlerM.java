package net.vulkanmod.mixin.profiling;

import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.blaze3d.platform.Window;
import net.minecraft.client.KeyboardHandler;
import net.minecraft.client.Minecraft;
import net.minecraft.client.input.KeyEvent;
import net.vulkanmod.render.profiling.BuildTimeProfiler;
import net.vulkanmod.render.profiling.ProfilerOverlay;
import net.vulkanmod.render.profiling.hud.PerfHudConfig;
import org.lwjgl.glfw.GLFW;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(KeyboardHandler.class)
public class KeyboardHandlerM {

    @Inject(method = "keyPress", at = @At("HEAD"))
    private void injPerfHudHotkeys(long windowHandle, int action, KeyEvent keyEvent, CallbackInfo ci) {
        if (action != GLFW.GLFW_PRESS || keyEvent.key() != GLFW.GLFW_KEY_F9) {
            return;
        }
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.getWindow() == null || windowHandle != mc.getWindow().handle()) {
            return;
        }
        Window window = mc.getWindow();
        boolean alt = InputConstants.isKeyDown(window, GLFW.GLFW_KEY_LEFT_ALT)
                || InputConstants.isKeyDown(window, GLFW.GLFW_KEY_RIGHT_ALT);
        if (!alt) {
            return;
        }
        boolean shift = InputConstants.isKeyDown(window, GLFW.GLFW_KEY_LEFT_SHIFT)
                || InputConstants.isKeyDown(window, GLFW.GLFW_KEY_RIGHT_SHIFT);
        if (shift) {
            PerfHudConfig.cycleModeAndSave();
        } else {
            PerfHudConfig.toggleAndSave();
        }
    }

    @Inject(method = "keyPress", at = @At(value = "INVOKE",
            target = "Lnet/minecraft/client/KeyMapping;set(Lcom/mojang/blaze3d/platform/InputConstants$Key;Z)V",
            ordinal = 1, shift = At.Shift.AFTER))
    private void injOverlayToggle(long l, int i, KeyEvent keyEvent, CallbackInfo ci) {
        Window window = Minecraft.getInstance().getWindow();
        if (InputConstants.isKeyDown(window, GLFW.GLFW_KEY_LEFT_ALT)) {
            switch (keyEvent.key()) {
                case GLFW.GLFW_KEY_F8 -> ProfilerOverlay.toggle();
                case GLFW.GLFW_KEY_F10 -> BuildTimeProfiler.startBench();
            }
        }
        else if (ProfilerOverlay.shouldRender) {
            ProfilerOverlay.onKeyPress(keyEvent.key());
        }
    }
}

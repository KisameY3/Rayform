package net.vulkanmod.mixin.profiling;

import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Gui;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.DebugScreenOverlay;
import net.minecraft.client.gui.screens.LevelLoadingScreen;
import net.vulkanmod.render.profiling.ProfilerOverlay;
import net.vulkanmod.render.profiling.hud.PerfHudConfig;
import net.vulkanmod.render.profiling.hud.PerfHudCorner;
import net.vulkanmod.render.profiling.hud.PerfHudOverlay;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Gui.class)
public class GuiMixin {

    @Shadow @Final private Minecraft minecraft;
    @Shadow @Final private DebugScreenOverlay debugOverlay;

    @Inject(method = "<init>", at = @At("RETURN"))
    private void createProfilerOverlay(Minecraft minecraft, CallbackInfo ci) {
        ProfilerOverlay.createInstance(minecraft);
        PerfHudOverlay.createInstance(minecraft);
    }

    @Inject(method = "render", at = @At(value = "RETURN"))
    private void renderProfilerOverlay(GuiGraphics guiGraphics, DeltaTracker deltaTracker, CallbackInfo ci) {
        if (this.minecraft.screen instanceof LevelLoadingScreen) {
            return;
        }
        boolean f3Open = this.debugOverlay.showDebugScreen();
        boolean hideGui = this.minecraft.options.hideGui;
        boolean perfVisible = !hideGui && PerfHudOverlay.INSTANCE != null && PerfHudConfig.isVisible(f3Open);
        if (perfVisible) {
            PerfHudOverlay.INSTANCE.render(guiGraphics);
        }
        if (ProfilerOverlay.shouldRender && !f3Open && !hideGui
                && !(perfVisible && PerfHudConfig.CORNER == PerfHudCorner.TOP_LEFT)) {
            ProfilerOverlay.INSTANCE.render(guiGraphics);
        }
    }
}

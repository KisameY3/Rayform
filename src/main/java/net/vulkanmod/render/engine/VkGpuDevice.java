package net.vulkanmod.render.engine;

import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.opengl.*;
import com.mojang.blaze3d.pipeline.CompiledRenderPipeline;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.preprocessor.GlslPreprocessor;
import com.mojang.blaze3d.shaders.ShaderSource;
import com.mojang.blaze3d.shaders.ShaderType;
import com.mojang.blaze3d.systems.CommandEncoder;
import com.mojang.blaze3d.systems.GpuDevice;
import com.mojang.blaze3d.textures.*;
import com.mojang.logging.LogUtils;
import net.fabricmc.api.EnvType;
import net.fabricmc.api.Environment;
import net.minecraft.client.renderer.ShaderDefines;
import net.minecraft.resources.Identifier;
import net.vulkanmod.gl.VkGlTexture;
import net.vulkanmod.interfaces.shader.ExtendedRenderPipeline;
import net.vulkanmod.render.shader.ShaderLoadUtil;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.ModelPartMotionTracker;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.converter.*;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.shader.layout.AlignedStruct;
import net.vulkanmod.vulkan.shader.layout.Uniform;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.apache.commons.lang3.StringUtils;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.vulkan.VK10;
import org.slf4j.Logger;

import java.nio.ByteBuffer;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiFunction;
import java.util.function.Supplier;

@SuppressWarnings("NullableProblems")
public class VkGpuDevice implements GpuDevice {
    private static final Logger LOGGER = LogUtils.getLogger();

    private static final ShaderDefines GLOBAL_DEFINES = ShaderDefines.builder()
                                                                     .define("gl_VertexID", "gl_VertexIndex")
                                                                     .define("gl_InstanceID", "gl_InstanceIndex")
                                                                     .define("sample", "sample1")
                                                                     .define("sampler", "sampler1")
                                                                     .build();

    private final VkCommandEncoder encoder;
    private final VkDebugLabel debugLabels;
    private final int maxSupportedTextureSize;
    private final int uniformOffsetAlignment;
    private final ShaderSource defaultShaderSource;
    private final Map<RenderPipeline, GlRenderPipeline> pipelineCache = new IdentityHashMap<>();
    private final Map<ShaderCompilationKey, GlShaderModule> shaderCache = new HashMap<>();
    private final Set<String> enabledExtensions = new HashSet<>();

    private final Map<ShaderCompilationKey, String> shaderSrcCache = new HashMap<>();

    public VkGpuDevice(long l, int i, boolean bl, ShaderSource shaderSource, boolean bl2) {
        this.debugLabels = VkDebugLabel.create(bl2, this.enabledExtensions);
        this.maxSupportedTextureSize = VRenderSystem.maxSupportedTextureSize();
        this.uniformOffsetAlignment = (int) DeviceManager.deviceProperties().limits().minUniformBufferOffsetAlignment();
        this.defaultShaderSource = shaderSource;

        this.encoder = new VkCommandEncoder(this);
    }

    public VkDebugLabel debugLabels() {
        return this.debugLabels;
    }

    @Override
    public CommandEncoder createCommandEncoder() {
        return this.encoder;
    }

    @Override
    public GpuSampler createSampler(AddressMode addressMode, AddressMode addressMode2, FilterMode filterMode,
                                    FilterMode filterMode2, int maxAnisotropy, OptionalDouble maxLod) {
        return new VkSampler(addressMode, addressMode2, filterMode, filterMode2, maxAnisotropy, maxLod);
    }

    @Override
    public GpuTexture createTexture(@Nullable Supplier<String> supplier, int usage, TextureFormat textureFormat, int width, int height, int layers, int mipLevels) {
        return this.createTexture(this.debugLabels.exists() && supplier != null ? supplier.get() : null, usage, textureFormat, width, height, layers, mipLevels);
    }

    @Override
    public GpuTexture createTexture(@Nullable String string, int usage, TextureFormat textureFormat, int width, int height, int layers, int mipLevels) {
        if (mipLevels < 1) {
            throw new IllegalArgumentException("mipLevels must be at least 1");
        } else {
            int id = VkGlTexture.genTextureId();
            if (string == null) {
                string = String.valueOf(id);
            }

            int format = VkGpuTexture.vkFormat(textureFormat);
            int viewType = VkGpuTexture.vkImageViewType(usage);
            boolean depthFormat = VulkanImage.isDepthFormat(format);
            int attachmentUsage = depthFormat ? VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK10.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

            VulkanImage texture = VulkanImage.builder(width, height)
                                             .setName(string)
                                             .setFormat(format)
                                             .setArrayLayers(layers)
                                             .setMipLevels(mipLevels)
                                             .addUsage(attachmentUsage)
                                             .setViewType(viewType)
                                             .createVulkanImage();

            VkGlTexture vGlTexture = VkGlTexture.getTexture(id);
            vGlTexture.setVulkanImage(texture);
            VkGlTexture.bindTexture(id);

            VkGpuTexture glTexture = new VkGpuTexture(usage, string, textureFormat, width, height, layers, mipLevels, id, vGlTexture);
            this.debugLabels.applyLabel(glTexture);
            return glTexture;
        }
    }

    public VkGpuTexture gpuTextureFromVulkanImage(VulkanImage image) {
        int id = VkGlTexture.genTextureId();
        VkGlTexture glTexture = VkGlTexture.getTexture(id);
        glTexture.setVulkanImage(image);
        TextureFormat textureFormat = VkGpuTexture.textureFormat(image.format);
        VkGpuTexture gpuTexture = new VkGpuTexture(0, image.name, textureFormat, image.width, image.height, 1, image.mipLevels, id, glTexture);
        this.debugLabels.applyLabel(gpuTexture);
        return gpuTexture;
    }

    @Override
    public GpuTextureView createTextureView(GpuTexture gpuTexture) {
        return this.createTextureView(gpuTexture, 0, gpuTexture.getMipLevels());
    }

    @Override
    public GpuTextureView createTextureView(GpuTexture gpuTexture, int startLevel, int levels) {
        if (gpuTexture.isClosed()) {
            throw new IllegalArgumentException("Can't create texture view with closed texture");
        } else if (startLevel >= 0 && startLevel + levels <= gpuTexture.getMipLevels()) {

            // Try to convert gpuTexture to VkGpuTexture in case it's not
            if (gpuTexture.getClass() != VkGpuTexture.class) {
                gpuTexture = VkGpuTexture.fromGlTexture((GlTexture) gpuTexture);
            }

            return new VkTextureView((VkGpuTexture) gpuTexture, startLevel, levels);
        } else {
            throw new IllegalArgumentException(
                    levels + " mip levels starting from " + startLevel + " would be out of range for texture with only " + gpuTexture.getMipLevels() + " mip levels"
            );
        }
    }

    @Override
    public GpuBuffer createBuffer(@Nullable Supplier<String> supplier, @GpuBuffer.Usage int usage, long size) {
        if (size <= 0) {
            throw new IllegalArgumentException("Buffer size must be greater than zero");
        } else {
            return new VkGpuBuffer(this.debugLabels, supplier, usage, size);
        }
    }

    @Override
    public GpuBuffer createBuffer(@Nullable Supplier<String> supplier, int usage, ByteBuffer byteBuffer) {
        if (!byteBuffer.hasRemaining()) {
            throw new IllegalArgumentException("Buffer source must not be empty");
        } else {
            VkGpuBuffer glBuffer = new VkGpuBuffer(this.debugLabels, supplier, usage, byteBuffer.remaining());
            this.encoder.writeToBuffer(glBuffer.slice(), byteBuffer);
            return glBuffer;
        }
    }

    @Override
    public String getImplementationInformation() {
        return "Vulkan " + Vulkan.getDevice().vkVersion + ", " + Vulkan.getDevice().vendorIdString;
    }

    @Override
    public List<String> getLastDebugMessages() {
        return Collections.emptyList();
    }

    @Override
    public boolean isDebuggingEnabled() {
        return false;
    }

    @Override
    public String getRenderer() {
        return DeviceManager.device.deviceName;
    }

    @Override
    public String getVendor() {
        return Vulkan.getDevice().vendorIdString;
    }

    @Override
    public String getBackendName() {
        return "Vulkan";
    }

    @Override
    public String getVersion() {
        return Vulkan.getDevice().vkVersion;
    }

    private static int getMaxSupportedTextureSize() {
        int i = GlStateManager._getInteger(3379);

        for (int j = Math.max(32768, i); j >= 1024; j >>= 1) {
            GlStateManager._texImage2D(32868, 0, 6408, j, j, 0, 6408, 5121, null);
            int k = GlStateManager._getTexLevelParameter(32868, 0, 4096);
            if (k != 0) {
                return j;
            }
        }

        int jx = Math.max(i, 1024);
        LOGGER.info("Failed to determine maximum texture size by probing, trying GL_MAX_TEXTURE_SIZE = {}", jx);
        return jx;
    }

    @Override
    public int getMaxTextureSize() {
        return this.maxSupportedTextureSize;
    }

    @Override
    public int getUniformOffsetAlignment() {
        return this.uniformOffsetAlignment;
    }

    @Override
    public void clearPipelineCache() {
        for (GlRenderPipeline glRenderPipeline : this.pipelineCache.values()) {
            if (glRenderPipeline.program() != GlProgram.INVALID_PROGRAM) {
                glRenderPipeline.program().close();
            }
        }

        this.pipelineCache.clear();

        for (GlShaderModule glShaderModule : this.shaderCache.values()) {
            if (glShaderModule != GlShaderModule.INVALID_SHADER) {
                glShaderModule.close();
            }
        }

        this.shaderCache.clear();
        DEFER_TO_FORWARD_CACHE.clear();
        ENTITY_PIXEL_ART_CACHE.clear();
    }

    @Override
    public List<String> getEnabledExtensions() {
        return new ArrayList(this.enabledExtensions);
    }

    @Override
    public int getMaxSupportedAnisotropy() {
        // TODO query max supported anisotropy
        return 16;
    }

    @Override
    public void close() {
        this.clearPipelineCache();
    }

    protected GlShaderModule getOrCompileShader(
            Identifier resourceLocation, ShaderType shaderType, ShaderDefines shaderDefines, BiFunction<Identifier, ShaderType, String> biFunction
    ) {
        ShaderCompilationKey shaderCompilationKey = new ShaderCompilationKey(resourceLocation, shaderType, shaderDefines);
        return this.shaderCache.computeIfAbsent(shaderCompilationKey, shaderCompilationKey2 -> this.compileShader(shaderCompilationKey, biFunction));
    }

    protected String getCachedShaderSrc(Identifier resourceLocation, ShaderType shaderType, ShaderDefines shaderDefines, ShaderSource shaderSourceGetter) {
        ShaderCompilationKey shaderCompilationKey = new ShaderCompilationKey(resourceLocation, shaderType, shaderDefines);

        return this.shaderSrcCache.computeIfAbsent(shaderCompilationKey, compilationKey -> {
            String shaderExtension = switch (shaderType) {
                case VERTEX -> ".vsh";
                case FRAGMENT -> ".fsh";
            };

            String shaderName = resourceLocation.getPath() + shaderExtension;

            if (ShaderLoadUtil.REMAPPED_SHADERS.contains(shaderName)) {
                String src = ShaderLoadUtil.getShaderSource(resourceLocation, shaderType);

                if (src == null) {
                    throw new RuntimeException("shader: (%s) not found.".formatted(src));
                }

                return src;
            }

            return shaderSourceGetter.get(compilationKey.id, compilationKey.type);
        });
    }

    public CompiledRenderPipeline precompilePipeline(RenderPipeline renderPipeline, @Nullable ShaderSource shaderSourceGetter) {
        shaderSourceGetter = shaderSourceGetter == null ? this.defaultShaderSource : shaderSourceGetter;

        try {
            compilePipeline(renderPipeline, shaderSourceGetter);
        } catch (Exception e) {
            throw new RuntimeException("Caught exception compiling pipeline: %s".formatted(renderPipeline.toString()), e);
        }


        return new VkRenderPipeline(renderPipeline);
    }

    public void compilePipeline(RenderPipeline renderPipeline) {
        this.compilePipeline(renderPipeline, this.defaultShaderSource);
    }

    private GlShaderModule compileShader(ShaderCompilationKey shaderCompilationKey, BiFunction<Identifier, ShaderType, String> biFunction) {
        String string = biFunction.apply(shaderCompilationKey.id, shaderCompilationKey.type);
        if (string == null) {
            LOGGER.error("Couldn't find source for {} shader ({})", shaderCompilationKey.type, shaderCompilationKey.id);
            return GlShaderModule.INVALID_SHADER;
        } else {
            String string2 = GlslPreprocessor.injectDefines(string, shaderCompilationKey.defines);
            int i = GlStateManager.glCreateShader(GlConst.toGl(shaderCompilationKey.type));
            GlStateManager.glShaderSource(i, string2);
            GlStateManager.glCompileShader(i);
            if (GlStateManager.glGetShaderi(i, 35713) == 0) {
                String string3 = StringUtils.trim(GlStateManager.glGetShaderInfoLog(i, 32768));
                LOGGER.error("Couldn't compile {} shader ({}): {}", shaderCompilationKey.type.getName(), shaderCompilationKey.id, string3);
                return GlShaderModule.INVALID_SHADER;
            } else {
                GlShaderModule glShaderModule = new GlShaderModule(i, shaderCompilationKey.id, shaderCompilationKey.type);
                this.debugLabels.applyLabel(glShaderModule);
                return glShaderModule;
            }
        }
    }

    private void compilePipeline(RenderPipeline renderPipeline, ShaderSource shaderSrcGetter) {
        String locationPath = renderPipeline.getLocation().getPath();

        String configName;
        if (locationPath.contains("core")) {
            configName = locationPath.split("/")[1];
        } else {
            configName = locationPath;
        }

        Pipeline.Builder builder = new Pipeline.Builder(renderPipeline.getVertexFormat(), configName);
        GraphicsPipeline pipeline;
        ExtendedRenderPipeline extPipeline = ExtendedRenderPipeline.of(renderPipeline);

        Identifier vertexShaderLocation = renderPipeline.getVertexShader();
        Identifier fragmentShaderLocation = renderPipeline.getFragmentShader();

        ShaderDefines shaderDefines = renderPipeline.getShaderDefines();

        String vshSrc = this.getCachedShaderSrc(vertexShaderLocation, ShaderType.VERTEX, shaderDefines, shaderSrcGetter);
        String fshSrc = this.getCachedShaderSrc(fragmentShaderLocation, ShaderType.FRAGMENT, shaderDefines, shaderSrcGetter);

        vshSrc = GlslPreprocessor.injectDefines(vshSrc, GLOBAL_DEFINES);
        fshSrc = GlslPreprocessor.injectDefines(fshSrc, GLOBAL_DEFINES);
        vshSrc = GlslPreprocessor.injectDefines(vshSrc, shaderDefines);
        fshSrc = GlslPreprocessor.injectDefines(fshSrc, shaderDefines);

        String mrtFshSrc = null;
        String fwdFshSrc = null;
        if (shouldWrapMrt(renderPipeline, fragmentShaderLocation, fshSrc)) {
            List<String> attrNames = renderPipeline.getVertexFormat().getElementAttributeNames();
            String pipePath = renderPipeline.getLocation().getPath();
            String fragPath = fragmentShaderLocation.getPath();
            boolean isParticle = hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                    || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS);
            boolean isEntityShadow = hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                    || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS);
            boolean isFullEmissive = hasAnySegment(pipePath, MRT_FULL_EMISSIVE_SEGMENTS)
                    || hasAnySegment(fragPath, MRT_FULL_EMISSIVE_SEGMENTS);
            boolean isLines = hasAnySegment(pipePath, MRT_LINES_SEGMENTS)
                    || hasAnySegment(fragPath, MRT_LINES_SEGMENTS);
            boolean isGlint = hasAnySegment(pipePath, FWD_GLINT_SEGMENTS)
                    || hasAnySegment(fragPath, FWD_GLINT_SEGMENTS);
            boolean isEntity = !isParticle && !isEntityShadow
                    && (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS) || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS));

            int[] vsMainSpan = findUncommented(vshSrc, VOID_MAIN_PATTERN);
            boolean hasVsMain = vsMainSpan != null;
            String vsMainBody = hasVsMain ? vshSrc.substring(vsMainSpan[1]) : "";
            boolean hasUv2SkyLight = hasVsMain
                    && attrNames.contains("UV2")
                    && hasUncommented(vshSrc, IN_UV2_PATTERN);
            boolean hasVertexNormal = hasVsMain
                    && !isLines
                    && !attrNames.contains("LineWidth")
                    && attrNames.contains("Normal")
                    && hasUncommented(vshSrc, IN_NORMAL_PATTERN);
            boolean hasRawColor = hasVsMain
                    && attrNames.contains("Color")
                    && hasUncommented(vshSrc, IN_COLOR_PATTERN);
            boolean hasCamRelPos = hasVsMain
                    && (isEntity || isParticle || isGlint)
                    && attrNames.contains("Position")
                    && hasUncommented(vshSrc, IN_POSITION_PATTERN)
                    && !hasUncommented(vsMainBody, MODEL_OFFSET_PATTERN)
                    && !hasUncommented(vsMainBody, CHUNK_OFFSET_PATTERN);
            boolean stripBakedVertexLighting = hasRawColor
                    && !isParticle
                    && !isFullEmissive
                    && !hasUncommented(vsMainBody, COLOR_MODULATOR_PATTERN)
                    && hasUncommented(vsMainBody, BAKED_LIGHT_VS_PATTERN);
            boolean emitRawColorVs = stripBakedVertexLighting
                    || (hasRawColor && isParticle && hasUncommented(vsMainBody, BAKED_LIGHT_VS_PATTERN));

            mrtFshSrc = buildMrtFragmentShader(
                    renderPipeline,
                    fragmentShaderLocation,
                    fshSrc,
                    hasUv2SkyLight,
                    hasVertexNormal,
                    stripBakedVertexLighting,
                    hasCamRelPos
            );
            fwdFshSrc = buildForwardHdrFragmentShader(
                    renderPipeline,
                    fragmentShaderLocation,
                    fshSrc,
                    hasUv2SkyLight,
                    hasVertexNormal,
                    emitRawColorVs,
                    hasCamRelPos
            );
            fshSrc = injectHybridCamKeepAlive(fshSrc);
            if (hasUv2SkyLight || hasVertexNormal || emitRawColorVs || hasCamRelPos) {
                vshSrc = injectHybridVertexOutputs(
                        vshSrc,
                        hasUv2SkyLight,
                        hasVertexNormal,
                        emitRawColorVs,
                        hasCamRelPos
                );
            }
        }

        SpirvCompiler.SPIRV vsCompiled = null;
        SpirvCompiler.SPIRV fsCompiled = null;
        SpirvCompiler.SPIRV mrtCompiled = null;
        SpirvCompiler.SPIRV fwdCompiled = null;
        try {
            vsCompiled = SpirvCompiler.compileShader(vertexShaderLocation.getPath(), vshSrc, SpirvCompiler.ShaderKind.VERTEX_SHADER);
            var vsSpirv = SpirvShader.createFromSpirv(vertexShaderLocation.getPath(), vsCompiled.bytecode());

            fsCompiled = SpirvCompiler.compileShader(fragmentShaderLocation.getPath(), fshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
            var fsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath(), fsCompiled.bytecode());

            SpirvPipeline spirvPipeline = new SpirvPipeline(vsSpirv, fsSpirv);
            spirvPipeline.updateLocations(renderPipeline.getVertexFormat().getElementAttributeNames());

            if (mrtFshSrc != null) {
                mrtCompiled = SpirvCompiler.compileShader(
                        fragmentShaderLocation.getPath() + ".mrt", mrtFshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
                var mrtFsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath() + ".mrt", mrtCompiled.bytecode());
                if (spirvPipeline.syncFragmentShader(mrtFsSpirv)) {
                    builder.setMrtFragSpirv(mrtFsSpirv.spirv());
                } else {
                    LOGGER.warn("Skipping MRT fragment shader for pipeline {} due to descriptor binding mismatch",
                            renderPipeline.getLocation());
                }
            }

            if (fwdFshSrc != null) {
                fwdCompiled = SpirvCompiler.compileShader(
                        fragmentShaderLocation.getPath() + ".fwd", fwdFshSrc, SpirvCompiler.ShaderKind.FRAGMENT_SHADER);
                var fwdFsSpirv = SpirvShader.createFromSpirv(fragmentShaderLocation.getPath() + ".fwd", fwdCompiled.bytecode());
                if (spirvPipeline.syncFragmentShader(fwdFsSpirv)) {
                    builder.setFwdFragSpirv(fwdFsSpirv.spirv());
                } else {
                    LOGGER.warn("Skipping forward HDR fragment shader for pipeline {} due to descriptor binding mismatch",
                            renderPipeline.getLocation());
                }
            }

            List<ImageDescriptor> samplers = spirvPipeline.getSamplerList();
            List<UBO> ubos = spirvPipeline.createUBOs();
            if (mrtFshSrc != null) {
                patchHybridEntityCamUbo(ubos);
            }

            builder.setShaderSpirv(SpirvCompiler.ShaderKind.VERTEX_SHADER, vsSpirv.spirv());
            builder.setShaderSpirv(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, fsSpirv.spirv());

            builder.setUniforms(ubos, samplers);

            try {
                pipeline = builder.createGraphicsPipeline();
            } catch (Exception e) {
                e.printStackTrace();
                throw new RuntimeException("Exception while compiling pipeline %s".formatted(renderPipeline));
            }
        } catch (ShaderCompileException e) {
            throw new RuntimeException(e);
        } finally {
            if (fwdCompiled != null) {
                fwdCompiled.free();
            }
            if (mrtCompiled != null) {
                mrtCompiled.free();
            }
            if (fsCompiled != null) {
                fsCompiled.free();
            }
            if (vsCompiled != null) {
                vsCompiled.free();
            }
        }

        EGlProgram eGlProgram = new EGlProgram(1, configName);
        eGlProgram.setupUniforms(pipeline, renderPipeline.getUniforms(), renderPipeline.getSamplers());
        extPipeline.setProgram(eGlProgram);

        extPipeline.setPipeline(pipeline);
    }

    private static final java.util.regex.Pattern VERSION_LINE_PATTERN =
            java.util.regex.Pattern.compile("^\\s*#version\\s+(\\d+)([^\\r\\n]*)", java.util.regex.Pattern.MULTILINE);
    private static final java.util.regex.Pattern VOID_MAIN_PATTERN =
            java.util.regex.Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)\\s*\\{");
    private static final java.util.regex.Pattern OUT_FRAG_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bout\\s+vec4\\s+fragColor\\s*;");
    private static final java.util.regex.Pattern IN_LIGHTMAP_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec4\\s+lightMapColor\\s*;");
    private static final java.util.regex.Pattern MUL_LIGHTMAP_PATTERN =
            java.util.regex.Pattern.compile("\\bcolor\\s*\\*=\\s*lightMapColor\\s*;");
    private static final java.util.regex.Pattern IN_UV2_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+ivec2\\s+UV2\\s*;");
    private static final java.util.regex.Pattern IN_NORMAL_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec3\\s+Normal\\s*;");
    private static final java.util.regex.Pattern NORMAL_IDENT_PATTERN =
            java.util.regex.Pattern.compile("\\bNormal\\b(?!\\s*\\.)");
    private static final java.util.regex.Pattern IN_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec4\\s+Color\\s*;");
    private static final java.util.regex.Pattern IN_POSITION_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec3\\s+Position\\s*;");
    private static final java.util.regex.Pattern IN_OVERLAY_COLOR_PATTERN =
            java.util.regex.Pattern.compile("\\bin\\s+vec4\\s+overlayColor\\s*;");
    private static final java.util.regex.Pattern MODEL_OFFSET_PATTERN =
            java.util.regex.Pattern.compile("\\bModelOffset\\b");
    private static final java.util.regex.Pattern CHUNK_OFFSET_PATTERN =
            java.util.regex.Pattern.compile("\\b(ChunkOffset|ChunkPosition)\\b");
    private static final java.util.regex.Pattern COLOR_MODULATOR_PATTERN =
            java.util.regex.Pattern.compile("\\bColorModulator\\b");
    private static final java.util.regex.Pattern BAKED_LIGHT_VS_PATTERN =
            java.util.regex.Pattern.compile("\\b(minecraft_mix_light|minecraft_mix_light_separate|minecraft_sample_lightmap|Sampler2)\\b");
    private static final java.util.regex.Pattern ENTITY_SAMPLER0_CALL_PATTERN =
            java.util.regex.Pattern.compile("\\btexture\\s*\\(\\s*Sampler0\\s*,\\s*texCoord0\\s*\\)");

    private static final Set<String> MRT_LINES_SEGMENTS = Set.of(
            "lines",
            "rendertype_lines"
    );

    private static final Set<String> MRT_EXCLUDED_SEGMENTS = Set.of(
            "gui",
            "gui_invert",
            "gui_nausea_overlay",
            "gui_opaque_textured_background",
            "gui_text",
            "gui_text_highlight",
            "gui_text_intensity",
            "gui_textured",
            "gui_textured_premultiplied_alpha",
            "animate_sprite",
            "animate_sprite_blit",
            "animate_sprite_interpolate",
            "blit_screen",
            "tracy_blit",
            "entity_outline_blit",
            "lightmap",
            "panorama",
            "sky",
            "end_sky",
            "stars",
            "celestial",
            "sunrise_sunset",
            "sunrise",
            "sunset",
            "sun",
            "moon",
            "clouds",
            "flat_clouds",
            "rendertype_clouds",
            "water_mask",
            "rendertype_water_mask",
            "outline_cull",
            "outline_no_cull",
            "secondary_block_outline",
            "rendertype_outline",
            "world_border",
            "rendertype_world_border"
    );

    private static final Set<String> MRT_ENTITY_SHADOW_SEGMENTS = Set.of(
            "entity_shadow",
            "rendertype_entity_shadow"
    );

    private static final Set<String> MRT_PARTICLE_SEGMENTS = Set.of(
            "particle",
            "opaque_particle",
            "translucent_particle"
    );

    private static final Set<String> MRT_ENTITY_SEGMENTS = Set.of(
            "entity",
            "entity_solid",
            "entity_solid_offset_forward",
            "entity_solid_z_offset_forward",
            "entity_cutout",
            "entity_cutout_no_cull",
            "entity_cutout_no_cull_z_offset",
            "entity_smooth_cutout",
            "entity_no_outline",
            "entity_translucent",
            "entity_translucent_emissive",
            "entity_decal",
            "armor_cutout_no_cull",
            "armor_decal_cutout_no_cull",
            "armor_translucent",
            "breeze_wind",
            "energy_swirl",
            "eyes",
            "item_entity_translucent_cull",
            "rendertype_entity_decal",
            "rendertype_item_entity_translucent_cull",
            "rendertype_entity_alpha",
            "rendertype_leash",
            "leash"
    );

    private static final Set<String> MRT_FULL_EMISSIVE_SEGMENTS = Set.of(
            "end_portal",
            "rendertype_end_portal",
            "end_gateway",
            "beacon_beam_opaque",
            "beacon_beam_translucent",
            "rendertype_beacon_beam",
            "lightning",
            "rendertype_lightning"
    );

    private static final Set<String> MRT_ARMOR_SEGMENTS = Set.of(
            "armor_cutout_no_cull",
            "armor_decal_cutout_no_cull",
            "armor_translucent",
            "armor_entity_glint"
    );

    private static final Set<String> FWD_GLINT_SEGMENTS = Set.of(
            "glint",
            "armor_entity_glint",
            "entity_glint",
            "glint_translucent"
    );

    private static final Set<String> FWD_EYES_SEGMENTS = Set.of(
            "eyes",
            "rendertype_eyes"
    );

    private static final Set<String> FWD_OVERLAY_SEGMENTS = Set.of(
            "eyes",
            "rendertype_eyes",
            "entity_translucent_emissive",
            "energy_swirl",
            "breeze_wind",
            "armor_translucent",
            "entity_no_outline"
    );

    private static final Set<String> FWD_TEXT_SEGMENTS = Set.of(
            "text",
            "text_background",
            "text_intensity",
            "text_polygon_offset",
            "text_see_through",
            "text_background_see_through",
            "text_intensity_see_through",
            "rendertype_text",
            "rendertype_text_background",
            "rendertype_text_intensity",
            "rendertype_text_see_through",
            "rendertype_text_background_see_through",
            "rendertype_text_intensity_see_through"
    );

    private static final Set<String> FWD_ITEM_ENTITY_SEGMENTS = Set.of(
            "item_entity_translucent_cull",
            "rendertype_item_entity_translucent_cull"
    );

    private static final Set<String> FWD_DEFER_EXCLUDED_SEGMENTS = Set.of(
            "entity_shadow",
            "rendertype_entity_shadow",
            "weather_depth_write",
            "weather_no_depth_write",
            "weather",
            "debug_points",
            "debug_filled_box",
            "debug_quads",
            "debug_triangle_fan",
            "wireframe"
    );

    public static final int HYBRID_ENTITY_CAM_UBO_BYTES =
            3 * 64 // InvCurrMVP, CurrUnjitteredVP, PrevUnjitteredVP
                    + 3 * 16 // HybridCamDelta4, HybridRenderSize4, HybridMovingEntityMeta
                    + 96 * 16 // HybridMovingEntities[96]
                    + ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES // HybridPartPrevMats[576]
                    + ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 16 // HybridPartSelfLit[3]
                    + ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 16 // HybridPartMetallic[3]
                    + 7 * 16; // HybridForwardSunDir/SunCol/SkyAmb/DynPos/DynCol/BlockCol/BlockPos

    private static final String HYBRID_ENTITY_CAM_UBO = """
            layout(std140) uniform HybridEntityCam {
                mat4 InvCurrMVP;
                mat4 CurrUnjitteredVP;
                mat4 PrevUnjitteredVP;
                vec4 HybridCamDelta4;
                vec4 HybridRenderSize4;
                vec4 HybridMovingEntityMeta;
                vec4 HybridMovingEntities[96];
                vec4 HybridPartPrevMats[576];
                vec4 HybridPartSelfLit[3];
                vec4 HybridPartMetallic[3];
                vec4 HybridForwardSunDir;
                vec4 HybridForwardSunCol;
                vec4 HybridForwardSkyAmb;
                vec4 HybridForwardDynPos;
                vec4 HybridForwardDynCol;
                vec4 HybridForwardBlockCol;
                vec4 HybridForwardBlockPos;
            };
            """;

    /**
     * Returns {@code true} for enchantment glint pipelines ({@code core/glint},
     * {@code BlendFunction.GLINT}).
     */
    public static boolean isHybridGlintPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        return hasAnySegment(pipePath, FWD_GLINT_SEGMENTS)
                || hasAnySegment(fragPath, FWD_GLINT_SEGMENTS);
    }

    /**
     * Returns {@code true} for world-pass entity/armor glint {@code RenderType} names whose base
     * geometry wrote {@code gDepth} with {@code HYBRID_ENTITY_DEPTH_BIAS} ({@code -1.0, -8.0}),
     * as opposed to item glints ({@code glint}, {@code glint_translucent}) whose base
     * {@code ITEM_ENTITY_TRANSLUCENT_CULL} mesh writes unbiased {@code gDepth} ({@code 0.0, 0.0}).
     */
    public static boolean isHybridEntityGlintRenderType(@Nullable String renderTypeName) {
        return "armor_entity_glint".equals(renderTypeName)
                || "entity_glint".equals(renderTypeName);
    }

    /**
     * Returns {@code true} for LEQUAL coplanar blended/emissive entity overlay pipelines replayed in
     * {@code ForwardEntityPassManager} onto {@code gDepth} (such as {@code EYES},
     * {@code ENTITY_TRANSLUCENT_EMISSIVE}, {@code ENERGY_SWIRL}, {@code ARMOR_TRANSLUCENT},
     * {@code BREEZE_WIND}) that need negative depth bias to clear the biased opaque body.
     */
    public static boolean isHybridForwardOverlayPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null || renderPipeline.getBlendFunction().isEmpty()) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        return hasAnySegment(pipePath, FWD_OVERLAY_SEGMENTS)
                || hasAnySegment(fragPath, FWD_OVERLAY_SEGMENTS);
    }

    private static final ConcurrentHashMap<RenderPipeline, Boolean> DEFER_TO_FORWARD_CACHE = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<RenderPipeline, Boolean> ENTITY_PIXEL_ART_CACHE = new ConcurrentHashMap<>();

    /**
     * Returns {@code true} if a blended world-pass pipeline should be deferred into
     * {@code ForwardEntityPassManager} and replayed onto linear HDR {@code hdrColor}
     * after {@code TranslucentPassManager} (solving MRT blended {@code writeExtraMrt=false} dropout).
     */
    public static boolean shouldDeferToForwardPass(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        Boolean cached = DEFER_TO_FORWARD_CACHE.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = computeShouldDeferToForwardPass(renderPipeline);
        DEFER_TO_FORWARD_CACHE.putIfAbsent(renderPipeline, result);
        return result;
    }

    private static boolean computeShouldDeferToForwardPass(RenderPipeline renderPipeline) {
        if (renderPipeline.getBlendFunction().isEmpty()) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        if (hasAnySegment(pipePath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(pipePath, FWD_DEFER_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, FWD_DEFER_EXCLUDED_SEGMENTS)) {
            return false;
        }
        return true;
    }

    private static boolean hasAnySegment(String path, Set<String> segments) {
        String lower = path.toLowerCase(Locale.ROOT);
        for (String seg : lower.split("/")) {
            if (!seg.isEmpty() && segments.contains(seg)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Returns {@code true} for entity pipelines rendered through the hybrid MRT pass that sample
     * {@code Sampler0} with pixel-art anti-aliasing ({@code _hybridSampleEntityTex}), matching
     * {@code terrain_gbuffer.fsh}'s {@code sampleNearestUV} so FSR 3 / DLSS can super-resolve
     * entity textures cleanly at half render scale instead of seeing NEAREST stair-stepping.
     */
    public static boolean isHybridEntityPixelArtPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        Boolean cached = ENTITY_PIXEL_ART_CACHE.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = computeIsHybridEntityPixelArtPipeline(renderPipeline);
        ENTITY_PIXEL_ART_CACHE.putIfAbsent(renderPipeline, result);
        return result;
    }

    private static boolean computeIsHybridEntityPixelArtPipeline(RenderPipeline renderPipeline) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        if (hasAnySegment(pipePath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS)) {
            return false;
        }
        return hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS);
    }

    /**
     * Returns {@code true} for opaque depth-writing entity pipelines (such as {@code entity_solid},
     * {@code entity_cutout}, {@code entity_cutout_no_cull}, and armor cutout passes) that benefit from
     * a tiny negative depth bias during the hybrid MRT pass to prevent coplanar Z-fighting against
     * terrain block faces (e.g. flat mob feet sitting ~1 mm above grass/stone under half-res jitter).
     */
    public static boolean isHybridOpaqueEntityPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null
                || renderPipeline.getBlendFunction().isPresent()
                || !renderPipeline.isWriteDepth()) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        if (hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS)) {
            return false;
        }
        return hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS);
    }

    private static boolean[] computeCommentMask(String src) {
        int len = src.length();
        boolean[] masked = new boolean[len];
        boolean inLine = false;
        boolean inBlock = false;
        for (int i = 0; i < len; i++) {
            char c = src.charAt(i);
            char next = (i + 1 < len) ? src.charAt(i + 1) : '\0';
            if (inLine) {
                masked[i] = true;
                if (c == '\n') {
                    inLine = false;
                }
            } else if (inBlock) {
                masked[i] = true;
                if (c == '*' && next == '/') {
                    masked[i + 1] = true;
                    i++;
                    inBlock = false;
                }
            } else if (c == '/' && next == '/') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inLine = true;
            } else if (c == '/' && next == '*') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inBlock = true;
            }
        }
        return masked;
    }

    private static int[] findUncommented(String src, java.util.regex.Pattern pattern) {
        boolean[] masked = computeCommentMask(src);
        var m = pattern.matcher(src);
        while (m.find()) {
            if (!masked[m.start()]) {
                return new int[]{m.start(), m.end()};
            }
        }
        return null;
    }

    private static boolean hasUncommented(String src, java.util.regex.Pattern pattern) {
        return findUncommented(src, pattern) != null;
    }

    private static String replaceUncommentedAll(String src, java.util.regex.Pattern pattern, String replacement) {
        boolean[] masked = computeCommentMask(src);
        var m = pattern.matcher(src);
        StringBuilder out = null;
        int lastEnd = 0;
        while (m.find()) {
            if (masked[m.start()]) {
                continue;
            }
            if (out == null) {
                out = new StringBuilder(src.length() + replacement.length());
            }
            out.append(src, lastEnd, m.start()).append(replacement);
            lastEnd = m.end();
        }
        if (out == null) {
            return src;
        }
        return out.append(src, lastEnd, src.length()).toString();
    }

    private static boolean shouldWrapMrt(RenderPipeline renderPipeline, Identifier fragId, String fshSrc) {
        if (!DeviceManager.hybridSupported
                || !hasUncommented(fshSrc, OUT_FRAG_COLOR_PATTERN)
                || !hasUncommented(fshSrc, VOID_MAIN_PATTERN)) {
            return false;
        }
        return !hasAnySegment(renderPipeline.getLocation().getPath(), MRT_EXCLUDED_SEGMENTS)
                && !hasAnySegment(fragId.getPath(), MRT_EXCLUDED_SEGMENTS);
    }

    private static String insertAfterVersion(String src, String insertion, boolean bumpTo450) {
        var m = VERSION_LINE_PATTERN.matcher(src);
        if (!m.find()) {
            return insertion + "\n" + src;
        }
        int lineEnd = m.end();
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\r') {
            lineEnd++;
        }
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\n') {
            lineEnd++;
        }
        String versionLine = src.substring(0, lineEnd);
        if (bumpTo450) {
            int ver = Integer.parseInt(m.group(1));
            if (ver < 450) {
                String trailing = m.group(2);
                int commentIdx = trailing.indexOf("//");
                String suffix = commentIdx >= 0 ? " " + trailing.substring(commentIdx) : "";
                versionLine = src.substring(0, m.start()) + "#version 450" + suffix + "\n";
            }
        }
        return versionLine + insertion + src.substring(lineEnd);
    }

    private static String injectHybridVertexOutputs(
            String vshSrc,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean hasRawColor,
            boolean hasCamRelPos
    ) {
        String patched = vshSrc;
        if (hasVertexNormal) {
            int[] normSpan = findUncommented(patched, IN_NORMAL_PATTERN);
            if (normSpan != null) {
                String head = patched.substring(0, normSpan[0]) + "in vec4 Normal;";
                String tail = replaceUncommentedAll(patched.substring(normSpan[1]), NORMAL_IDENT_PATTERN, "(Normal.xyz)");
                patched = head + tail;
            } else {
                hasVertexNormal = false;
            }
        }

        StringBuilder outs = new StringBuilder();
        StringBuilder assigns = new StringBuilder();
        if (hasUv2SkyLight && !patched.contains("_hybridSkyLight")) {
            outs.append("out float _hybridSkyLight;\n");
            outs.append("out float _hybridBlockLight;\n");
            assigns.append("    _hybridSkyLight = clamp(float(UV2.y) * (1.0 / 240.0), 0.0, 1.0);\n");
            assigns.append("    _hybridBlockLight = clamp(float(UV2.x) * (1.0 / 240.0), 0.0, 1.0);\n");
        }
        if (hasVertexNormal && !patched.contains("_hybridWorldNormal")) {
            outs.append("out vec3 _hybridWorldNormal;\n");
            outs.append("flat out uint _hybridPartSlot;\n");
            assigns.append("    vec3 _hNorm3 = Normal.xyz;\n");
            assigns.append("    float _hNormLen = length(_hNorm3);\n");
            assigns.append("    _hybridWorldNormal = (_hNormLen > 1e-5) ? (_hNorm3 / _hNormLen) : vec3(0.0);\n");
            assigns.append("    int _hRawTag = int(round(Normal.w * 127.0));\n");
            assigns.append("    _hybridPartSlot = (_hRawTag >= 0) ? uint(_hRawTag) : uint(_hRawTag + 255);\n");
        }
        if (hasRawColor && !patched.contains("_hybridRawColor")) {
            outs.append("out vec4 _hybridRawColor;\n");
            assigns.append("    _hybridRawColor = Color;\n");
        }
        if (hasCamRelPos && !patched.contains("_hybridCamRelPos")) {
            outs.append("out vec3 _hybridCamRelPos;\n");
            assigns.append("    _hybridCamRelPos = Position;\n");
        }
        if (outs.isEmpty()) {
            return vshSrc;
        }

        String withOut = insertAfterVersion(patched, outs.toString(), false);
        int[] mainSpan = findUncommented(withOut, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return vshSrc;
        }
        String renamed = withOut.substring(0, mainSpan[0])
                + "void _hybrid_orig_vs_main() {"
                + withOut.substring(mainSpan[1]);
        return renamed + "\nvoid main() {\n"
                + assigns
                + "    _hybrid_orig_vs_main();\n"
                + "}\n";
    }

    private static String injectHybridCamKeepAlive(String fshSrc) {
        String withUbo = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO, false);
        int[] mainSpan = findUncommented(withUbo, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return fshSrc;
        }
        String renamed = withUbo.substring(0, mainSpan[0])
                + "void _orig_main() {"
                + withUbo.substring(mainSpan[1]);
        return renamed + """

                void main() {
                    _orig_main();
                    if (HybridRenderSize4.x < -1.0) {
                        fragColor.r += HybridCamDelta4.x + HybridMovingEntityMeta.x + HybridMovingEntities[0].x
                                + HybridPartPrevMats[0].x + HybridPartSelfLit[0].x + HybridPartMetallic[0].x
                                + HybridForwardSunDir.x + HybridForwardSunCol.x + HybridForwardSkyAmb.x
                                + HybridForwardDynPos.x + HybridForwardDynCol.x
                                + HybridForwardBlockCol.x + HybridForwardBlockPos.x;
                    }
                }
                """;
    }

    private static String buildMrtFragmentShader(
            RenderPipeline renderPipeline,
            Identifier fragId,
            String fshSrc,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean stripBakedVertexLighting,
            boolean hasCamRelPos
    ) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        boolean isEntityShadow = hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS);
        boolean hasLightMap = hasUncommented(fshSrc, IN_LIGHTMAP_COLOR_PATTERN);
        boolean hasOverlayColor = hasUncommented(fshSrc, IN_OVERLAY_COLOR_PATTERN);
        boolean isFullEmissive = hasAnySegment(pipePath, MRT_FULL_EMISSIVE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_FULL_EMISSIVE_SEGMENTS);
        boolean isParticle = hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS);
        boolean isEntity = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS) || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS));
        boolean isArmor = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, MRT_ARMOR_SEGMENTS) || hasAnySegment(fragPath, MRT_ARMOR_SEGMENTS));
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        if (hasUv2SkyLight) {
            defines.append("#define HYBRID_HAS_UV2_SKYLIGHT 1\n");
            defines.append("in float _hybridSkyLight;\n");
            defines.append("in float _hybridBlockLight;\n");
        }
        if (hasVertexNormal) {
            defines.append("#define HYBRID_HAS_VERTEX_NORMAL 1\n");
            defines.append("in vec3 _hybridWorldNormal;\n");
            defines.append("flat in uint _hybridPartSlot;\n");
        }
        if (stripBakedVertexLighting) {
            defines.append("#define HYBRID_HAS_RAW_COLOR 1\n");
            defines.append("in vec4 _hybridRawColor;\n");
        }
        if (hasCamRelPos) {
            defines.append("#define HYBRID_HAS_CAMREL_POS 1\n");
            defines.append("in vec3 _hybridCamRelPos;\n");
        }
        if (hasOverlayColor) {
            defines.append("#define HYBRID_HAS_OVERLAY_COLOR 1\n");
        }
        if (hasLightMap) {
            defines.append("#define HYBRID_HAS_LIGHTMAP 1\n");
        }
        if (isFullEmissive) {
            defines.append("#define HYBRID_FULL_EMISSIVE 1\n");
        }
        if (isParticle) {
            defines.append("#define HYBRID_IS_PARTICLE 1\n");
        }
        if (isEntity) {
            defines.append("#define HYBRID_IS_ENTITY 1\n");
        }
        if (isArmor) {
            defines.append("#define HYBRID_IS_ARMOR 1\n");
        }
        if (forceOpaqueAlpha) {
            defines.append("#define HYBRID_OPAQUE_ALPHA 1\n");
        }
        if (isEntityShadow) {
            defines.append("#define HYBRID_DISCARD_SHADOW 1\n");
        }

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        int[] fragOutSpan = findUncommented(src, OUT_FRAG_COLOR_PATTERN);
        if (fragOutSpan != null) {
            src = src.substring(0, fragOutSpan[0]) + """
                    vec4 fragColor;
                    layout(location = 0) out vec4 _mrtAlbedo;
                    layout(location = 1) out vec4 _mrtNormalMat;
                    layout(location = 2) out vec2 _mrtMotion;
                    layout(location = 3) out vec4 _mrtEmissive;
                    """ + src.substring(fragOutSpan[1]);
        }
        src = replaceUncommentedAll(src, MUL_LIGHTMAP_PATTERN, "/* hybrid: unlit */");

        int[] mainSpan = findUncommented(src, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return src;
        }
        StringBuilder preMainMacros = new StringBuilder();
        preMainMacros.append("#define apply_fog(inC, sd, cd, es, ee, rs, re, fc) ((fc.a < -10.0) ? vec4(sd + cd + es + ee + rs + re) : (inC))\n");
        if (stripBakedVertexLighting) {
            preMainMacros.append("#define vertexColor _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorFront _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorBack _hybridRawColor\n");
        }
        String mainBody = src.substring(mainSpan[1]);
        boolean applyEntityPixelArtAa = isEntity
                && !isEntityShadow
                && !isParticle
                && hasUncommented(mainBody, ENTITY_SAMPLER0_CALL_PATTERN);
        if (applyEntityPixelArtAa) {
            preMainMacros.append("""
                    vec4 _hybridSampleEntityTex(sampler2D _s, vec2 _uv) {
                        vec2 _texSize = vec2(max(textureSize(_s, 0), ivec2(1)));
                        vec2 _pixelSize = 1.0 / _texSize;
                        vec2 _du = dFdx(_uv);
                        vec2 _dv = dFdy(_uv);
                        vec2 _foot = max(sqrt(_du * _du + _dv * _dv), vec2(1e-6));
                        vec2 _tc = _uv * _texSize;
                        vec2 _center = round(_tc) - 0.5;
                        vec2 _off = clamp(((_tc - _center) - 0.5) * _pixelSize / _foot + 0.5, 0.0, 1.0);
                        vec2 _snappedUV = (_center + _off) * _pixelSize;
                        vec4 _lin = textureGrad(_s, _snappedUV, _du, _dv);
                    #if defined(ALPHA_CUTOUT) && defined(HYBRID_OPAQUE_ALPHA)
                        if (_lin.a < 0.99) {
                            ivec2 _tsI = max(textureSize(_s, 0), ivec2(1));
                            vec2 _uvPt = (any(lessThan(_uv, vec2(0.0))) || any(greaterThan(_uv, vec2(1.0)))) ? fract(_uv) : _uv;
                            ivec2 _pt = clamp(ivec2(floor(_uvPt * vec2(_tsI))), ivec2(0), _tsI - ivec2(1));
                            return texelFetch(_s, _pt, 0);
                        }
                    #endif
                        return _lin;
                    }
                    """);
            mainBody = replaceUncommentedAll(mainBody, ENTITY_SAMPLER0_CALL_PATTERN, "_hybridSampleEntityTex(Sampler0, texCoord0)");
        }
        src = src.substring(0, mainSpan[0]) + preMainMacros + "void _orig_main() {" + mainBody;

        String postMainUndefs = stripBakedVertexLighting
                ? "\n#undef vertexColor\n#undef vertexPerFaceColorFront\n#undef vertexPerFaceColorBack\n"
                : "\n";

        return src + postMainUndefs + """
                void main() {
                #ifdef HYBRID_DISCARD_SHADOW
                    // Dynamically-uniform early discard before _orig_main() skips blob-shadow texture/fog work
                    // while keeping _orig_main() and MRT outputs statically reachable for SPIR-V reflection.
                    if (HybridRenderSize4.x >= -1.0) {
                        discard;
                    }
                    fragColor = vec4(0.0);
                    _orig_main();
                    _mrtAlbedo = fragColor;
                    _mrtNormalMat = vec4(0.0);
                    _mrtMotion = vec2(0.0);
                    _mrtEmissive = vec4(0.0);
                #else
                    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
                #ifdef HYBRID_HAS_CAMREL_POS
                    vec3 _camRel = _hybridCamRelPos;
                #else
                    vec4 _clip = vec4(_uv.x * 2.0 - 1.0, 1.0 - _uv.y * 2.0, gl_FragCoord.z, 1.0);
                    vec4 _worldH = InvCurrMVP * _clip;
                    float _wSafe = abs(_worldH.w) > 1e-6 ? _worldH.w : 1e-6;
                    vec3 _camRel = _worldH.xyz / _wSafe;
                #endif
                    vec3 _dpdx = dFdx(_camRel);
                    vec3 _dpdy = dFdy(_camRel);
                    fragColor = vec4(0.0);
                    _orig_main();
                    vec3 _N;
                #ifdef HYBRID_HAS_VERTEX_NORMAL
                    float _vnLen = length(_hybridWorldNormal);
                    if (_vnLen > 1e-4) {
                        _N = _hybridWorldNormal / _vnLen;
                        if (!gl_FrontFacing) {
                            _N = -_N;
                        }
                    } else {
                        vec3 _dN = cross(_dpdx, _dpdy);
                        float _dnLen = length(_dN);
                        _N = _dnLen > 1e-10 ? (_dN / _dnLen) : vec3(0.0, 1.0, 0.0);
                        float _camLen = length(_camRel);
                        if (_camLen > 1e-6 && dot(_N, -_camRel / _camLen) < 0.0) {
                            _N = -_N;
                        }
                    }
                #else
                    _N = cross(_dpdx, _dpdy);
                    float _nLen = length(_N);
                    _N = _nLen > 1e-10 ? (_N / _nLen) : vec3(0.0, 1.0, 0.0);
                    float _camLen = length(_camRel);
                    if (_camLen > 1e-6) {
                        vec3 _V = -_camRel / _camLen;
                        if (dot(_N, _V) < 0.0) {
                            _N = -_N;
                        }
                    }
                #endif

                    uint _partSlot = 0u;
                #ifdef HYBRID_HAS_VERTEX_NORMAL
                    _partSlot = _hybridPartSlot;
                #endif
                    bool _isStaticBE = (_partSlot == 254u);
                    bool _hasPartMat = (_partSlot >= 1u && _partSlot <= 192u);
                    bool _isSelfLit = false;
                    bool _isMetallic = false;

                    vec3 _prevPos;
                    if (_hasPartMat) {
                        uint _mBase = (_partSlot - 1u) * 3u;
                        vec4 _p4 = vec4(_camRel, 1.0);
                        _prevPos = vec3(
                            dot(HybridPartPrevMats[_mBase], _p4),
                            dot(HybridPartPrevMats[_mBase + 1u], _p4),
                            dot(HybridPartPrevMats[_mBase + 2u], _p4)
                        );
                        uint _sBit = _partSlot - 1u;
                        uint _sWord = uint(HybridPartSelfLit[_sBit >> 6u][(_sBit >> 4u) & 3u] + 0.5);
                        _isSelfLit = ((_sWord & (1u << (_sBit & 15u))) != 0u);
                        uint _mWord = uint(HybridPartMetallic[_sBit >> 6u][(_sBit >> 4u) & 3u] + 0.5);
                        _isMetallic = ((_mWord & (1u << (_sBit & 15u))) != 0u);
                    } else {
                        vec3 _entityDelta = vec3(0.0);
                        vec3 _rotRel = _camRel;
                    #ifdef HYBRID_IS_ENTITY
                        if (!_isStaticBE) {
                            int _entCnt = int(HybridMovingEntityMeta.x + 0.5);
                            if (_entCnt > 0) {
                                int _lim = min(_entCnt, 32);
                                for (int _ei = 0; _ei < _lim; ++_ei) {
                                    vec4 _emin4 = HybridMovingEntities[_ei * 3];
                                    vec4 _emax4 = HybridMovingEntities[_ei * 3 + 1];
                                    if (all(greaterThanEqual(_camRel, _emin4.xyz)) && all(lessThanEqual(_camRel, _emax4.xyz))) {
                                        _entityDelta = HybridMovingEntities[_ei * 3 + 2].xyz;
                                        float _dYaw = _emin4.w;
                                        if (abs(_dYaw) > 1e-4) {
                                            vec2 _cXZ = 0.5 * (_emin4.xz + _emax4.xz);
                                            vec2 _rXZ = _camRel.xz - _cXZ;
                                            float _c = cos(_dYaw);
                                            float _s = sin(_dYaw);
                                            _rotRel.x = _cXZ.x + _rXZ.x * _c + _rXZ.y * _s;
                                            _rotRel.z = _cXZ.y - _rXZ.x * _s + _rXZ.y * _c;
                                        }
                                        if (_emax4.w > 0.5) {
                                            _isSelfLit = true;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    #endif
                        _prevPos = _rotRel - _entityDelta + HybridCamDelta4.xyz;
                    }

                    vec2 _currUV = _uv + HybridRenderSize4.zw;
                #ifdef HYBRID_HAS_CAMREL_POS
                    vec4 _currClip = CurrUnjitteredVP * vec4(_camRel, 1.0);
                    if (_currClip.w > 1e-5) {
                        _currUV = vec2(_currClip.x, -_currClip.y) / _currClip.w * 0.5 + 0.5;
                    }
                #endif

                    vec4 _prevClip = PrevUnjitteredVP * vec4(_prevPos, 1.0);
                    vec2 _motion;
                    if (_prevClip.w > 1e-5) {
                        vec2 _prevUV = vec2(_prevClip.x, -_prevClip.y) / _prevClip.w * 0.5 + 0.5;
                        _motion = clamp(_currUV - _prevUV, vec2(-16.0), vec2(16.0));
                    } else {
                        _motion = vec2(2.0, 2.0);
                    }

                #ifdef HYBRID_IS_ARMOR
                #ifdef HYBRID_HAS_RAW_COLOR
                    vec3 _armTint = _hybridRawColor.rgb;
                #else
                    vec3 _armTint = vec3(1.0);
                #endif
                    if (min(_armTint.r, min(_armTint.g, _armTint.b)) >= 0.92) {
                        _isMetallic = true;
                    }
                #endif

                    uint _matId = 1u;
                #ifdef HYBRID_IS_PARTICLE
                    _matId = 0u;
                #elif defined(HYBRID_IS_ENTITY)
                    _matId = _isStaticBE ? 1u : (_isMetallic ? 9u : 8u);
                #endif
                    float _skyLight = 1.0;
                    vec3 _emit = vec3(0.0);
                    float _emitA = 0.0;

                #ifdef HYBRID_HAS_UV2_SKYLIGHT
                    _skyLight = clamp(_hybridSkyLight, 0.0, 1.0);
                #elif defined(HYBRID_HAS_LIGHTMAP)
                    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
                #endif

                #ifdef EMISSIVE
                    if (dot(fragColor.rgb, vec3(1.0)) < 0.02 && fragColor.a < 0.05) {
                        discard;
                    }
                #ifndef HYBRID_IS_ENTITY
                    _matId = 4u;
                #endif
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.5;
                    _emitA = 1.0;
                #elif defined(HYBRID_FULL_EMISSIVE)
                #ifndef HYBRID_IS_ENTITY
                    _matId = 4u;
                #endif
                    _emit = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2)) * 2.2;
                    _emitA = 1.0;
                #endif

                #ifdef HYBRID_IS_ENTITY
                    if (_isSelfLit) {
                    #ifdef HYBRID_HAS_UV2_SKYLIGHT
                        float _selfLitW = max(smoothstep(0.60, 0.96, _hybridBlockLight), 0.65);
                    #else
                        float _selfLitW = 0.85;
                    #endif
                        vec3 _selfAlbLin = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2));
                        float _selfLum = dot(_selfAlbLin, vec3(0.2126, 0.7152, 0.0722));
                        float _selfForm = mix(0.76, 1.08, _N.y * 0.5 + 0.5);
                        float _speckleBoost = mix(0.62, 1.45, smoothstep(0.18, 0.75, _selfLum));
                        vec3 _selfEmit = _selfAlbLin * (1.35 * _selfLitW * _selfForm * _speckleBoost);
                        _emit = max(_emit, _selfEmit);
                        _emitA = max(_emitA, 0.85 * _selfLitW);
                    }
                #endif

                #if defined(HYBRID_HAS_OVERLAY_COLOR) && !defined(NO_OVERLAY)
                    if (overlayColor.a < 0.99) {
                        float _ovStr = clamp(1.0 - overlayColor.a, 0.0, 1.0);
                        vec3 _ovEmit = pow(max(overlayColor.rgb, vec3(0.0)), vec3(2.2)) * (_ovStr * 1.4);
                        _emit = max(_emit, _ovEmit);
                        _emitA = max(_emitA, _ovStr * 0.75);
                    }
                #endif

                    float _outAlpha = fragColor.a;
                #ifdef HYBRID_OPAQUE_ALPHA
                    _outAlpha = 1.0;
                #endif

                    _mrtAlbedo = vec4(fragColor.rgb, _outAlpha);
                    _mrtNormalMat = vec4(_N, float(_matId) + floor(_skyLight * 15.0 + 0.5) * (1.0 / 16.0));
                    _mrtMotion = _motion;
                    _mrtEmissive = vec4(_emit, _emitA);
                #endif
                }
                """;
    }

    /**
     * Builds the companion linear-HDR forward fragment shader ({@code targetSignature == 3}) used by
     * {@code ForwardEntityPassManager} (blended/emissive entities, eyes, glint, lightning, sign text,
     * translucent particles) and the native-resolution HDR first-person hand pass ({@code upscaledHdr}).
     */
    private static String buildForwardHdrFragmentShader(
            RenderPipeline renderPipeline,
            Identifier fragId,
            String fshSrc,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean stripBakedVertexLighting,
            boolean hasCamRelPos
    ) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        boolean isEntityShadow = hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS);
        boolean hasLightMap = hasUncommented(fshSrc, IN_LIGHTMAP_COLOR_PATTERN);
        boolean hasOverlayColor = hasUncommented(fshSrc, IN_OVERLAY_COLOR_PATTERN);
        boolean isFullEmissive = hasAnySegment(pipePath, MRT_FULL_EMISSIVE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_FULL_EMISSIVE_SEGMENTS);
        boolean isEyes = hasAnySegment(pipePath, FWD_EYES_SEGMENTS)
                || hasAnySegment(fragPath, FWD_EYES_SEGMENTS);
        boolean isGlint = hasAnySegment(pipePath, FWD_GLINT_SEGMENTS)
                || hasAnySegment(fragPath, FWD_GLINT_SEGMENTS);
        boolean isText = hasAnySegment(pipePath, FWD_TEXT_SEGMENTS)
                || hasAnySegment(fragPath, FWD_TEXT_SEGMENTS);
        boolean isLines = hasAnySegment(pipePath, MRT_LINES_SEGMENTS)
                || hasAnySegment(fragPath, MRT_LINES_SEGMENTS);
        boolean isParticle = hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS);
        boolean isArmor = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, MRT_ARMOR_SEGMENTS) || hasAnySegment(fragPath, MRT_ARMOR_SEGMENTS));
        boolean isItemEntity = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, FWD_ITEM_ENTITY_SEGMENTS) || hasAnySegment(fragPath, FWD_ITEM_ENTITY_SEGMENTS));
        boolean isEntity = !isParticle && !isEntityShadow
                && (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS) || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS));
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        if (hasUv2SkyLight) {
            defines.append("#define HYBRID_HAS_UV2_SKYLIGHT 1\n");
            defines.append("in float _hybridSkyLight;\n");
            defines.append("in float _hybridBlockLight;\n");
        }
        if (hasVertexNormal) {
            defines.append("#define HYBRID_HAS_VERTEX_NORMAL 1\n");
            defines.append("in vec3 _hybridWorldNormal;\n");
            defines.append("flat in uint _hybridPartSlot;\n");
        }
        if (stripBakedVertexLighting) {
            defines.append("#define HYBRID_HAS_RAW_COLOR 1\n");
            defines.append("in vec4 _hybridRawColor;\n");
        }
        if (hasCamRelPos) {
            defines.append("#define HYBRID_HAS_CAMREL_POS 1\n");
            defines.append("in vec3 _hybridCamRelPos;\n");
        }
        if (hasOverlayColor) {
            defines.append("#define HYBRID_HAS_OVERLAY_COLOR 1\n");
        }
        if (hasLightMap) {
            defines.append("#define HYBRID_HAS_LIGHTMAP 1\n");
        }
        if (isFullEmissive) {
            defines.append("#define HYBRID_FULL_EMISSIVE 1\n");
        }
        if (isEyes) {
            defines.append("#define HYBRID_IS_EYES 1\n");
        }
        if (isGlint) {
            defines.append("#define HYBRID_IS_GLINT 1\n");
        }
        if (isText) {
            defines.append("#define HYBRID_IS_TEXT 1\n");
        }
        if (isLines) {
            defines.append("#define HYBRID_IS_LINES 1\n");
        }
        if (isParticle) {
            defines.append("#define HYBRID_IS_PARTICLE 1\n");
        }
        if (isArmor) {
            defines.append("#define HYBRID_IS_ARMOR 1\n");
        }
        if (isItemEntity) {
            defines.append("#define HYBRID_IS_ITEM_ENTITY 1\n");
        }
        if (isEntity) {
            defines.append("#define HYBRID_IS_ENTITY 1\n");
        }
        if (forceOpaqueAlpha) {
            defines.append("#define HYBRID_OPAQUE_ALPHA 1\n");
        }
        if (isEntityShadow) {
            defines.append("#define HYBRID_DISCARD_SHADOW 1\n");
        }

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        int[] fragOutSpan = findUncommented(src, OUT_FRAG_COLOR_PATTERN);
        if (fragOutSpan != null) {
            src = src.substring(0, fragOutSpan[0]) + """
                    vec4 fragColor;
                    layout(location = 0) out vec4 _fwdHdrColor;
                    """ + src.substring(fragOutSpan[1]);
        }
        src = replaceUncommentedAll(src, MUL_LIGHTMAP_PATTERN, "/* hybrid: unlit */");

        int[] mainSpan = findUncommented(src, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return src;
        }
        StringBuilder preMainMacros = new StringBuilder();
        preMainMacros.append("#define apply_fog(inC, sd, cd, es, ee, rs, re, fc) ((fc.a < -10.0) ? vec4(sd + cd + es + ee + rs + re) : (inC))\n");
        if (stripBakedVertexLighting) {
            preMainMacros.append("#define vertexColor _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorFront _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorBack _hybridRawColor\n");
        }
        String mainBody = src.substring(mainSpan[1]);
        boolean applyEntityPixelArtAa = isEntity
                && !isEntityShadow
                && !isParticle
                && !isGlint
                && hasUncommented(mainBody, ENTITY_SAMPLER0_CALL_PATTERN);
        if (applyEntityPixelArtAa) {
            preMainMacros.append("""
                    vec4 _hybridSampleEntityTex(sampler2D _s, vec2 _uv) {
                        vec2 _texSize = vec2(max(textureSize(_s, 0), ivec2(1)));
                        vec2 _pixelSize = 1.0 / _texSize;
                        vec2 _du = dFdx(_uv);
                        vec2 _dv = dFdy(_uv);
                        vec2 _foot = max(sqrt(_du * _du + _dv * _dv), vec2(1e-6));
                        vec2 _tc = _uv * _texSize;
                        vec2 _center = round(_tc) - 0.5;
                        vec2 _off = clamp(((_tc - _center) - 0.5) * _pixelSize / _foot + 0.5, 0.0, 1.0);
                        vec2 _snappedUV = (_center + _off) * _pixelSize;
                        vec4 _lin = textureGrad(_s, _snappedUV, _du, _dv);
                    #if defined(ALPHA_CUTOUT) && defined(HYBRID_OPAQUE_ALPHA)
                        if (_lin.a < 0.99) {
                            ivec2 _tsI = max(textureSize(_s, 0), ivec2(1));
                            vec2 _uvPt = (any(lessThan(_uv, vec2(0.0))) || any(greaterThan(_uv, vec2(1.0)))) ? fract(_uv) : _uv;
                            ivec2 _pt = clamp(ivec2(floor(_uvPt * vec2(_tsI))), ivec2(0), _tsI - ivec2(1));
                            return texelFetch(_s, _pt, 0);
                        }
                    #endif
                        return _lin;
                    }
                    """);
            mainBody = replaceUncommentedAll(mainBody, ENTITY_SAMPLER0_CALL_PATTERN, "_hybridSampleEntityTex(Sampler0, texCoord0)");
        }
        src = src.substring(0, mainSpan[0]) + preMainMacros + "void _orig_main() {" + mainBody;

        String postMainUndefs = stripBakedVertexLighting
                ? "\n#undef vertexColor\n#undef vertexPerFaceColorFront\n#undef vertexPerFaceColorBack\n"
                : "\n";

        return src + postMainUndefs + """
                vec3 _hybridSanitizeFwdRgb(vec3 _c) {
                    return vec3(
                        (isnan(_c.r) || isinf(_c.r)) ? 0.0 : clamp(_c.r, 0.0, 60000.0),
                        (isnan(_c.g) || isinf(_c.g)) ? 0.0 : clamp(_c.g, 0.0, 60000.0),
                        (isnan(_c.b) || isinf(_c.b)) ? 0.0 : clamp(_c.b, 0.0, 60000.0)
                    );
                }

                float _hybridFwdBurley(float _nv, float _nl, float _lh, float _r) {
                    float _bias = mix(0.0, 0.5, _r);
                    float _fac = mix(1.0, 1.0 / 1.51, _r);
                    float _fd90 = _bias + 2.0 * _lh * _lh * _r;
                    float _cl = clamp(1.0 - _nl, 0.0, 1.0);
                    float _cv = clamp(1.0 - _nv, 0.0, 1.0);
                    float _fl = 1.0 + (_fd90 - 1.0) * (_cl * _cl * _cl * _cl * _cl);
                    float _fv = 1.0 + (_fd90 - 1.0) * (_cv * _cv * _cv * _cv * _cv);
                    return _fl * _fv * _fac;
                }

                float _hybridFwdGgx(vec3 _n, vec3 _v, vec3 _l, float _r) {
                    float _nl = max(dot(_n, _l), 0.0);
                    float _nv = max(dot(_n, _v), 1e-4);
                    if (_nl <= 0.0) return 0.0;
                    vec3 _hr = _v + _l;
                    float _hl = length(_hr);
                    if (_hl <= 1e-5) return 0.0;
                    vec3 _h = _hr / _hl;
                    float _nh = max(dot(_n, _h), 0.0);
                    float _vh = max(dot(_v, _h), 0.0);
                    float _rc = clamp(_r, 0.06, 1.0);
                    float _a = _rc * _rc;
                    float _a2 = _a * _a;
                    float _dn = _nh * _nh * (_a2 - 1.0) + 1.0;
                    float _D = _a2 / max(3.14159265 * _dn * _dn, 1e-5);
                    float _k = ((_rc + 1.0) * (_rc + 1.0)) * 0.125;
                    float _vis = _nl / max(4.0 * (_nv * (1.0 - _k) + _k) * (_nl * (1.0 - _k) + _k), 1e-5);
                    float _c = clamp(1.0 - _vh, 0.0, 1.0);
                    float _F = 0.04 + 0.96 * (_c * _c * _c * _c * _c);
                    return clamp(_D * _vis * _F, 0.0, 6.0);
                }

                void main() {
                #ifdef HYBRID_DISCARD_SHADOW
                    if (HybridRenderSize4.x >= -1.0) {
                        discard;
                    }
                    fragColor = vec4(0.0);
                    _orig_main();
                    _fwdHdrColor = fragColor;
                #else
                #ifdef HYBRID_HAS_CAMREL_POS
                    vec3 _camRel = _hybridCamRelPos;
                #else
                    vec2 _uv = gl_FragCoord.xy / max(HybridRenderSize4.xy, vec2(1.0));
                    vec4 _clip = vec4(_uv.x * 2.0 - 1.0, 1.0 - _uv.y * 2.0, gl_FragCoord.z, 1.0);
                    vec4 _worldH = InvCurrMVP * _clip;
                    float _wSafe = abs(_worldH.w) > 1e-6 ? _worldH.w : 1e-6;
                    vec3 _camRel = _worldH.xyz / _wSafe;
                #endif
                    vec3 _dpdx = dFdx(_camRel);
                    vec3 _dpdy = dFdy(_camRel);
                    fragColor = vec4(0.0);
                    _orig_main();
                    vec3 _albedoLin = pow(max(fragColor.rgb, vec3(0.0)), vec3(2.2));
                    float _outAlpha = fragColor.a;
                #ifdef HYBRID_OPAQUE_ALPHA
                    _outAlpha = 1.0;
                #endif

                    vec3 _hdr = _albedoLin;
                    int _dimMode = int(HybridForwardSkyAmb.w + 0.5);
                    float _skyLight = 1.0;
                    float _blockLight = 0.0;
                #ifdef HYBRID_HAS_UV2_SKYLIGHT
                    _skyLight = clamp(_hybridSkyLight, 0.0, 1.0);
                    _blockLight = clamp(_hybridBlockLight, 0.0, 1.0);
                #elif defined(HYBRID_HAS_LIGHTMAP)
                    _skyLight = clamp((lightMapColor.b - 0.05) / 0.90, 0.0, 1.0);
                    _blockLight = clamp((lightMapColor.r - 0.05) / 0.90, 0.0, 1.0);
                #endif

                #if defined(HYBRID_IS_EYES)
                    if (fragColor.a < 0.05 || dot(fragColor.rgb, vec3(1.0)) < 0.03) {
                        discard;
                    }
                    _hdr = _albedoLin * 4.5;
                    _outAlpha = clamp(max(fragColor.a, max(fragColor.r, max(fragColor.g, fragColor.b))), 0.0, 1.0);
                #elif defined(EMISSIVE)
                    if (fragColor.a < 0.05 || dot(fragColor.rgb, vec3(1.0)) < 0.02) {
                        discard;
                    }
                    _hdr = _albedoLin * 3.2;
                    _outAlpha = max(_outAlpha, clamp(max(fragColor.r, max(fragColor.g, fragColor.b)), 0.0, 1.0));
                #elif defined(HYBRID_FULL_EMISSIVE)
                    _hdr = _albedoLin * 2.4;
                    _outAlpha = max(_outAlpha, clamp(max(fragColor.r, max(fragColor.g, fragColor.b)), 0.0, 1.0));
                #elif defined(HYBRID_IS_GLINT)
                    float _glintMask = max(_albedoLin.r, max(_albedoLin.g, _albedoLin.b));
                    if (_glintMask < 1e-4) {
                        discard;
                    }
                    vec3 _gN = cross(_dpdx, _dpdy);
                    float _gNLen = length(_gN);
                    float _gVLen = length(_camRel);
                    float _gNdotV = 0.5;
                    if (_gNLen > 1e-10 && _gVLen > 1e-4) {
                        _gN /= _gNLen;
                        vec3 _gV = -_camRel / _gVLen;
                        _gNdotV = abs(dot(_gN, _gV));
                    }
                    float _iridPhase = texCoord0.x * 10.0 + texCoord0.y * 8.0 + _gNdotV * 3.14159265;
                    float _shimmer = 0.5 + 0.5 * sin(_iridPhase);
                    float _cyanHint = 0.5 + 0.5 * cos(_iridPhase * 0.73 + 1.15);
                    vec3 _iridCol = mix(vec3(0.62, 0.24, 1.0), vec3(0.88, 0.32, 0.95), _shimmer);
                    _iridCol = mix(_iridCol, vec3(0.32, 0.65, 1.0), _cyanHint * 0.28);
                    vec3 _glintBase = mix(_albedoLin, _iridCol * _glintMask, 0.68);
                    // BlendFunction.GLINT uses (SRC_COLOR, ONE) => dst += src * src.
                    // Output sqrt(targetHdr) so GPU hardware adds exact subtle linear HDR radiance.
                    vec3 _glintTargetHdr = _glintBase * mix(0.22, 0.58, _shimmer);
                    _hdr = sqrt(max(_glintTargetHdr, vec3(0.0)));
                    _outAlpha = clamp(max(_glintTargetHdr.r, max(_glintTargetHdr.g, _glintTargetHdr.b)) * 0.55, 0.0, 0.60);
                #elif defined(HYBRID_IS_LINES)
                    _hdr = _albedoLin;
                #elif defined(HYBRID_IS_PARTICLE) || defined(HYBRID_IS_TEXT)
                    float _sunGate = (_dimMode == 0) ? smoothstep(0.15, 0.85, _skyLight) : 0.0;
                    float _skyGate = (_dimMode == 0) ? smoothstep(0.05, 0.90, _skyLight) : 1.0;
                    vec3 _sunIrr = HybridForwardSunCol.rgb * (HybridForwardSunDir.w * 0.62 * _sunGate);
                    vec3 _dimFloor = (_dimMode == 1) ? vec3(0.037, 0.020, 0.016)
                            : ((_dimMode == 2) ? vec3(0.029, 0.025, 0.041) : vec3(0.005));
                    vec3 _ambIrr = HybridForwardSkyAmb.rgb * _skyGate + _dimFloor;
                    vec3 _blkIrr = HybridForwardBlockCol.rgb * (pow(_blockLight, 2.2) * 1.15);
                    vec3 _dynIrr = vec3(0.0);
                    if (HybridForwardDynPos.w > 0.1 && HybridForwardDynCol.w > 0.001) {
                        vec3 _toD = HybridForwardDynPos.xyz - _camRel;
                        float _d2 = dot(_toD, _toD);
                        float _r2 = HybridForwardDynPos.w * HybridForwardDynPos.w;
                        if (_d2 < _r2) {
                            float _rt2 = _d2 / max(_r2, 1e-4);
                            float _win = max(0.0, 1.0 - _rt2 * _rt2);
                            float _att = (_win * _win) / (_d2 + 0.35);
                            _dynIrr = HybridForwardDynCol.rgb * (HybridForwardDynCol.w * _att * 0.70);
                        }
                    }
                    _hdr = _albedoLin * (_sunIrr + _ambIrr + _blkIrr + _dynIrr);
                #else
                #if defined(HYBRID_IS_ITEM_ENTITY) && defined(HYBRID_HAS_RAW_COLOR)
                    // ExperienceOrbRenderer submits via item_entity_translucent_cull with vertex color
                    // (r, 255, b<=51, alpha=128) and blockLight >= 7/15; render crisp luminous HDR orb
                    // instead of letting translucent gel optics dim it in dark caves.
                    bool _isXpOrb = (_hybridRawColor.a > 0.35 && _hybridRawColor.a < 0.65
                            && _hybridRawColor.g > 0.90 && _hybridRawColor.b < 0.35
                            && _blockLight > 0.40);
                #else
                    bool _isXpOrb = false;
                #endif
                    if (_isXpOrb) {
                        _hdr = _albedoLin * 2.8;
                        _outAlpha = clamp(_outAlpha * 1.55, 0.0, 0.95);
                    } else {
                    vec3 _N;
                #ifdef HYBRID_HAS_VERTEX_NORMAL
                    float _vnLen = length(_hybridWorldNormal);
                    if (_vnLen > 1e-4) {
                        _N = _hybridWorldNormal / _vnLen;
                        if (!gl_FrontFacing) {
                            _N = -_N;
                        }
                    } else {
                        vec3 _dN = cross(_dpdx, _dpdy);
                        float _dnLen = length(_dN);
                        _N = _dnLen > 1e-10 ? (_dN / _dnLen) : vec3(0.0, 1.0, 0.0);
                    }
                #else
                    vec3 _dN = cross(_dpdx, _dpdy);
                    float _dnLen = length(_dN);
                    _N = _dnLen > 1e-10 ? (_dN / _dnLen) : vec3(0.0, 1.0, 0.0);
                #endif
                    float _camDist = length(_camRel);
                    vec3 _V = (_camDist > 1e-4) ? (-_camRel / _camDist) : vec3(0.0, 0.0, 1.0);
                    if (dot(_N, _V) < 0.0) {
                        _N = -_N;
                    }
                    float _NdotV = max(dot(_N, _V), 1e-4);

                    vec3 _sunDir = (length(HybridForwardSunDir.xyz) > 1e-4)
                            ? normalize(HybridForwardSunDir.xyz) : vec3(0.0, 1.0, 0.0);
                    float _sunGate = (_dimMode == 0) ? smoothstep(0.15, 0.85, _skyLight) : 0.0;
                    float _skyGate = (_dimMode == 0) ? smoothstep(0.05, 0.90, _skyLight) : 1.0;

                    float _rawNdotL = dot(_N, _sunDir);
                    float _sunNdotL = max(_rawNdotL, 0.0);
                    vec3 _hSun = _V + _sunDir;
                    float _hSunLen = length(_hSun);
                    float _sunLdotH = (_hSunLen > 1e-4) ? max(dot(_sunDir, _hSun / _hSunLen), 0.0) : 0.0;
                    float _wrapSun = clamp((_rawNdotL + 0.22) / 1.4884, 0.0, 1.0);
                    float _burleySun = _hybridFwdBurley(_NdotV, max(_sunNdotL, 0.05), _sunLdotH, 0.72);
                    vec3 _sunRad = HybridForwardSunCol.rgb * (HybridForwardSunDir.w * _sunGate);
                    vec3 _sunDiff = _sunRad * (_wrapSun * _burleySun);

                    vec3 _dimFloor = (_dimMode == 1) ? vec3(0.037, 0.020, 0.016)
                            : ((_dimMode == 2) ? vec3(0.029, 0.025, 0.041) : vec3(0.005));
                    float _hemi = mix(0.42, 1.0, _N.y * 0.5 + 0.5);
                    float _faceShade = _hemi * mix(0.82, 1.0, abs(_N.x) * 0.5 + max(_N.y, 0.0) * 0.5);
                    vec3 _ambIrr = HybridForwardSkyAmb.rgb * (_skyGate * _hemi) + _dimFloor * _hemi;
                    vec3 _blkTint = HybridForwardBlockCol.rgb;
                    float _blkPow = pow(_blockLight, 2.2);
                    vec3 _blkIrr = _blkTint * (_blkPow * 0.55 * _faceShade);

                    vec3 _dynDiff = vec3(0.0);
                    vec3 _dynSpec = vec3(0.0);
                    vec3 _blkSpec = vec3(0.0);
                    vec3 _gelSss = vec3(0.0);
                    float _rainWet = (_dimMode == 0) ? clamp(HybridForwardSunCol.w, 0.0, 1.0) : 0.0;
                    float _wetMask = _rainWet * smoothstep(0.55, 0.92, _skyLight) * smoothstep(-0.15, 0.45, _N.y);
                    float _glossySpec = 0.0;
                #if defined(HYBRID_IS_ARMOR) || defined(HYBRID_IS_ITEM_ENTITY)
                    _glossySpec = 0.65;
                #endif
                    // Dielectric glossy gel optics for semi-transparent layers (e.g. Slime outer gel):
                    // clearer straight-through to show the path-traced inner core, richer at grazing rims,
                    // with crisp wet-gel GGX highlights and directional forward subsurface scattering.
                    bool _isGelLayer = (_outAlpha > 0.05 && _outAlpha < 0.92);
                    float _gelF = 0.0;
                    if (_isGelLayer) {
                        float _fOneMinus = clamp(1.0 - _NdotV, 0.0, 1.0);
                        _gelF = 0.04 + 0.96 * (_fOneMinus * _fOneMinus * _fOneMinus * _fOneMinus * _fOneMinus);
                        _outAlpha = clamp(_outAlpha * mix(0.58, 1.15, _gelF), 0.15, 0.92);
                        _glossySpec = max(_glossySpec, 0.85);
                    }
                    float _specRough = _isGelLayer ? 0.14 : mix(0.42, 0.14, max(_wetMask, _glossySpec));
                    vec3 _wetAlb = _albedoLin * mix(1.0, 0.78, _wetMask * (1.0 - _glossySpec));
                    vec3 _gelSssTint = _wetAlb * (0.65 + 0.35 * _wetAlb);

                    bool _hasDynLight = (HybridForwardDynPos.w > 0.1 && HybridForwardDynCol.w > 0.001);
                    if (_hasDynLight) {
                        vec3 _toD = HybridForwardDynPos.xyz - _camRel;
                        float _d2 = dot(_toD, _toD);
                        float _r2 = HybridForwardDynPos.w * HybridForwardDynPos.w;
                        if (_d2 < _r2) {
                            float _rt2 = _d2 / max(_r2, 1e-4);
                            float _win = max(0.0, 1.0 - _rt2 * _rt2);
                            float _att = (_win * _win) / (_d2 + 0.35);
                            vec3 _dl = _toD * inversesqrt(max(_d2, 1e-6));
                            float _dNdotL = _isGelLayer
                                    ? clamp((dot(_N, _dl) + 0.35) / 1.35, 0.0, 1.0)
                                    : clamp((dot(_N, _dl) + 0.25) / 1.5625, 0.0, 1.0);
                            vec3 _dRad = HybridForwardDynCol.rgb * (HybridForwardDynCol.w * _att);
                            _dynDiff = _dRad * _dNdotL;
                            if (_wetMask > 0.05 || _glossySpec > 0.1) {
                                _dynSpec = _dRad * (_hybridFwdGgx(_N, _V, _dl, _specRough) * max(_wetMask, _glossySpec));
                            }
                            if (_isGelLayer) {
                                vec3 _hSssD = normalize(_dl + _N * 0.35);
                                float _vDotHD = clamp(dot(_V, -_hSssD), 0.0, 1.0);
                                _gelSss += _dRad * ((_vDotHD * _vDotHD * _vDotHD) * 0.45 * _gelSssTint);
                            }
                        }
                    }

                    // Directional placed block-light & view-dependent forward subsurface scattering on gel layers
                    float _gelHasDirLight = _hasDynLight ? 1.0 : 0.0;
                    if (_isGelLayer && HybridForwardBlockPos.w > 0.02 && _blkPow > 0.002) {
                        vec3 _toB = HybridForwardBlockPos.xyz - _camRel;
                        float _bD2 = dot(_toB, _toB);
                        float _bDirW = clamp(HybridForwardBlockPos.w * smoothstep(256.0, 49.0, _bD2), 0.0, 1.0);
                        if (_bDirW > 0.01) {
                            vec3 _lBlk = _toB * inversesqrt(max(_bD2, 1e-6));
                            float _bAtt = clamp(2.4 / (_bD2 + 0.65), 0.0, 2.2);
                            vec3 _bRad = _blkTint * (_blkPow * _bAtt * _bDirW);
                            float _bWrap = clamp((dot(_N, _lBlk) + 0.35) / 1.35, 0.0, 1.0);
                            vec3 _bDirDiff = _bRad * (_bWrap * 0.72);
                            _blkSpec = _bRad * (_hybridFwdGgx(_N, _V, _lBlk, _specRough) * 0.85);
                            vec3 _hSssB = normalize(_lBlk + _N * 0.35);
                            float _vDotHB = clamp(dot(_V, -_hSssB), 0.0, 1.0);
                            _gelSss += _bRad * ((_vDotHB * _vDotHB * _vDotHB) * 0.45 * _gelSssTint);
                            _gelHasDirLight = max(_gelHasDirLight, _bDirW);
                            float _gelAmbScale = mix(0.55, 0.16, _gelHasDirLight);
                            _blkIrr = _blkTint * (_blkPow * _gelAmbScale * _faceShade) + _bDirDiff;
                        }
                    } else if (_isGelLayer && _hasDynLight) {
                        _blkIrr = _blkTint * (_blkPow * 0.16 * _faceShade);
                    }

                    vec3 _sunSpec = (_sunGate > 0.001 && (_wetMask > 0.05 || _glossySpec > 0.1))
                            ? (_sunRad * (_hybridFwdGgx(_N, _V, _sunDir, _specRough) * max(_wetMask, _glossySpec)))
                            : vec3(0.0);
                    if (_isGelLayer && _sunGate > 0.001) {
                        vec3 _hSssS = normalize(_sunDir + _N * 0.35);
                        float _vDotHS = clamp(dot(_V, -_hSssS), 0.0, 1.0);
                        _gelSss += _sunRad * ((_vDotHS * _vDotHS * _vDotHS) * 0.40 * _gelSssTint);
                    }
                    vec3 _gelRim = vec3(0.0);
                    if (_isGelLayer) {
                        float _rimBlkScale = mix(0.45, 0.16, _gelHasDirLight);
                        _gelRim = _gelF * (
                                HybridForwardSkyAmb.rgb * (smoothstep(0.05, 0.85, _skyLight) * 1.15)
                                + _blkTint * (pow(_blockLight, 2.0) * _rimBlkScale)
                        );
                    }
                    vec3 _specTotal = _sunSpec + _dynSpec + _blkSpec + _gelRim;
                    if (_isGelLayer) {
                        // Compensate for SRC_ALPHA blending so outer dielectric reflection isn't dimmed
                        // by the gel's center transmission transparency.
                        _specTotal /= max(_outAlpha, 0.35);
                    }
                    _hdr = _wetAlb * (_sunDiff + _ambIrr + _blkIrr + _dynDiff) + _gelSss + _specTotal;

                #if defined(HYBRID_HAS_OVERLAY_COLOR) && !defined(NO_OVERLAY)
                    if (overlayColor.a < 0.99) {
                        float _ovStr = clamp(1.0 - overlayColor.a, 0.0, 1.0);
                        _hdr += pow(max(overlayColor.rgb, vec3(0.0)), vec3(2.2)) * (_ovStr * 1.4);
                    }
                #endif

                    // Gentle aerial perspective haze on distant world translucent entities (zero on close 1st-person hand)
                    if (_dimMode == 0 && _camDist > 18.0 && _skyGate > 0.05) {
                        float _fogAmt = clamp((1.0 - exp(-(_camDist - 18.0) * 0.0045)) * 0.55 * _skyGate, 0.0, 0.65);
                        _hdr = mix(_hdr, HybridForwardSkyAmb.rgb * 1.35, _fogAmt);
                    }
                    }
                #endif

                    // Attenuate distant downward-viewed forward entities, particles, and beacons below thick cloud decks
                    // when the camera is above clouds (HybridForwardBlockCol.w carries aboveCloudOvercastAtten).
                    float _fwdDist = length(_camRel);
                    if (_dimMode == 0 && _fwdDist > 24.0) {
                        float _aboveCloudAtten = clamp(HybridForwardBlockCol.w, 0.2, 1.0);
                        if (_aboveCloudAtten < 0.999) {
                            float _downW = 1.0 - smoothstep(-0.15, 0.05, _camRel.y / _fwdDist);
                            float _cloudVis = mix(1.0, _aboveCloudAtten, smoothstep(24.0, 96.0, _fwdDist) * _downW);
                            _hdr *= _cloudVis;
                        }
                    }

                    if (HybridRenderSize4.x < -1.0) {
                        _hdr.r += HybridCamDelta4.x + HybridMovingEntityMeta.x + HybridMovingEntities[0].x
                                + HybridPartPrevMats[0].x + HybridPartSelfLit[0].x + HybridPartMetallic[0].x
                                + HybridForwardSunDir.x + HybridForwardSunCol.x + HybridForwardSkyAmb.x
                                + HybridForwardDynPos.x + HybridForwardDynCol.x
                                + HybridForwardBlockCol.x + HybridForwardBlockPos.x;
                    }
                    _fwdHdrColor = vec4(_hybridSanitizeFwdRgb(_hdr), clamp(_outAlpha, 0.0, 1.0));
                #endif
                }
                """;
    }

    private static void patchHybridEntityCamUbo(List<UBO> ubos) {
        for (int i = 0; i < ubos.size(); i++) {
            UBO ubo = ubos.get(i);
            if ("HybridEntityCam".equals(ubo.name)) {
                AlignedStruct.Builder camStruct = new AlignedStruct.Builder();
                String[][] fields = {
                        {"mat4", "InvCurrMVP"},
                        {"mat4", "CurrUnjitteredVP"},
                        {"mat4", "PrevUnjitteredVP"},
                        {"vec4", "HybridCamDelta4"},
                        {"vec4", "HybridRenderSize4"}
                };
                for (String[] f : fields) {
                    Uniform.Info info = Uniform.createUniformInfo(f[0], f[1]);
                    info.setupSupplier();
                    camStruct.addUniform(info);
                }
                Uniform.Info metaInfo = Uniform.createUniformInfo("vec4", "HybridMovingEntityMeta");
                metaInfo.setupSupplier();
                camStruct.addUniform(metaInfo);
                Uniform.Info entInfo = Uniform.createUniformInfoArray("vec4", "HybridMovingEntities", 4, 96 * 4);
                entInfo.setupSupplier();
                camStruct.addUniform(entInfo);
                Uniform.Info partMatsInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartPrevMats", 4, ModelPartMotionTracker.PART_MATS_FLOAT_COUNT);
                partMatsInfo.setupSupplier();
                camStruct.addUniform(partMatsInfo);
                Uniform.Info partSelfLitInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartSelfLit", 4, ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4);
                partSelfLitInfo.setupSupplier();
                camStruct.addUniform(partSelfLitInfo);
                Uniform.Info partMetallicInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartMetallic", 4, ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4);
                partMetallicInfo.setupSupplier();
                camStruct.addUniform(partMetallicInfo);
                String[][] fwdFields = {
                        {"vec4", "HybridForwardSunDir"},
                        {"vec4", "HybridForwardSunCol"},
                        {"vec4", "HybridForwardSkyAmb"},
                        {"vec4", "HybridForwardDynPos"},
                        {"vec4", "HybridForwardDynCol"},
                        {"vec4", "HybridForwardBlockCol"},
                        {"vec4", "HybridForwardBlockPos"}
                };
                for (String[] f : fwdFields) {
                    Uniform.Info info = Uniform.createUniformInfo(f[0], f[1]);
                    info.setupSupplier();
                    camStruct.addUniform(info);
                }
                ubos.set(i, camStruct.buildUBO("HybridEntityCam", ubo.getBinding(), ubo.getStages()));
                return;
            }
        }
    }

    @Environment(EnvType.CLIENT)
    record ShaderCompilationKey(Identifier id, ShaderType type, ShaderDefines defines) {

        public String toString() {
            String string = this.id + " (" + this.type + ")";
            return !this.defines.isEmpty() ? string + " with " + this.defines : string;
        }
    }

    private static class VkRenderPipeline implements CompiledRenderPipeline {
        final RenderPipeline renderPipeline;

        public VkRenderPipeline(RenderPipeline renderPipeline) {
            this.renderPipeline = renderPipeline;
        }

        @Override
        public boolean isValid() {
            return true;
        }
    }
}

package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SectionVertexMetaBuffer;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ShaderContractTest {

    private static final Path HYBRID_SHADERS_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/hybrid");
    private static final Path HYBRID_INCLUDES_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/include/hybrid");
    private static final Path PARAMS_GLSL = HYBRID_INCLUDES_DIR.resolve("params.glsl");
    private static final Path CONSTANTS_GLSL = HYBRID_INCLUDES_DIR.resolve("constants.glsl");

    private static final Pattern INCLUDE_PATTERN = Pattern.compile("(?m)^\\s*#include\\s+\"([^\"]+)\"");
    private static final Pattern FIELD_PATTERN = Pattern.compile("\\b(mat4|vec4|ivec4|uvec4|float|int|uint)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*;");
    private static final Pattern R11_IMAGE_DECL_PATTERN = Pattern.compile(
            "layout\\s*\\([^)]*\\br11f_g11f_b10f\\b[^)]*\\)[^;]*\\bimage(?:1D|2D|3D|Cube|2DArray)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*;"
    );
    private static final Pattern IMAGE_STORE_PATTERN = Pattern.compile("\\bimageStore\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*,");
    private static final Pattern MAIN_DECL_PATTERN = Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)");
    private static final Pattern CONST_ZERO_VEC4_PATTERN = Pattern.compile(
            "^vec4\\s*\\(\\s*0(?:\\.0*)?f?\\s*(?:,\\s*0(?:\\.0*)?f?\\s*,\\s*0(?:\\.0*)?f?\\s*(?:,\\s*(?:0|1)(?:\\.0*)?f?\\s*)?)?\\)$"
    );
    private static final Pattern FLOAT_CLAMP_UPPER_PATTERN = Pattern.compile(
            "\\bclamp\\s*\\([^,]+,[^,]+,\\s*(?:vec[234]\\s*\\(\\s*)?([0-9]+\\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)f?\\s*\\)?"
    );
    private static final Pattern FLOAT_MIN_UPPER_PATTERN = Pattern.compile(
            "\\bmin\\s*\\([^,]+,\\s*(?:vec[234]\\s*\\(\\s*)?([0-9]+\\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)f?\\s*\\)?"
    );
    private static final double B10G11R11_MAX_FINITE = 65024.0;

    @Test
    void allHybridIncludesResolveViaSpirvCompilerClasspath() throws IOException {
        int checkedIncludes = 0;

        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh");
             Stream<Path> includeFiles = listMatching(HYBRID_INCLUDES_DIR, ".glsl")) {
            List<Path> allFiles = Stream.concat(shaderFiles, includeFiles).toList();
            assertFalse(allFiles.isEmpty(), "Expected hybrid shader/include files to exist");

            for (Path file : allFiles) {
                String src = Files.readString(file);
                Matcher m = INCLUDE_PATTERN.matcher(src);
                while (m.find()) {
                    String target = m.group(1);
                    String resourcePath = "/assets/vulkanmod/shaders/include/" + target;
                    try (InputStream in = SpirvCompiler.class.getResourceAsStream(resourcePath)) {
                        assertNotNull(
                                in,
                                () -> "Missing classpath include " + resourcePath + " referenced by " + file
                        );
                    }
                    checkedIncludes++;
                }
            }
        }

        assertTrue(checkedIncludes > 0, "Expected at least one #include directive in hybrid shaders");
    }

    @Test
    void deadShadersDoNotExist() {
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("step1_test.comp")), "step1_test.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("tonemap.comp")), "tonemap.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("weather_sim.comp")), "weather_sim.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_macro_update.comp")), "cloud_macro_update.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_shadow_bsm.comp")), "cloud_shadow_bsm.comp must remain deleted");
    }

    @Test
    void allHybridShadersCompileToValidSpirv() throws IOException {
        int compiled = 0;
        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh")) {
            List<Path> sorted = shaderFiles.sorted().toList();
            assertFalse(sorted.isEmpty(), "Expected hybrid shader files to exist");

            for (Path file : sorted) {
                String name = file.getFileName().toString();
                SpirvCompiler.ShaderKind kind;
                if (name.endsWith(".comp")) {
                    kind = SpirvCompiler.ShaderKind.COMPUTE_SHADER;
                } else if (name.endsWith(".vsh")) {
                    kind = SpirvCompiler.ShaderKind.VERTEX_SHADER;
                } else {
                    kind = SpirvCompiler.ShaderKind.FRAGMENT_SHADER;
                }
                String src = Files.readString(file);
                if (src.contains("HYBRID_USE_RT")) {
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "0"));
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "0"));
                    compiled += 2;
                    if (src.contains("HYBRID_RT_POSITION_FETCH")) {
                        compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1"));
                        compiled++;
                    }
                } else {
                    compileAndAssertValid(name, src, kind, null);
                    compiled++;
                }
            }
        }
        assertTrue(compiled > 0, "Expected at least one hybrid shader compilation");
    }

    private static void compileAndAssertValid(
            String name,
            String src,
            SpirvCompiler.ShaderKind kind,
            Map<String, String> defines
    ) {
        SpirvCompiler.SPIRV spirv = (defines == null)
                ? SpirvCompiler.compileShader(name, src, kind)
                : SpirvCompiler.compileShader(name, src, kind, defines);
        try {
            assertNotNull(spirv, () -> "Null SPIRV returned for " + name + " defines=" + defines);
            assertNotNull(spirv.bytecode(), () -> "Null SPIRV bytecode for " + name + " defines=" + defines);
            assertTrue(spirv.bytecode().remaining() > 0, () -> "Empty SPIRV bytecode for " + name + " defines=" + defines);
        } finally {
            if (spirv != null) {
                spirv.free();
            }
        }
    }

    @Test
    void b10g11r11WritersSanitizeBeforeImageStore() throws IOException {
        List<String> checkedShaders = new ArrayList<>();
        try (Stream<Path> compFiles = listMatching(HYBRID_SHADERS_DIR, ".comp")) {
            List<Path> sorted = compFiles.sorted().toList();
            assertFalse(sorted.isEmpty(), "Expected compute shaders to exist");

            for (Path path : sorted) {
                String rawSrc = Files.readString(path);
                String src = stripGlslComments(rawSrc);
                if (!src.contains("r11f_g11f_b10f")) {
                    continue;
                }
                String name = path.getFileName().toString();
                checkedShaders.add(name);

                Set<String> r11Images = new HashSet<>();
                Matcher declMatcher = R11_IMAGE_DECL_PATTERN.matcher(src);
                while (declMatcher.find()) {
                    r11Images.add(declMatcher.group(1));
                }
                assertFalse(r11Images.isEmpty(), name + " declares r11f_g11f_b10f but no matching image variable was parsed");

                Matcher mainMatcher = MAIN_DECL_PATTERN.matcher(src);
                int mainIdx = mainMatcher.find() ? mainMatcher.start() : 0;

                int r11StoreCount = 0;
                Matcher storeMatcher = IMAGE_STORE_PATTERN.matcher(src);
                while (storeMatcher.find()) {
                    String imgName = storeMatcher.group(1);
                    if (!r11Images.contains(imgName)) {
                        continue;
                    }
                    r11StoreCount++;

                    int openParen = src.indexOf('(', storeMatcher.start());
                    int closeParen = findMatchingParen(src, openParen);
                    assertTrue(closeParen > openParen, name + " has malformed imageStore call for " + imgName);

                    String callArgs = src.substring(openParen + 1, closeParen);
                    String valueArg = extractThirdArgument(callArgs).trim();
                    if (CONST_ZERO_VEC4_PATTERN.matcher(valueArg).matches()) {
                        continue;
                    }

                    int scopeStart = (storeMatcher.start() >= mainIdx) ? mainIdx : 0;
                    String prefix = src.substring(scopeStart, closeParen + 1);
                    boolean hasSanitizeRgb = prefix.contains("sanitizeRgb(");
                    boolean hasNanInfGuard = prefix.contains("sanitizeFloat(")
                            || (prefix.contains("isnan(") && prefix.contains("isinf("));
                    boolean hasUpperClamp = hasFloatUpperClampAtMost(prefix, B10G11R11_MAX_FINITE);

                    assertTrue(
                            hasSanitizeRgb || (hasNanInfGuard && hasUpperClamp),
                            () -> name + " must sanitize (sanitizeRgb(...) or isnan/isinf + upper clamp <= 65024.0) "
                                    + "before imageStore to r11f_g11f_b10f image '" + imgName + "' (arg: " + valueArg + ")"
                    );
                }

                assertTrue(r11StoreCount > 0, name + " declares r11f_g11f_b10f image(s) " + r11Images + " but has no imageStore");
            }
        }

        assertTrue(
                checkedShaders.size() >= 6,
                () -> "Expected at least 6 r11f_g11f_b10f compute shaders, found " + checkedShaders.size() + ": " + checkedShaders
        );
        assertTrue(
                checkedShaders.contains("bloom_downsample.comp"),
                () -> "Expected bloom_downsample.comp in r11f_g11f_b10f shader list: " + checkedShaders
        );
        assertTrue(
                checkedShaders.contains("bloom_upsample.comp"),
                () -> "Expected bloom_upsample.comp in r11f_g11f_b10f shader list: " + checkedShaders
        );
    }

    @Test
    void rtCommonDefinesMaskConstantsWithoutRayQueryParameterBug() throws IOException {
        Path rtCommon = HYBRID_INCLUDES_DIR.resolve("rt_common.glsl");
        assertTrue(Files.isRegularFile(rtCommon), "Missing header: " + rtCommon);
        String src = Files.readString(rtCommon);
        assertTrue(src.contains("RT_MASK_SOLID"), "rt_common.glsl must define RT_MASK_SOLID");
        assertTrue(src.contains("RT_MASK_LEAVES"), "rt_common.glsl must define RT_MASK_LEAVES");
        assertTrue(src.contains("RT_MASK_GLASS"), "rt_common.glsl must define RT_MASK_GLASS");
        assertTrue(src.contains("RT_MASK_ENTITY"), "rt_common.glsl must define RT_MASK_ENTITY");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*accelerationStructureEXT").matcher(src).find(),
                "rt_common.glsl must reference global tlas instead of passing accelerationStructureEXT as a parameter"
        );
    }

    @Test
    void rtHitFetchDefinesBdaContractsWithoutRayQueryParameterBug() throws IOException {
        Path rtHitFetch = HYBRID_INCLUDES_DIR.resolve("rt_hit_fetch.glsl");
        assertTrue(Files.isRegularFile(rtHitFetch), "Missing header: " + rtHitFetch);
        String src = Files.readString(rtHitFetch);
        assertTrue(src.contains("RtSectionVertexMeta"), "rt_hit_fetch.glsl must define RtSectionVertexMeta");
        assertTrue(src.contains("RtTerrainVertexWords"), "rt_hit_fetch.glsl must define RtTerrainVertexWords");
        assertTrue(src.contains("rtTraceDetailedOpaque"), "rt_hit_fetch.glsl must define rtTraceDetailedOpaque");
        assertTrue(src.contains("rtSampleDistantSurface"), "rt_hit_fetch.glsl must define rtSampleDistantSurface");
        assertTrue(src.contains("RT_META_BINDING"), "rt_hit_fetch.glsl must use RT_META_BINDING");
        assertTrue(
                src.contains("RT_MAX_META_SLOTS = " + SectionVertexMetaBuffer.MAX_SLOTS + "u"),
                "rt_hit_fetch.glsl RT_MAX_META_SLOTS must match SectionVertexMetaBuffer.MAX_SLOTS"
        );
        assertTrue(
                src.contains("RT_INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFFu"),
                "rt_hit_fetch.glsl must define RT_INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFFu (bit 23 clear)"
        );
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                "rt_hit_fetch.glsl must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
        );
    }

    @Test
    void phase4SpecularAndSharcContractsAreValid() throws IOException {
        List<String> headers = List.of("specular_common.glsl", "sharc_common.glsl");
        for (String name : headers) {
            Path path = HYBRID_INCLUDES_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing header: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        List<String> shaders = List.of(
                "rt_specular_half.comp",
                "specular_denoise.comp",
                "sharc_update.comp",
                "sharc_resolve.comp",
                "hiz_build_p1.comp",
                "hiz_build_p2.comp",
                "spec_tile_classify.comp"
        );
        for (String name : shaders) {
            Path path = HYBRID_SHADERS_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing shader: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rain_streak.fsh", "rain_splash_drop.fsh", "rain_splash_jet.fsh", "rain_splash_sub.fsh", "rain_sim.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rt_specular_half.comp", "specular_denoise.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            int sanitizeIdx = src.indexOf("sanitizeRgb(");
            int lastStoreIdx = src.lastIndexOf("imageStore(");
            assertTrue(sanitizeIdx >= 0, name + " must call sanitizeRgb");
            assertTrue(lastStoreIdx >= 0, name + " must call imageStore");
            assertTrue(sanitizeIdx < lastStoreIdx, name + " must sanitize RGB before imageStore");
        }
    }

    @Test
    void entityLightingHeaderDefinesCanonicalContractsWithoutRayQueryParameterBug() throws IOException {
        Path entityLighting = HYBRID_INCLUDES_DIR.resolve("entity_lighting.glsl");
        assertTrue(Files.isRegularFile(entityLighting), "Missing header: " + entityLighting);
        String src = Files.readString(entityLighting);
        assertTrue(src.contains("HYBRID_DECLARE_DYN_LIGHTS_SSBO"), "entity_lighting.glsl must define HYBRID_DECLARE_DYN_LIGHTS_SSBO");
        assertTrue(src.contains("HYBRID_DECLARE_ENTITY_CAPSULES_SSBO"), "entity_lighting.glsl must define HYBRID_DECLARE_ENTITY_CAPSULES_SSBO");
        assertTrue(src.contains("evalDynamicLightAtten"), "entity_lighting.glsl must define evalDynamicLightAtten");
        assertTrue(src.contains("evalCapsuleIndirectVisibility"), "entity_lighting.glsl must define evalCapsuleIndirectVisibility");
        assertTrue(src.contains("evalCapsuleDirectionalShadow"), "entity_lighting.glsl must define evalCapsuleDirectionalShadow");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                "entity_lighting.glsl must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
        );
    }

    @Test
    void paramsGlslMacroByteSizesMatchJavaManagerConstants() throws IOException {
        String src = Files.readString(PARAMS_GLSL);
        Map<String, Integer> expected = Map.ofEntries(
                Map.entry("HYBRID_DIRECT_LIGHT_PARAMS_FIELDS", DirectLightManager.PARAMS_BYTES),
                Map.entry("HYBRID_GI_PARAMS_FIELDS", GiManager.PARAMS_BYTES),
                Map.entry("HYBRID_VOLUMETRIC_PARAMS_FIELDS", VolumetricManager.PARAMS_BYTES),
                Map.entry("HYBRID_SVGF_PARAMS_FIELDS", SvgfDenoiserManager.PARAMS_BYTES),
                Map.entry("HYBRID_UPSCALER_PARAMS_FIELDS", PostProcessManager.PARAMS_BYTES),
                Map.entry("HYBRID_SPECULAR_PARAMS_FIELDS", RtSpecularManager.PARAMS_BYTES),
                Map.entry("HYBRID_SHARC_PARAMS_FIELDS", SharcRadianceCache.PARAMS_BYTES),
                Map.entry("HYBRID_RAIN_PARAMS_FIELDS", RainParticleManager.PARAMS_BYTES),
                Map.entry("HYBRID_ATMOSPHERE_PARAMS_FIELDS", AtmosphereManager.PARAMS_BYTES),
                Map.entry("HYBRID_WEATHER_PARAMS_FIELDS", WeatherSimulationManager.PARAMS_BYTES)
        );

        for (Map.Entry<String, Integer> entry : expected.entrySet()) {
            String macroName = entry.getKey();
            int javaBytes = entry.getValue();
            int glslBytes = computeMacroByteSize(src, macroName);
            assertEquals(javaBytes, glslBytes, "std430 byte size mismatch for " + macroName);
        }
    }

    @Test
    void upscalerAndPostProcessParamSizesMatch() {
        int upscalerParamsBytes = readStaticInt(UpscalerManager.class, "PARAMS_BYTES");
        assertEquals(
                PostProcessManager.PARAMS_BYTES,
                upscalerParamsBytes,
                "UpscalerManager.PARAMS_BYTES must match PostProcessManager.PARAMS_BYTES"
        );
    }

    @Test
    void constantsGlslMatchesJavaLimits() throws IOException {
        assertTrue(Files.isRegularFile(CONSTANTS_GLSL), "Missing header: " + CONSTANTS_GLSL);
        String src = stripGlslComments(Files.readString(CONSTANTS_GLSL));

        assertEquals(HybridConfig.VOXEL_VOLUME_DIM, parseGlslIntConst(src, "VOXEL_VOLUME_DIM"),
                "constants.glsl VOXEL_VOLUME_DIM must match HybridConfig.VOXEL_VOLUME_DIM");
        assertEquals(HybridConfig.VOXEL_VOLUME_DIM - 1, parseGlslIntConst(src, "VOXEL_VOLUME_MASK"),
                "constants.glsl VOXEL_VOLUME_MASK must match HybridConfig.VOXEL_VOLUME_DIM - 1");
        assertEquals(DynamicEntityLightManager.MAX_DYNAMIC_LIGHTS, parseGlslIntConst(src, "MAX_DYN_LIGHTS"),
                "constants.glsl MAX_DYN_LIGHTS must match DynamicEntityLightManager.MAX_DYNAMIC_LIGHTS");
        assertEquals(SharcRadianceCache.CAPACITY, parseGlslIntConst(src, "SHARC_TABLE_CAPACITY"),
                "constants.glsl SHARC_TABLE_CAPACITY must match SharcRadianceCache.CAPACITY");
        assertEquals(readStaticFloat(VolumetricManager.class, "FROXEL_NEAR"), parseGlslFloatConst(src, "FROXEL_NEAR_M"), 1e-5f,
                "constants.glsl FROXEL_NEAR_M must match VolumetricManager.FROXEL_NEAR");
        assertEquals(readStaticFloat(VolumetricManager.class, "FROXEL_FAR"), parseGlslFloatConst(src, "FROXEL_FAR_M"), 1e-4f,
                "constants.glsl FROXEL_FAR_M must match VolumetricManager.FROXEL_FAR");
        assertEquals(2048.0f, parseGlslFloatConst(src, "AP_MAX_DIST_M"), 1e-4f,
                "constants.glsl AP_MAX_DIST_M must match expected aerial perspective max distance (2048.0m)");
        assertEquals(ShadowMap.FAR_RESOLUTION, parseGlslIntConst(src, "SHADOW_FAR_RES"),
                "constants.glsl SHADOW_FAR_RES must match ShadowMap.FAR_RESOLUTION");

        assertEquals(HybridConfig.MAT_SOLID, parseGlslIntConst(src, "GBUF_MAT_SOLID"));
        assertEquals(HybridConfig.MAT_LEAVES, parseGlslIntConst(src, "GBUF_MAT_LEAVES"));
        assertEquals(HybridConfig.MAT_WATER, parseGlslIntConst(src, "GBUF_MAT_WATER"));
        assertEquals(HybridConfig.MAT_EMISSIVE, parseGlslIntConst(src, "GBUF_MAT_EMISSIVE"));
        assertEquals(HybridConfig.MAT_FOLIAGE, parseGlslIntConst(src, "GBUF_MAT_FOLIAGE"));
        assertEquals(HybridConfig.MAT_ENTITY, parseGlslIntConst(src, "GBUF_MAT_ENTITY"));
        assertEquals(HybridConfig.MAT_ENTITY_METAL, parseGlslIntConst(src, "GBUF_MAT_ENTITY_METAL"));
        assertEquals(HybridConfig.MAT_GBUF_POLISHED, parseGlslIntConst(src, "GBUF_MAT_POLISHED"));
        assertEquals(HybridConfig.MAT_GBUF_METAL, parseGlslIntConst(src, "GBUF_MAT_METAL"));
    }

    @Test
    void restirTemporalAndDirectShareLightEval() throws IOException {
        Path lightCommon = HYBRID_INCLUDES_DIR.resolve("light_common.glsl");
        Path temporal = HYBRID_SHADERS_DIR.resolve("restir_di_temporal.comp");
        Path direct = HYBRID_SHADERS_DIR.resolve("direct_lighting.comp");

        assertTrue(Files.isRegularFile(lightCommon), "Missing header: " + lightCommon);
        assertTrue(Files.isRegularFile(temporal), "Missing shader: " + temporal);
        assertTrue(Files.isRegularFile(direct), "Missing shader: " + direct);

        String lightCommonSrc = stripGlslComments(Files.readString(lightCommon));
        String temporalSrc = stripGlslComments(Files.readString(temporal));
        String directSrc = stripGlslComments(Files.readString(direct));

        assertTrue(
                Pattern.compile("\\b(?:void|float|vec[234]|bool)\\s+evalRestirLightContribAndPdf\\s*\\(")
                        .matcher(lightCommonSrc)
                        .find(),
                "light_common.glsl must define evalRestirLightContribAndPdf(...)"
        );
        assertTrue(
                temporalSrc.contains("evalRestirLightContribAndPdf("),
                "restir_di_temporal.comp must call evalRestirLightContribAndPdf("
        );
        assertTrue(
                directSrc.contains("evalRestirLightContribAndPdf("),
                "direct_lighting.comp must call evalRestirLightContribAndPdf("
        );
    }

    private static int parseGlslIntConst(String glslSource, String constName) {
        Pattern p = Pattern.compile("\\bconst\\s+(?:int|uint)\\s+" + Pattern.quote(constName) + "\\s*=\\s*([0-9]+)[uU]?\\s*;");
        Matcher m = p.matcher(glslSource);
        assertTrue(m.find(), "Integer constant " + constName + " not found in " + CONSTANTS_GLSL);
        return Integer.parseInt(m.group(1));
    }

    private static float parseGlslFloatConst(String glslSource, String constName) {
        Pattern p = Pattern.compile("\\bconst\\s+float\\s+" + Pattern.quote(constName)
                + "\\s*=\\s*([0-9]+(?:\\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)[fF]?\\s*;");
        Matcher m = p.matcher(glslSource);
        assertTrue(m.find(), "Float constant " + constName + " not found in " + CONSTANTS_GLSL);
        return Float.parseFloat(m.group(1));
    }

    private static int readStaticInt(Class<?> owner, String fieldName) {
        try {
            Field field = owner.getDeclaredField(fieldName);
            field.setAccessible(true);
            return field.getInt(null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError("Failed to read int constant " + owner.getSimpleName() + "." + fieldName, e);
        }
    }

    private static float readStaticFloat(Class<?> owner, String fieldName) {
        try {
            Field field = owner.getDeclaredField(fieldName);
            field.setAccessible(true);
            return field.getFloat(null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError("Failed to read float constant " + owner.getSimpleName() + "." + fieldName, e);
        }
    }

    private static int computeMacroByteSize(String glslSource, String macroName) {
        Pattern macroPattern = Pattern.compile("(?m)^#define\\s+" + Pattern.quote(macroName) + "\\s*\\\\\\R((?:.*\\\\\\R)*.*)");
        Matcher m = macroPattern.matcher(glslSource);
        assertTrue(m.find(), "Macro " + macroName + " not found in " + PARAMS_GLSL);
        String body = m.group(1);

        int totalBytes = 0;
        Matcher fieldMatcher = FIELD_PATTERN.matcher(body);
        while (fieldMatcher.find()) {
            String type = fieldMatcher.group(1);
            totalBytes += switch (type) {
                case "mat4" -> 64;
                case "vec4", "ivec4", "uvec4" -> 16;
                case "float", "int", "uint" -> 4;
                default -> throw new IllegalStateException("Unsupported type in " + macroName + ": " + type);
            };
        }
        assertTrue(totalBytes > 0, "Parsed 0 bytes for macro " + macroName);
        return totalBytes;
    }

    private static String stripGlslComments(String src) {
        return src.replaceAll("(?s)/\\*.*?\\*/", " ").replaceAll("(?m)//.*$", "");
    }

    private static int findMatchingParen(String src, int openIdx) {
        if (openIdx < 0 || openIdx >= src.length() || src.charAt(openIdx) != '(') {
            return -1;
        }
        int depth = 0;
        for (int i = openIdx; i < src.length(); i++) {
            char c = src.charAt(i);
            if (c == '(') {
                depth++;
            } else if (c == ')') {
                depth--;
                if (depth == 0) {
                    return i;
                }
            }
        }
        return -1;
    }

    private static String extractThirdArgument(String args) {
        int depth = 0;
        int argIdx = 0;
        int start = 0;
        for (int i = 0; i < args.length(); i++) {
            char c = args.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                depth++;
            } else if (c == ')' || c == ']' || c == '}') {
                depth--;
            } else if (c == ',' && depth == 0) {
                argIdx++;
                if (argIdx == 2) {
                    start = i + 1;
                } else if (argIdx == 3) {
                    return args.substring(start, i);
                }
            }
        }
        return (argIdx >= 2) ? args.substring(start) : "";
    }

    private static boolean hasFloatUpperClampAtMost(String code, double maxAllowed) {
        return matchesFloatAtMost(FLOAT_CLAMP_UPPER_PATTERN, code, maxAllowed)
                || matchesFloatAtMost(FLOAT_MIN_UPPER_PATTERN, code, maxAllowed);
    }

    private static boolean matchesFloatAtMost(Pattern pattern, String code, double maxAllowed) {
        Matcher m = pattern.matcher(code);
        while (m.find()) {
            try {
                double val = Double.parseDouble(m.group(1));
                if (val >= 0.0 && val <= maxAllowed) {
                    return true;
                }
            } catch (NumberFormatException ignored) {
                // Skip non-numeric matches
            }
        }
        return false;
    }

    private static Stream<Path> listMatching(Path dir, String... extensions) throws IOException {
        return Files.list(dir).filter(p -> {
            if (!Files.isRegularFile(p)) {
                return false;
            }
            String name = p.getFileName().toString();
            for (String ext : extensions) {
                if (name.endsWith(ext)) {
                    return true;
                }
            }
            return false;
        });
    }
}

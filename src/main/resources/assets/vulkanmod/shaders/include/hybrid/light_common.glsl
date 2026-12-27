#ifndef HYBRID_LIGHT_COMMON_GLSL
#define HYBRID_LIGHT_COMMON_GLSL

#include "hybrid/common.glsl"

uint matClassOf(uint matId) {
    if (matId == GBUF_MAT_PARTICLE) return 0u;                            // sky / particles
    if (matId == GBUF_MAT_LEAVES || matId == GBUF_MAT_FOLIAGE) return 1u; // leaves / foliage
    if (matId == GBUF_MAT_WATER) return 2u;                               // water
    if (isEntityMat(matId)) return 4u;                                    // moving entities (organic + metallic)
    return 3u;                                                            // solid / other
}

bool sameMatClass(uint a, uint b) {
    if (a == GBUF_MAT_PARTICLE || b == GBUF_MAT_PARTICLE) {
        return false;
    }
    bool aEnt = isEntityMat(a);
    bool bEnt = isEntityMat(b);
    if (aEnt != bEnt) {
        return false;
    }
    bool aFol = (a == GBUF_MAT_FOLIAGE || a == GBUF_MAT_LEAVES);
    bool bFol = (b == GBUF_MAT_FOLIAGE || b == GBUF_MAT_LEAVES);
    return aFol == bFol;
}

float evalDirectionalEmitterWeight(vec3 lightPosGrid, vec3 lightToSurfDir) {
    vec3 f = fract(lightPosGrid);
    vec3 emitDir = vec3(0.0);
    if (f.x < 0.08) emitDir.x = -1.0;
    else if (f.x > 0.92) emitDir.x = 1.0;
    else if (f.z < 0.08) emitDir.z = -1.0;
    else if (f.z > 0.92) emitDir.z = 1.0;
    else return 1.0;
    return smoothstep(-0.02, 0.28, dot(lightToSurfDir, emitDir));
}

// Canonical ReSTIR DI target PDF & unshadowed irradiance evaluation shared by
// restir_di_temporal.comp (uses .w) and direct_lighting.comp (uses .rgb and .w).
vec4 evalRestirLightContribAndPdf(
    vec3 surfPos,
    vec3 N,
    uint matId,
    vec3 lightPosCamRel,
    vec3 lightGridCamOffset,
    vec3 lightColor,
    float power,
    float radius
) {
    vec3 toLight = lightPosCamRel - surfPos;
    float dist2 = dot(toLight, toLight);
    if (dist2 > radius * radius) {
        return vec4(0.0);
    }
    float dist = sqrt(max(dist2, 1e-4));
    vec3 L = toLight / dist;

    float ndotl = (matId == GBUF_MAT_FOLIAGE || matId == GBUF_MAT_LEAVES) ? max(abs(dot(N, L)), 0.30) : max(dot(N, L), 0.0);
    if (ndotl <= 0.0) {
        return vec4(0.0);
    }
    float dirW = evalDirectionalEmitterWeight(lightPosCamRel + lightGridCamOffset, -L);
    if (dirW <= 0.001) {
        return vec4(0.0);
    }

    float rRatio = dist / max(radius, 1.0);
    float r4 = rRatio * rRatio * rRatio * rRatio;
    float window = clamp(1.0 - r4, 0.0, 1.0);
    window *= window;

    float atten = (power * 0.25) / (dist2 + 0.65) * window * dirW;
    vec3 rad = lightColor * (atten * ndotl);
    float lum = max(dot(lightColor, vec3(0.2126, 0.7152, 0.0722)), 0.05);
    float pdf = lum * atten * ndotl;
    return vec4(rad, pdf);
}

// Q8.8 fixed-point reservoir packing anchored to lightGridOriginBlock - 64.
uvec4 packResState(vec3 lightPosCamRel, float power, vec3 lightGridCamOffset) {
    if (power <= 0.0) {
        return uvec4(0u);
    }
    vec3 gridPos = lightPosCamRel + lightGridCamOffset + vec3(64.0);
    uvec3 q = uvec3(clamp(round(gridPos * 256.0), 0.0, 65535.0));
    uint p = uint(clamp(round(power * 256.0), 1.0, 65535.0));
    return uvec4(q, p);
}

bool unpackResState(uvec4 raw, ivec3 originDeltaBlocks, vec3 lightGridCamOffset, out vec3 lightPosCamRel, out float power) {
    if (raw.w == 0u) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    ivec3 q = ivec3(raw.xyz) - originDeltaBlocks * 256;
    if (any(lessThan(q, ivec3(0))) || any(greaterThan(q, ivec3(65535)))) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    lightPosCamRel = vec3(q) * (1.0 / 256.0) - vec3(64.0) - lightGridCamOffset;
    power = float(raw.w) * (1.0 / 256.0);
    return true;
}

vec3 bounceReflectance(vec3 albedo) {
    float luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    vec3 neutralTint = mix(albedo, vec3(luma), 0.30);
    return clamp(neutralTint * 0.96 + vec3(0.025), vec3(0.04), vec3(0.78));
}

// Shared sky-exit shadow map test (matches evalSunShadowFast in diffuse_gi_dda.comp / irc_update.comp).
// Pass useSkyLightFallback = true in diffuse_gi_dda, false (with skyLight = 0.0) in irc_update.
float isPointLitInShadowMap(
    sampler2D shadowMapTex,
    mat4 shadowVP,
    int dimMode,
    float sunIntensity,
    vec3 camRelPos,
    vec3 hitNormal,
    float skyLight,
    bool useSkyLightFallback
) {
    if (dimMode != 0 || sunIntensity <= 0.001) {
        return 0.0;
    }
    vec4 sc = shadowVP * vec4(camRelPos + hitNormal * 0.06, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return useSkyLightFallback ? smoothstep(0.15, 0.70, skyLight) : 0.0;
    }
    float mapDepth = texture(shadowMapTex, suv).r;
    if (mapDepth >= 0.99999) {
        if (!useSkyLightFallback) {
            return 0.0;
        }
        if (skyLight < 0.15) {
            return smoothstep(0.05, 0.45, skyLight);
        }
    }
    return ((ndc.z - 0.00065) <= mapDepth) ? 1.0 : 0.0;
}

#endif

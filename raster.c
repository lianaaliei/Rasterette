/*
 * raster.c — a software 3D renderer written from scratch in plain C99.
 *
 * No graphics API, no libraries (only libm). Everything between "triangle" and
 * "PNG file" is implemented here:
 *
 *   - 4x4 matrices, look-at camera, perspective + orthographic projection
 *   - homogeneous near-plane clipping (Sutherland–Hodgman)
 *   - edge-function triangle rasterizer with perspective-correct interpolation
 *   - z-buffer, back-face culling
 *   - procedural meshes (sphere, cube, torus knot, floor) and an OBJ loader
 *   - per-pixel Blinn-Phong, procedural textures (checker, marble, wood, palette)
 *   - sky-gradient reflections with Fresnel, distance fog
 *   - shadow mapping (orthographic light, 5x5 PCF)
 *   - supersampling anti-aliasing, ACES tone mapping, gamma, vignette
 *   - a PNG encoder (stored deflate blocks, CRC32, Adler-32)
 *
 * Build:   gcc -O3 -march=native -o raster raster.c -lm
 * Run:     ./raster                        -> render.png (1280x720)
 *          ./raster -w 1920 -h 1080 -s 3   -> bigger, smoother
 *          ./raster --frames 60 -o spin    -> spin_000.png ... spin_059.png (turntable)
 *          ./raster --obj model.obj        -> replaces the torus knot with your OBJ
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PI 3.14159265358979f
#define NV 8              /* varyings per vertex: world pos(3), normal(3), uv(2) */
#define SM_RES 2048       /* shadow map resolution */
#define SM_RADIUS 8.0f    /* half-width of the orthographic shadow frustum */

/* ------------------------------------------------------------------ math */
typedef struct { float x, y, z; } V3;
typedef struct { float x, y, z, w; } V4;
typedef struct { float m[16]; } M4; /* row-major, column vectors: out = M * v */

static V3 v3(float x, float y, float z) { V3 r = {x, y, z}; return r; }
static V3 add(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static V3 sub(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static V3 mul(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static V3 vmul(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static float len(V3 a) { return sqrtf(dot(a, a)); }
static V3 norm(V3 a) { float l = len(a); return l > 0 ? mul(a, 1.0f / l) : a; }
static float clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float sat(float x) { return clampf(x, 0.0f, 1.0f); }
static float mixf(float a, float b, float t) { return a + (b - a) * t; }
static V3 mix3(V3 a, V3 b, float t) { return add(mul(a, 1.0f - t), mul(b, t)); }
static float smooth01(float a, float b, float x) {
    float t = sat((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static M4 m4_identity(void) {

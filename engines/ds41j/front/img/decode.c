#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Bounded-memory allocator for PNG + JPEG decoding via stb_image.h.
// Prevents decompression bombs from exhausting host RAM on DGX Spark / macOS.
static _Thread_local size_t g_budget = 0;

static void *bounded_malloc(size_t size) {
    if (size > g_budget) return NULL;
    g_budget -= size;
    return malloc(size);
}

static void *bounded_realloc_sized(void *ptr, size_t oldsz, size_t newsz) {
    if (!ptr) return bounded_malloc(newsz);
    if (newsz == 0) {
        free(ptr);
        return NULL;
    }
    if (newsz > oldsz) {
        size_t delta = newsz - oldsz;
        if (delta > g_budget) return NULL;
        g_budget -= delta;
    }
    return realloc(ptr, newsz);
}

static void bounded_free(void *ptr) {
    free(ptr);
}

#define STBI_MALLOC(sz)                  bounded_malloc(sz)
#define STBI_REALLOC_SIZED(p, old, nw)   bounded_realloc_sized((p), (old), (nw))
#define STBI_FREE(p)                     bounded_free(p)
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

int ds41_img_info(const unsigned char *data, int len, int *w, int *h, size_t budget) {
    if (!data || len <= 0 || !w || !h) return 0;
    g_budget = budget;
    int comp = 0;
    return stbi_info_from_memory(data, len, w, h, &comp);
}

int ds41_img_decode_rgb(
    const unsigned char *data,
    int len,
    unsigned char *dst_rgb,
    int expected_w,
    int expected_h,
    size_t budget
) {
    if (!data || len <= 0 || !dst_rgb || expected_w <= 0 || expected_h <= 0) return 0;
    g_budget = budget;
    int w = 0, h = 0, comp = 0;
    unsigned char *pixels = stbi_load_from_memory(data, len, &w, &h, &comp, 3);
    if (!pixels) return 0;
    if (w != expected_w || h != expected_h) {
        stbi_image_free(pixels);
        return 0;
    }
    const size_t nbytes = (size_t)w * (size_t)h * 3u;
    memcpy(dst_rgb, pixels, nbytes);
    stbi_image_free(pixels);
    return 1;
}

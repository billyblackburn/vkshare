/*
 * Minimal libgbm ABI declarations for the examples (Linux).
 * Avoids a build-time dependency on libgbm headers; link against libgbm.so.1.
 */
#ifndef VKSHARE_GBM_ABI_H
#define VKSHARE_GBM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct gbm_device;
struct gbm_bo;

struct gbm_device *gbm_create_device(int fd);
void gbm_device_destroy(struct gbm_device *gbm);
struct gbm_bo *gbm_bo_create_with_modifiers2(struct gbm_device *gbm, uint32_t width, uint32_t height,
                                             uint32_t format, const uint64_t *modifiers,
                                             unsigned int count, uint32_t flags);
uint32_t gbm_bo_get_stride(struct gbm_bo *bo);
uint32_t gbm_bo_get_offset(struct gbm_bo *bo, int plane);
uint64_t gbm_bo_get_modifier(struct gbm_bo *bo);
int gbm_bo_get_fd(struct gbm_bo *bo);
void gbm_bo_destroy(struct gbm_bo *bo);

#define GBM_BO_USE_RENDERING (1u << 2)

/* DRM fourcc format codes used by the examples. */
#define DRM_FORMAT_ABGR8888 0x34324241u /* fourcc('A','B','2','4') */
#define DRM_FORMAT_XBGR8888 0x34324258u /* fourcc('X','B','2','4') */
#define DRM_FORMAT_ARGB8888 0x34325241u /* fourcc('A','R','2','4') */
#define DRM_FORMAT_XRGB8888 0x34325258u /* fourcc('X','R','2','4') */

#ifdef __cplusplus
}
#endif

#endif /* VKSHARE_GBM_ABI_H */

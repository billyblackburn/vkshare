/*
 * vkshare — standard Vulkan external memory + external semaphore interop.
 *
 * This library attaches to an app-owned Vulkan device and creates or imports
 * shareable 2D images, shareable buffers, and external semaphores using existing
 * Vulkan extensions:
 *   - VK_KHR_external_memory_fd
 *   - VK_EXT_external_memory_dma_buf
 *   - VK_EXT_image_drm_format_modifier (DRM format modifier tiling)
 *   - VK_KHR_external_semaphore_fd
 *
 * The app keeps ownership of its VkInstance, VkPhysicalDevice, VkDevice,
 * queues, command buffers, layout transitions, and synchronization protocol.
 * vkshare never creates a Vulkan device or queue.
 */
#ifndef VKSHARE_H
#define VKSHARE_H

#include <vulkan/vulkan.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(VKSHARE_BUILDING)
#    define VKSHARE_API __declspec(dllexport)
#  else
#    define VKSHARE_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define VKSHARE_API __attribute__((visibility("default")))
#else
#  define VKSHARE_API
#endif

#define VKSHARE_DRM_MODIFIER_LINEAR 0ULL
#define VKSHARE_DRM_MODIFIER_AUTO UINT64_MAX
#define VKSHARE_INVALID_MEMORY_TYPE UINT32_MAX

/* Handle families supported by vkshare. SYNC_FD is for binary semaphores only. */
typedef enum vkshare_handle_type {
    VKSHARE_HANDLE_DMA_BUF = 0,
    VKSHARE_HANDLE_OPAQUE_FD = 1,
    VKSHARE_HANDLE_SYNC_FD = 2
} vkshare_handle_type_t;

/* Opaque context that wraps caller-owned Vulkan handles. */
typedef struct vkshare_device vkshare_device_t;

typedef struct vkshare_caps {
    VkBool32 external_memory_fd;        /* VK_KHR_external_memory_fd enabled */
    VkBool32 external_semaphore_fd;     /* VK_KHR_external_semaphore_fd enabled */
    VkBool32 external_memory_dma_buf;   /* VK_EXT_external_memory_dma_buf advertised */
    VkBool32 image_drm_format_modifier; /* DRM modifier tiling available */
    VkBool32 dma_buf_buffer_export;
    VkBool32 dma_buf_buffer_import;
    VkBool32 opaque_fd_buffer_export;
    VkBool32 opaque_fd_buffer_import;
    VkBool32 semaphore_opaque_fd_export;
    VkBool32 semaphore_opaque_fd_import;
    VkBool32 timeline_semaphore;        /* Vulkan 1.2 timeline feature supported */
    VkBool32 semaphore_sync_fd_export;
    VkBool32 semaphore_sync_fd_import;
} vkshare_caps_t;

/*
 * Parameters for a single-plane 2D shareable image (mipLevels=1, arrayLayers=1,
 * samples=1, exclusive sharing, initialLayout=VK_IMAGE_LAYOUT_UNDEFINED).
 *
 * tiling may be VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL, or
 * VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT (requires VK_EXT_image_drm_format_modifier).
 *
 * drm_modifier is used only when tiling is DRM_FORMAT_MODIFIER_EXT:
 *   - export: set VKSHARE_DRM_MODIFIER_AUTO to choose a supported single-plane
 *     modifier, or pass an explicit modifier
 *   - import/query: must be the explicit modifier exported by the producer
 *
 * memory_type_index may be VKSHARE_INVALID_MEMORY_TYPE to auto-select a compatible
 * memory type (preferring VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).
 */
typedef struct vkshare_image_info {
    uint32_t width;
    uint32_t height;
    VkFormat format;
    VkImageUsageFlags usage;
    VkImageTiling tiling;
    uint64_t drm_modifier;
    vkshare_handle_type_t handle_type;
    uint32_t memory_type_index;
    VkImageCreateFlags flags;
} vkshare_image_info_t;

/*
 * Resulting image. The VkImage and VkDeviceMemory are owned by this record and
 * released with vkshare_image_destroy().
 *
 * offset, size, and row_pitch describe subresource (mip 0, layer 0, plane 0)
 * for linear and DRM format modifier tiling; for OPTIMAL tiling offset=0,
 * row_pitch=0, and size=allocation_size.
 */
typedef struct vkshare_image {
    VkImage image;
    VkDeviceMemory memory;
    VkDeviceSize allocation_size;
    VkDeviceSize offset;
    VkDeviceSize size;
    VkDeviceSize row_pitch;
    VkFormat format;
    VkImageTiling tiling;
    uint64_t drm_modifier; /* modifier for DRM_FORMAT_MODIFIER_EXT tiling, else 0 */
    uint32_t width;
    uint32_t height;
    uint32_t memory_type_index;
} vkshare_image_t;

/*
 * Parameters for a shareable buffer (exclusive sharing).
 *
 * memory_type_index may be VKSHARE_INVALID_MEMORY_TYPE to auto-select a compatible
 * memory type (preferring VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).
 */
typedef struct vkshare_buffer_info {
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    vkshare_handle_type_t handle_type;
    uint32_t memory_type_index;
    VkBufferCreateFlags flags;
} vkshare_buffer_info_t;

/*
 * Resulting buffer. The VkBuffer and VkDeviceMemory are owned by this record and
 * released with vkshare_buffer_destroy().
 *
 * size is the requested logical buffer size; allocation_size is the backing
 * VkDeviceMemory allocation size reported by Vulkan memory requirements.
 * dedicated_allocation indicates whether VkMemoryDedicatedAllocateInfo was used
 * (useful for external consumers such as CUDA/ROCm).
 */
typedef struct vkshare_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
    VkDeviceSize allocation_size;
    VkBufferUsageFlags usage;
    uint32_t memory_type_index;
    VkBool32 dedicated_allocation;
} vkshare_buffer_t;

typedef struct vkshare_semaphore_info {
    vkshare_handle_type_t handle_type; /* OPAQUE_FD (binary/timeline) or SYNC_FD (binary only) */
    VkBool32 timeline;                 /* VK_FALSE = binary semaphore; must be VK_FALSE for SYNC_FD */
    uint64_t initial_value;            /* timeline only; import requires 0 */
} vkshare_semaphore_info_t;

typedef struct vkshare_semaphore {
    VkSemaphore semaphore;
    VkBool32 timeline;
    vkshare_handle_type_t handle_type;
} vkshare_semaphore_t;

/* Human-readable detail for the most recent failure on the calling thread. */
VKSHARE_API const char *vkshare_last_error(void);

/*
 * Attach to caller-owned Vulkan handles. Does not create/destroy instance,
 * physical device, or device; the caller must enable the relevant device
 * extensions before creating VkDevice.
 */
VKSHARE_API VkResult vkshare_device_create(VkInstance instance,
                                           VkPhysicalDevice physical_device,
                                           VkDevice device,
                                           vkshare_device_t **out_device);
VKSHARE_API void vkshare_device_destroy(vkshare_device_t *device);

/* Query advertised/usable interop capabilities for this device. */
VKSHARE_API VkResult vkshare_device_caps(const vkshare_device_t *device, vkshare_caps_t *out_caps);

/*
 * Query external memory feature bits for an image configuration.
 * Returns VK_SUCCESS with *out_features == 0 if Vulkan reports the combination
 * as unsupported; returns an error for invalid arguments, multi-plane DRM
 * modifiers, unresolved VKSHARE_DRM_MODIFIER_AUTO, or query failure.
 */
VKSHARE_API VkResult vkshare_query_image_support(const vkshare_device_t *device,
                                                 const vkshare_image_info_t *info,
                                                 VkExternalMemoryFeatureFlags *out_features);

/*
 * Find a DRM format modifier supported for format/usage/handle_type.
 * required_features defaults to EXPORTABLE|IMPORTABLE when 0. prefer_linear
 * tries modifier 0 first, then the driver-advertised list.
 */
VKSHARE_API VkResult vkshare_find_drm_modifier(const vkshare_device_t *device,
                                               VkFormat format,
                                               VkImageUsageFlags usage,
                                               vkshare_handle_type_t handle_type,
                                               VkExternalMemoryFeatureFlags required_features,
                                               VkBool32 prefer_linear,
                                               uint64_t *out_modifier);

/*
 * Create an exportable shareable image and export a Linux file descriptor.
 * On success the caller owns *out_fd (with FD_CLOEXEC set) and must close() it
 * when no longer needed.
 * VKSHARE_DRM_MODIFIER_AUTO is resolved before creation when DRM modifier tiling
 * is requested.
 */
VKSHARE_API VkResult vkshare_export_image(const vkshare_device_t *device,
                                          const vkshare_image_info_t *info,
                                          vkshare_image_t *out_image,
                                          int *out_fd);

/*
 * Import a Linux file descriptor into a shareable image on this device.
 * The fd is duplicated internally with FD_CLOEXEC; the caller retains ownership
 * of fd and may close it after this call returns. When fstat reports a positive
 * fd size smaller than the imported image's memory requirements, the import is
 * rejected with VK_ERROR_INVALID_EXTERNAL_HANDLE and a descriptive error.
 * out_image must be released with vkshare_image_destroy().
 */
VKSHARE_API VkResult vkshare_import_image(const vkshare_device_t *device,
                                          const vkshare_image_info_t *info,
                                          int fd,
                                          vkshare_image_t *out_image);

VKSHARE_API void vkshare_image_destroy(const vkshare_device_t *device, vkshare_image_t *image);

/*
 * Query external memory feature bits for a buffer configuration.
 * Returns VK_SUCCESS with *out_features == 0 if Vulkan reports the combination
 * as unsupported; returns an error for invalid arguments or unsupported flags.
 */
VKSHARE_API VkResult vkshare_query_buffer_support(const vkshare_device_t *device,
                                                  const vkshare_buffer_info_t *info,
                                                  VkExternalMemoryFeatureFlags *out_features);

/*
 * Create an exportable shareable buffer and export a Linux file descriptor.
 * On success the caller owns *out_fd (with FD_CLOEXEC set) and must close() it
 * when no longer needed.
 * out_buffer must be released with vkshare_buffer_destroy().
 */
VKSHARE_API VkResult vkshare_export_buffer(const vkshare_device_t *device,
                                           const vkshare_buffer_info_t *info,
                                           vkshare_buffer_t *out_buffer,
                                           int *out_fd);

/*
 * Import a Linux file descriptor into a shareable buffer on this device.
 * The fd is duplicated internally with FD_CLOEXEC; the caller retains ownership
 * of fd and may close it after this call returns. When fstat reports a positive
 * fd size smaller than the imported buffer's memory requirements, the import is
 * rejected with VK_ERROR_INVALID_EXTERNAL_HANDLE and a descriptive error.
 * out_buffer must be released with vkshare_buffer_destroy().
 */
VKSHARE_API VkResult vkshare_import_buffer(const vkshare_device_t *device,
                                           const vkshare_buffer_info_t *info,
                                           int fd,
                                           vkshare_buffer_t *out_buffer);

VKSHARE_API void vkshare_buffer_destroy(const vkshare_device_t *device, vkshare_buffer_t *buffer);

/*
 * Create an exportable external semaphore (OPAQUE_FD binary/timeline or SYNC_FD
 * binary) without exporting an fd yet. Required for SYNC_FD because Vulkan
 * requires a pending or completed queue signal before calling
 * vkshare_export_sync_fd(). Also valid for OPAQUE_FD.
 */
VKSHARE_API VkResult vkshare_create_semaphore(const vkshare_device_t *device,
                                              const vkshare_semaphore_info_t *info,
                                              vkshare_semaphore_t *out_semaphore);

/*
 * Create an exportable external semaphore (binary or timeline) and export an
 * OPAQUE_FD handle. On success the caller owns *out_fd (with FD_CLOEXEC set)
 * and must close() it or import it into another device.
 *
 * For SYNC_FD semaphores, use vkshare_create_semaphore() followed by
 * vkshare_export_sync_fd() after vkQueueSubmit(); passing VKSHARE_HANDLE_SYNC_FD
 * here fails loudly with VK_ERROR_FEATURE_NOT_PRESENT.
 */
VKSHARE_API VkResult vkshare_export_semaphore(const vkshare_device_t *device,
                                              const vkshare_semaphore_info_t *info,
                                              vkshare_semaphore_t *out_semaphore,
                                              int *out_fd);

/*
 * Export a one-shot Linux sync_file fd from a VKSHARE_HANDLE_SYNC_FD binary
 * semaphore after vkQueueSubmit(). Per Vulkan spec, *out_fd == -1 is valid
 * when the semaphore is already signaled; when *out_fd >= 0, FD_CLOEXEC is set
 * and the caller owns the fd. Exporting resets the semaphore to unsignaled.
 */
VKSHARE_API VkResult vkshare_export_sync_fd(const vkshare_device_t *device,
                                            const vkshare_semaphore_t *semaphore,
                                            int *out_fd);

/*
 * Temporarily import a SYNC_FD (VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) into an
 * existing binary vkshare_semaphore_t. When fd >= 0, the fd is duplicated
 * internally with FD_CLOEXEC and the caller retains ownership of fd. Passing
 * fd == -1 is valid per Vulkan spec and represents an already-signaled fence.
 */
VKSHARE_API VkResult vkshare_import_sync_fd(const vkshare_device_t *device,
                                            vkshare_semaphore_t *semaphore,
                                            int fd);

/*
 * Import an external semaphore payload into this device:
 *   - OPAQUE_FD: requires fd >= 0; permanent import (flags = 0).
 *   - SYNC_FD: binary only; accepts fd >= 0 or fd == -1 (already signaled);
 *     temporary import (VK_SEMAPHORE_IMPORT_TEMPORARY_BIT).
 *
 * When fd >= 0, the fd is duplicated internally with FD_CLOEXEC; the caller
 * retains ownership of fd. Imported semaphores are not exportable; destroy with
 * vkshare_semaphore_destroy().
 */
VKSHARE_API VkResult vkshare_import_semaphore(const vkshare_device_t *device,
                                              const vkshare_semaphore_info_t *info,
                                              int fd,
                                              vkshare_semaphore_t *out_semaphore);

VKSHARE_API void vkshare_semaphore_destroy(const vkshare_device_t *device,
                                           vkshare_semaphore_t *semaphore);

#ifdef __cplusplus
}
#endif

#endif /* VKSHARE_H */

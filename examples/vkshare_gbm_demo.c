/*
 * vkshare_gbm_demo — real GBM DMA-BUF producer imported into an app-owned
 * Vulkan device through vkshare.
 *
 * Allocates a headless GBM BO on a DRM render node, imports its DMA-BUF fd
 * into Vulkan using VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT and
 * vkshare_import_image(), writes a test pattern through Vulkan, reads it back,
 * and verifies the bytes. Skips cleanly when no DRM render node is available.
 *
 * Linux only; requires libgbm at runtime. The minimal GBM declarations below
 * avoid a build-time libgbm header dependency.
 */
#include "vkshare.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Minimal libgbm ABI (Linux). */
struct gbm_device;
struct gbm_bo;
extern struct gbm_device *gbm_create_device(int fd);
extern void gbm_device_destroy(struct gbm_device *gbm);
extern struct gbm_bo *gbm_bo_create_with_modifiers2(struct gbm_device *gbm, uint32_t width, uint32_t height,
                                                    uint32_t format, const uint64_t *modifiers,
                                                    unsigned int count, uint32_t flags);
extern uint32_t gbm_bo_get_stride(struct gbm_bo *bo);
extern uint64_t gbm_bo_get_modifier(struct gbm_bo *bo);
extern int gbm_bo_get_fd(struct gbm_bo *bo);
extern void gbm_bo_destroy(struct gbm_bo *bo);

#define GBM_BO_USE_RENDERING (1u << 2)
/* DRM_FORMAT_ABGR8888 = fourcc_code('A', 'B', '2', '4') = R8G8B8A8 bytes on LE. */
#define DEMO_DRM_FORMAT_ABGR8888 0x34324241u

#define DEMO_WIDTH 64u
#define DEMO_HEIGHT 64u
#define DEMO_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define DEMO_USAGE (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)

static int env_truthy(const char *name) {
    const char *value = getenv(name);
    return value && (strcmp(value, "1") == 0 || strcmp(value, "true") == 0 || strcmp(value, "TRUE") == 0);
}

static int open_render_node(char *path_out, size_t path_size) {
    const char *override = getenv("VKSHARE_DRM_RENDER_NODE");
    if (override && override[0]) {
        int fd = open(override, O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            snprintf(path_out, path_size, "%s", override);
            return fd;
        }
        return -1;
    }
    for (int i = 128; i < 136; ++i) {
        char path[64];
        snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            snprintf(path_out, path_size, "%s", path);
            return fd;
        }
    }
    return -1;
}

static int find_memory_type(const VkPhysicalDeviceMemoryProperties *properties, uint32_t type_bits,
                            VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) {
    int32_t fallback = -1;
    for (uint32_t i = 0; i < properties->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags flags = properties->memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            if ((flags & preferred) == preferred) {
                return (int)i;
            }
            if (fallback < 0) {
                fallback = (int32_t)i;
            }
        }
    }
    return fallback;
}

int main(void) {
    char render_path[64];
    int drm_fd = open_render_node(render_path, sizeof(render_path));
    if (drm_fd < 0) {
        if (env_truthy("VKSHARE_REQUIRE_GBM")) {
            fprintf(stderr, "GBM demo: no DRM render node available\n");
            return 1;
        }
        printf("[skip] GBM demo skipped: no DRM render node\n");
        return 0;
    }
    printf("[info] GBM render node: %s\n", render_path);
    int rc = 1;
    struct gbm_device *gbm = NULL;
    struct gbm_bo *bo = NULL;
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    void *staging_mapped = NULL;
    vkshare_device_t *share = NULL;
    vkshare_image_t imported = {0};
    int dma_fd = -1;

    gbm = gbm_create_device(drm_fd);
    if (!gbm) {
        fprintf(stderr, "gbm_create_device failed on %s\n", render_path);
        goto cleanup;
    }

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare-gbm-demo",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkResult r = vkCreateInstance(&instance_info, NULL, &instance);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)r);
        goto cleanup;
    }
    uint32_t device_count = 0;
    if (vkEnumeratePhysicalDevices(instance, &device_count, NULL) != VK_SUCCESS || device_count == 0) {
        fprintf(stderr, "no Vulkan physical device\n");
        goto cleanup;
    }
    VkPhysicalDevice *physical_devices = (VkPhysicalDevice *)calloc(device_count, sizeof(*physical_devices));
    if (!physical_devices) {
        goto cleanup;
    }
    vkEnumeratePhysicalDevices(instance, &device_count, physical_devices);
    VkPhysicalDevice physical_device = physical_devices[0];
    free(physical_devices);

    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, NULL);
    VkQueueFamilyProperties *families =
        (VkQueueFamilyProperties *)calloc(queue_family_count, sizeof(*families));
    if (!families) {
        goto cleanup;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, families);
    uint32_t queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < queue_family_count; ++i) {
        if (families[i].queueCount > 0 &&
            (families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0) {
            queue_family = i;
            break;
        }
    }
    free(families);
    if (queue_family == UINT32_MAX) {
        fprintf(stderr, "no graphics/compute queue family\n");
        goto cleanup;
    }

    const char *wanted[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    };
    const char *enabled[3];
    uint32_t enabled_count = 0;
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device, NULL, &ext_count, NULL);
    VkExtensionProperties *ext_props = (VkExtensionProperties *)calloc(ext_count, sizeof(*ext_props));
    if (!ext_props) {
        goto cleanup;
    }
    vkEnumerateDeviceExtensionProperties(physical_device, NULL, &ext_count, ext_props);
    for (size_t i = 0; i < sizeof(wanted) / sizeof(wanted[0]); ++i) {
        for (uint32_t j = 0; j < ext_count; ++j) {
            if (strcmp(ext_props[j].extensionName, wanted[i]) == 0) {
                enabled[enabled_count++] = wanted[i];
                break;
            }
        }
    }
    free(ext_props);
    if (enabled_count != 3) {
        if (env_truthy("VKSHARE_REQUIRE_GBM")) {
            fprintf(stderr, "GPU/driver lacks one of external_memory_fd, dma_buf, image_drm_format_modifier\n");
            goto cleanup;
        }
        printf("[skip] GBM demo skipped: Vulkan device lacks external-memory/dma-buf/DRM-modifier extensions\n");
        rc = 0;
        goto cleanup;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo device_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledExtensionCount = enabled_count,
        .ppEnabledExtensionNames = enabled,
    };
    r = vkCreateDevice(physical_device, &device_info, NULL, &device);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed: %d\n", (int)r);
        goto cleanup;
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    r = vkshare_device_create(instance, physical_device, device, &share);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_create failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    vkshare_caps_t caps;
    vkshare_device_caps(share, &caps);
    if (!caps.external_memory_fd || !caps.external_memory_dma_buf || !caps.image_drm_format_modifier) {
        if (env_truthy("VKSHARE_REQUIRE_GBM")) {
            fprintf(stderr, "vkshare caps do not expose DMA-BUF + DRM modifier import on this device\n");
            goto cleanup;
        }
        printf("[skip] GBM demo skipped: vkshare caps lack DMA-BUF/DRM-modifier import\n");
        rc = 0;
        goto cleanup;
    }

    uint64_t modifier = 0;
    r = vkshare_find_drm_modifier(share, DEMO_FORMAT, DEMO_USAGE, VKSHARE_HANDLE_DMA_BUF,
                                  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT, VK_TRUE, &modifier);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkshare_find_drm_modifier failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    printf("[info] GBM allocation format=ABGR8888 modifier=0x%llx\n", (unsigned long long)modifier);
    bo = gbm_bo_create_with_modifiers2(gbm, DEMO_WIDTH, DEMO_HEIGHT, DEMO_DRM_FORMAT_ABGR8888, &modifier, 1,
                                       GBM_BO_USE_RENDERING);
    if (!bo) {
        bo = gbm_bo_create_with_modifiers2(gbm, DEMO_WIDTH, DEMO_HEIGHT, DEMO_DRM_FORMAT_ABGR8888, &modifier, 1, 0);
    }
    if (!bo) {
        if (env_truthy("VKSHARE_REQUIRE_GBM")) {
            fprintf(stderr, "could not allocate a GBM BO with DMA-BUF modifiers\n");
            goto cleanup;
        }
        printf("[skip] GBM demo skipped: GBM could not allocate the requested format/modifier\n");
        rc = 0;
        goto cleanup;
    }
    uint64_t bo_modifier = gbm_bo_get_modifier(bo);
    uint32_t bo_stride = gbm_bo_get_stride(bo);
    dma_fd = gbm_bo_get_fd(bo);
    if (dma_fd < 0) {
        fprintf(stderr, "gbm_bo_get_fd failed: %s\n", strerror(errno));
        goto cleanup;
    }
    printf("[info] GBM BO exported fd=%d stride=%u modifier=0x%llx\n", dma_fd, bo_stride,
           (unsigned long long)bo_modifier);

    vkshare_image_info_t info = {
        .width = DEMO_WIDTH,
        .height = DEMO_HEIGHT,
        .format = DEMO_FORMAT,
        .usage = DEMO_USAGE,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .drm_modifier = bo_modifier,
        .handle_type = VKSHARE_HANDLE_DMA_BUF,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = 0,
    };
    r = vkshare_import_image(share, &info, dma_fd, &imported);
    close(dma_fd);
    dma_fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkshare_import_image(GBM fd) failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (imported.row_pitch != bo_stride) {
        fprintf(stderr, "metadata mismatch: GBM stride=%u, Vulkan row_pitch=%llu\n", bo_stride,
                (unsigned long long)imported.row_pitch);
        goto cleanup;
    }

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = queue_family,
    };
    if (vkCreateCommandPool(device, &pool_info, NULL, &command_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(device, &cmd_info, &command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    if (vkCreateFence(device, &fence_info, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }

    VkDeviceSize data_size = (VkDeviceSize)DEMO_WIDTH * DEMO_HEIGHT * 4u;
    VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = data_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    if (vkCreateBuffer(device, &buffer_info, NULL, &staging) != VK_SUCCESS) {
        goto cleanup;
    }
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, staging, &requirements);
    VkPhysicalDeviceMemoryProperties memory_properties;
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
    int memory_type = find_memory_type(&memory_properties, requirements.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type < 0) {
        goto cleanup;
    }
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = requirements.size,
        .memoryTypeIndex = (uint32_t)memory_type,
    };
    if (vkAllocateMemory(device, &allocate_info, NULL, &staging_memory) != VK_SUCCESS) {
        goto cleanup;
    }
    if (vkBindBufferMemory(device, staging, staging_memory, 0) != VK_SUCCESS) {
        goto cleanup;
    }
    if (vkMapMemory(device, staging_memory, 0, data_size, 0, &staging_mapped) != VK_SUCCESS) {
        goto cleanup;
    }
    uint8_t *bytes = (uint8_t *)staging_mapped;
    for (uint32_t y = 0; y < DEMO_HEIGHT; ++y) {
        for (uint32_t x = 0; x < DEMO_WIDTH; ++x) {
            uint8_t *p = bytes + ((size_t)y * DEMO_WIDTH + x) * 4u;
            p[0] = (uint8_t)(x * 3u + 5u);
            p[1] = (uint8_t)(y * 5u + 9u);
            p[2] = (uint8_t)(x + y * 2u);
            p[3] = 255u;
        }
    }
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = staging_memory,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(device, 1, &flush_range);

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
        goto cleanup;
    }
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = imported.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         NULL, 0, NULL, 1, &barrier);
    VkBufferImageCopy copy = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {DEMO_WIDTH, DEMO_HEIGHT, 1},
    };
    vkCmdCopyBufferToImage(command_buffer, staging, imported.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         NULL, 0, NULL, 1, &barrier);
    vkCmdCopyImageToBuffer(command_buffer, imported.image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &copy);
    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer,
    };
    if (vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        fprintf(stderr, "Vulkan copy through GBM-backed image failed\n");
        goto cleanup;
    }
    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = staging_memory,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(device, 1, &invalidate_range);
    size_t mismatches = 0;
    for (uint32_t y = 0; y < DEMO_HEIGHT; ++y) {
        for (uint32_t x = 0; x < DEMO_WIDTH; ++x) {
            const uint8_t *p = bytes + ((size_t)y * DEMO_WIDTH + x) * 4u;
            uint8_t expected[4] = {
                (uint8_t)(x * 3u + 5u),
                (uint8_t)(y * 5u + 9u),
                (uint8_t)(x + y * 2u),
                255u,
            };
            if (memcmp(p, expected, 4) != 0) {
                ++mismatches;
            }
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "GBM-backed image roundtrip mismatch: %zu pixel(s)\n", mismatches);
        goto cleanup;
    }
    printf("[ok] GBM DMA-BUF -> vkshare_import_image -> Vulkan roundtrip (%ux%u, stride=%u, modifier=0x%llx)\n",
           DEMO_WIDTH, DEMO_HEIGHT, bo_stride, (unsigned long long)bo_modifier);
    rc = 0;

cleanup:
    if (staging_mapped) {
        vkUnmapMemory(device, staging_memory);
    }
    if (staging) {
        vkDestroyBuffer(device, staging, NULL);
    }
    if (staging_memory) {
        vkFreeMemory(device, staging_memory, NULL);
    }
    if (fence) {
        vkDestroyFence(device, fence, NULL);
    }
    if (command_pool) {
        vkDestroyCommandPool(device, command_pool, NULL);
    }
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(share, &imported);
    }
    if (share) {
        vkshare_device_destroy(share);
    }
    if (device) {
        vkDestroyDevice(device, NULL);
    }
    if (instance) {
        vkDestroyInstance(instance, NULL);
    }
    if (dma_fd >= 0) {
        close(dma_fd);
    }
    if (bo) {
        gbm_bo_destroy(bo);
    }
    if (gbm) {
        gbm_device_destroy(gbm);
    }
    close(drm_fd);
    return rc;
}

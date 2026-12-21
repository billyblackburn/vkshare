/*
 * vkshare_wayland_demo — real Wayland + GBM consumer for vkshare.
 *
 * Allocates a GBM BO on a DRM render node, imports its DMA-BUF into an
 * app-owned Vulkan device through vkshare_import_image(), renders a pattern
 * into it with Vulkan, then presents the same buffer through a Wayland
 * xdg-shell window using zwp_linux_dmabuf_v1 and wl_buffer.
 *
 * This exercises the full ownership contract:
 *   GBM producer -> vkshare import -> Vulkan render -> Wayland compositor.
 *
 * Skips cleanly (exit 0) when no Wayland display, render node, or shared
 * format/modifier is available. Set VKSHARE_REQUIRE_WAYLAND=1 to fail instead.
 */
#include "vkshare.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <wayland-client.h>

#include "gbm_abi.h"
#include "wayland_protocols/linux-dmabuf-unstable-v1-client-protocol.h"
#include "wayland_protocols/xdg-shell-client-protocol.h"

#define DEMO_WIDTH 256u
#define DEMO_HEIGHT 256u
#define DEMO_USAGE (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
#define DRM_FORMAT_MOD_INVALID_VALUE 0x00ffffffffffffffULL
#define MAX_FM_PAIRS 512

typedef struct format_modifier {
    uint32_t format;
    uint64_t modifier;
} format_modifier_t;

typedef struct wayland_state {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct xdg_wm_base *wm_base;
    struct zwp_linux_dmabuf_v1 *dmabuf;
    uint32_t compositor_version;
    uint32_t dmabuf_version;

    struct wl_surface *surface;
    struct xdg_surface *xdg_surface;
    struct xdg_toplevel *toplevel;
    int configured;
    int closed;

    format_modifier_t pairs[MAX_FM_PAIRS];
    size_t pair_count;

    struct wl_buffer *buffer;
    int buffer_created;
    int buffer_failed;
    int buffer_released;
} wayland_state_t;

static int env_truthy(const char *name) {
    const char *value = getenv(name);
    return value && (strcmp(value, "1") == 0 || strcmp(value, "true") == 0 || strcmp(value, "TRUE") == 0);
}

static uint32_t min_u32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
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

static VkFormat vk_format_for_drm(uint32_t drm_format) {
    switch (drm_format) {
        case DRM_FORMAT_ABGR8888:
        case DRM_FORMAT_XBGR8888:
            return VK_FORMAT_R8G8B8A8_UNORM;
        case DRM_FORMAT_ARGB8888:
        case DRM_FORMAT_XRGB8888:
            return VK_FORMAT_B8G8R8A8_UNORM;
        default:
            return VK_FORMAT_UNDEFINED;
    }
}

static void dmabuf_format(void *data, struct zwp_linux_dmabuf_v1 *dmabuf, uint32_t format) {
    (void)data;
    (void)dmabuf;
    (void)format;
}

static void dmabuf_modifier(void *data, struct zwp_linux_dmabuf_v1 *dmabuf, uint32_t format,
                            uint32_t modifier_hi, uint32_t modifier_lo) {
    (void)dmabuf;
    wayland_state_t *state = (wayland_state_t *)data;
    if (state->pair_count >= MAX_FM_PAIRS) {
        return;
    }
    uint64_t modifier = ((uint64_t)modifier_hi << 32) | modifier_lo;
    if (modifier == DRM_FORMAT_MOD_INVALID_VALUE) {
        return;
    }
    state->pairs[state->pair_count].format = format;
    state->pairs[state->pair_count].modifier = modifier;
    ++state->pair_count;
}

static const struct zwp_linux_dmabuf_v1_listener dmabuf_listener = {
    .format = dmabuf_format,
    .modifier = dmabuf_modifier,
};

static void xdg_wm_base_ping(void *data, struct xdg_wm_base *wm_base, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(wm_base, serial);
}

static const struct xdg_wm_base_listener xdg_wm_base_listener = {
    .ping = xdg_wm_base_ping,
};

static void xdg_surface_configure(void *data, struct xdg_surface *xdg_surface, uint32_t serial) {
    wayland_state_t *state = (wayland_state_t *)data;
    xdg_surface_ack_configure(xdg_surface, serial);
    state->configured = 1;
}

static const struct xdg_surface_listener xdg_surface_listener = {
    .configure = xdg_surface_configure,
};

static void xdg_toplevel_configure(void *data, struct xdg_toplevel *toplevel, int32_t width, int32_t height,
                                   struct wl_array *states) {
    (void)data;
    (void)toplevel;
    (void)width;
    (void)height;
    (void)states;
}

static void xdg_toplevel_close(void *data, struct xdg_toplevel *toplevel) {
    (void)toplevel;
    ((wayland_state_t *)data)->closed = 1;
}

static const struct xdg_toplevel_listener xdg_toplevel_listener = {
    .configure = xdg_toplevel_configure,
    .close = xdg_toplevel_close,
};

static void registry_global(void *data, struct wl_registry *registry, uint32_t name, const char *interface,
                            uint32_t version) {
    wayland_state_t *state = (wayland_state_t *)data;
    if (strcmp(interface, wl_compositor_interface.name) == 0) {
        state->compositor_version = min_u32(version, 4);
        state->compositor = (struct wl_compositor *)wl_registry_bind(registry, name, &wl_compositor_interface,
                                                                     state->compositor_version);
    } else if (strcmp(interface, xdg_wm_base_interface.name) == 0) {
        state->wm_base = (struct xdg_wm_base *)wl_registry_bind(registry, name, &xdg_wm_base_interface, 1);
        xdg_wm_base_add_listener(state->wm_base, &xdg_wm_base_listener, state);
    } else if (strcmp(interface, zwp_linux_dmabuf_v1_interface.name) == 0) {
        state->dmabuf_version = min_u32(version, 3);
        state->dmabuf =
            (struct zwp_linux_dmabuf_v1 *)wl_registry_bind(registry, name, &zwp_linux_dmabuf_v1_interface,
                                                            state->dmabuf_version);
        if (state->dmabuf_version >= 3) {
            zwp_linux_dmabuf_v1_add_listener(state->dmabuf, &dmabuf_listener, state);
        }
    }
}

static void registry_global_remove(void *data, struct wl_registry *registry, uint32_t name) {
    (void)data;
    (void)registry;
    (void)name;
}

static const struct wl_registry_listener registry_listener = {
    .global = registry_global,
    .global_remove = registry_global_remove,
};

static void wl_surface_enter(void *data, struct wl_surface *surface, struct wl_output *output) {
    (void)data;
    (void)surface;
    (void)output;
}

static void wl_surface_leave(void *data, struct wl_surface *surface, struct wl_output *output) {
    (void)data;
    (void)surface;
    (void)output;
}

static const struct wl_surface_listener surface_listener = {
    .enter = wl_surface_enter,
    .leave = wl_surface_leave,
};

static void wl_buffer_release(void *data, struct wl_buffer *buffer) {
    (void)buffer;
    ((wayland_state_t *)data)->buffer_released = 1;
}

static const struct wl_buffer_listener wl_buffer_listener = {
    .release = wl_buffer_release,
};

static void params_created_full(void *data, struct zwp_linux_buffer_params_v1 *params, struct wl_buffer *buffer) {
    (void)params;
    wayland_state_t *state = (wayland_state_t *)data;
    state->buffer = buffer;
    state->buffer_created = 1;
    wl_buffer_add_listener(buffer, &wl_buffer_listener, state);
}

static void params_failed_full(void *data, struct zwp_linux_buffer_params_v1 *params) {
    (void)params;
    ((wayland_state_t *)data)->buffer_failed = 1;
}

static const struct zwp_linux_buffer_params_v1_listener params_listener_full = {
    .created = params_created_full,
    .failed = params_failed_full,
};

static int create_vulkan_context(VkInstance *out_instance, VkPhysicalDevice *out_physical, VkDevice *out_device,
                                 VkQueue *out_queue, uint32_t *out_queue_family, vkshare_device_t **out_share) {
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare-wayland-demo",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkResult r = vkCreateInstance(&instance_info, NULL, out_instance);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)r);
        return 1;
    }
    uint32_t device_count = 0;
    if (vkEnumeratePhysicalDevices(*out_instance, &device_count, NULL) != VK_SUCCESS || device_count == 0) {
        fprintf(stderr, "no Vulkan physical device\n");
        return 1;
    }
    VkPhysicalDevice *physicals = (VkPhysicalDevice *)calloc(device_count, sizeof(*physicals));
    if (!physicals) {
        return 1;
    }
    vkEnumeratePhysicalDevices(*out_instance, &device_count, physicals);
    *out_physical = physicals[0];
    free(physicals);

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(*out_physical, &family_count, NULL);
    VkQueueFamilyProperties *families = (VkQueueFamilyProperties *)calloc(family_count, sizeof(*families));
    if (!families) {
        return 1;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(*out_physical, &family_count, families);
    uint32_t queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; ++i) {
        if (families[i].queueCount > 0 &&
            (families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0) {
            queue_family = i;
            break;
        }
    }
    free(families);
    if (queue_family == UINT32_MAX) {
        fprintf(stderr, "no graphics/compute queue family\n");
        return 1;
    }
    *out_queue_family = queue_family;

    const char *wanted[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    };
    const char *enabled[3];
    uint32_t enabled_count = 0;
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(*out_physical, NULL, &ext_count, NULL);
    VkExtensionProperties *ext_props = (VkExtensionProperties *)calloc(ext_count, sizeof(*ext_props));
    if (!ext_props) {
        return 1;
    }
    vkEnumerateDeviceExtensionProperties(*out_physical, NULL, &ext_count, ext_props);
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
        return 1;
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
    r = vkCreateDevice(*out_physical, &device_info, NULL, out_device);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed: %d\n", (int)r);
        return 1;
    }
    vkGetDeviceQueue(*out_device, queue_family, 0, out_queue);
    r = vkshare_device_create(*out_instance, *out_physical, *out_device, out_share);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_create failed: %d (%s)\n", (int)r, vkshare_last_error());
        return 1;
    }
    return 0;
}

static int render_pattern_into_image(VkPhysicalDevice physical_device, VkDevice device, VkQueue queue,
                                     uint32_t queue_family, VkImage image) {
    int rc = 1;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    void *mapped = NULL;
    VkDeviceSize data_size = (VkDeviceSize)DEMO_WIDTH * DEMO_HEIGHT * 4u;

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = queue_family,
    };
    if (vkCreateCommandPool(device, &pool_info, NULL, &pool) != VK_SUCCESS) {
        goto cleanup;
    }
    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(device, &cmd_info, &cmd) != VK_SUCCESS) {
        goto cleanup;
    }
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    if (vkCreateFence(device, &fence_info, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }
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
    if (vkAllocateMemory(device, &allocate_info, NULL, &staging_memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, staging, staging_memory, 0) != VK_SUCCESS ||
        vkMapMemory(device, staging_memory, 0, data_size, 0, &mapped) != VK_SUCCESS) {
        goto cleanup;
    }
    uint8_t *bytes = (uint8_t *)mapped;
    for (uint32_t y = 0; y < DEMO_HEIGHT; ++y) {
        for (uint32_t x = 0; x < DEMO_WIDTH; ++x) {
            uint8_t *p = bytes + ((size_t)y * DEMO_WIDTH + x) * 4u;
            uint8_t wave = (uint8_t)((x * x + y * y) >> 4);
            p[0] = (uint8_t)(x * 3u + wave);
            p[1] = (uint8_t)(y * 5u + wave);
            p[2] = (uint8_t)(x + y * 2u + wave);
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
    if (vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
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
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0,
                         NULL, 1, &barrier);
    VkBufferImageCopy copy = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {DEMO_WIDTH, DEMO_HEIGHT, 1},
    };
    vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                         NULL, 1, &barrier);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        goto cleanup;
    }
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    if (vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (mapped) {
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
    if (pool) {
        vkDestroyCommandPool(device, pool, NULL);
    }
    return rc;
}

static int wait_until_configured(wayland_state_t *state) {
    while (!state->configured && !state->closed) {
        if (wl_display_dispatch(state->display) < 0) {
            fprintf(stderr, "Wayland dispatch failed while waiting for configure: %s\n", strerror(errno));
            return 1;
        }
    }
    return state->closed ? 1 : 0;
}

static int create_wl_buffer_from_bo(wayland_state_t *state, struct gbm_bo *bo, uint32_t drm_format, uint32_t width,
                                    uint32_t height) {
    int fd = gbm_bo_get_fd(bo);
    if (fd < 0) {
        fprintf(stderr, "gbm_bo_get_fd failed: %s\n", strerror(errno));
        return 1;
    }
    uint32_t stride = gbm_bo_get_stride(bo);
    uint32_t offset = gbm_bo_get_offset(bo, 0);
    uint64_t modifier = gbm_bo_get_modifier(bo);
    struct zwp_linux_buffer_params_v1 *params = zwp_linux_dmabuf_v1_create_params(state->dmabuf);
    if (!params) {
        close(fd);
        return 1;
    }
    zwp_linux_buffer_params_v1_add_listener(params, &params_listener_full, state);
    zwp_linux_buffer_params_v1_add(params, fd, 0, offset, stride, (uint32_t)(modifier >> 32),
                                   (uint32_t)(modifier & 0xffffffffu));
    close(fd);
    state->buffer = NULL;
    state->buffer_created = 0;
    state->buffer_failed = 0;
    state->buffer_released = 0;
    zwp_linux_buffer_params_v1_create(params, (int32_t)width, (int32_t)height, drm_format, 0);
    while (!state->buffer_created && !state->buffer_failed && !state->closed) {
        if (wl_display_dispatch(state->display) < 0) {
            fprintf(stderr, "Wayland dispatch failed while creating wl_buffer: %s\n", strerror(errno));
            zwp_linux_buffer_params_v1_destroy(params);
            return 1;
        }
    }
    zwp_linux_buffer_params_v1_destroy(params);
    if (state->buffer_failed || !state->buffer) {
        fprintf(stderr, "compositor rejected the dmabuf wl_buffer\n");
        return 1;
    }
    return 0;
}

static void drain_wayland_after_detach(wayland_state_t *state) {
    if (state->surface && state->compositor) {
        wl_surface_attach(state->surface, NULL, 0, 0);
        wl_surface_commit(state->surface);
        wl_display_roundtrip(state->display);
    }
}

int main(void) {
    int require = env_truthy("VKSHARE_REQUIRE_WAYLAND") || env_truthy("VKSHARE_REQUIRE_GBM");
    wayland_state_t state;
    memset(&state, 0, sizeof(state));
    int drm_fd = -1;
    int rc = 1;
    char render_path[64] = "";
    struct gbm_device *gbm = NULL;
    struct gbm_bo *bo = NULL;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    vkshare_device_t *share = NULL;
    vkshare_image_t imported = {0};
    uint32_t chosen_drm_format = 0;
    uint64_t chosen_modifier = 0;
    uint32_t chosen_stride = 0;
    uint32_t chosen_offset = 0;

    state.display = wl_display_connect(NULL);
    if (!state.display) {
        if (require) {
            fprintf(stderr, "Wayland demo: cannot connect to a Wayland display\n");
            return 1;
        }
        printf("[skip] Wayland demo skipped: no Wayland display available\n");
        return 0;
    }
    drm_fd = open_render_node(render_path, sizeof(render_path));
    if (drm_fd < 0) {
        if (require) {
            fprintf(stderr, "Wayland demo: no DRM render node available\n");
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: no DRM render node available\n");
        rc = 0;
        goto cleanup;
    }
    gbm = gbm_create_device(drm_fd);
    if (!gbm) {
        if (require) {
            fprintf(stderr, "Wayland demo: gbm_create_device failed on %s\n", render_path);
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: gbm_create_device failed\n");
        rc = 0;
        goto cleanup;
    }
    if (create_vulkan_context(&instance, &physical_device, &device, &queue, &queue_family, &share) != 0) {
        if (require) {
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: Vulkan external-memory/DRM-modifier support unavailable\n");
        rc = 0;
        goto cleanup;
    }
    vkshare_caps_t caps;
    vkshare_device_caps(share, &caps);
    if (!caps.external_memory_fd || !caps.external_memory_dma_buf || !caps.image_drm_format_modifier) {
        if (require) {
            fprintf(stderr, "Wayland demo: vkshare lacks DMA-BUF/DRM-modifier support\n");
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: vkshare lacks DMA-BUF/DRM-modifier support\n");
        rc = 0;
        goto cleanup;
    }

    state.registry = wl_display_get_registry(state.display);
    wl_registry_add_listener(state.registry, &registry_listener, &state);
    if (wl_display_roundtrip(state.display) < 0 || wl_display_roundtrip(state.display) < 0) {
        fprintf(stderr, "Wayland roundtrip failed: %s\n", strerror(errno));
        goto cleanup;
    }
    if (!state.compositor || !state.wm_base || !state.dmabuf || state.dmabuf_version < 3) {
        if (require) {
            fprintf(stderr, "Wayland demo: compositor lacks wl_compositor/xdg_wm_base/linux-dmabuf v3\n");
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: compositor lacks xdg-shell or linux-dmabuf v3\n");
        rc = 0;
        goto cleanup;
    }
    printf("[info] Wayland compositor ready (wl_compositor v%u, linux-dmabuf v%u, %zu format/modifier pairs)\n",
           state.compositor_version, state.dmabuf_version, state.pair_count);

    for (size_t i = 0; i < state.pair_count; ++i) {
        VkFormat vk_format = vk_format_for_drm(state.pairs[i].format);
        if (vk_format == VK_FORMAT_UNDEFINED) {
            continue;
        }
        vkshare_image_info_t info = {
            .width = DEMO_WIDTH,
            .height = DEMO_HEIGHT,
            .format = vk_format,
            .usage = DEMO_USAGE,
            .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            .drm_modifier = state.pairs[i].modifier,
            .handle_type = VKSHARE_HANDLE_DMA_BUF,
            .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
            .flags = 0,
        };
        VkExternalMemoryFeatureFlags features = 0;
        if (vkshare_query_image_support(share, &info, &features) != VK_SUCCESS ||
            (features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
            continue;
        }
        uint64_t modifier = state.pairs[i].modifier;
        struct gbm_bo *candidate = gbm_bo_create_with_modifiers2(
            gbm, DEMO_WIDTH, DEMO_HEIGHT, state.pairs[i].format, &modifier, 1, GBM_BO_USE_RENDERING);
        if (!candidate) {
            continue;
        }
        bo = candidate;
        chosen_drm_format = state.pairs[i].format;
        chosen_modifier = modifier;
        break;
    }
    if (!bo) {
        if (require) {
            fprintf(stderr, "Wayland demo: no compositor/GBM/Vulkan-shared format+modifier found\n");
            goto cleanup;
        }
        printf("[skip] Wayland demo skipped: no compositor/GBM/Vulkan-shared format+modifier\n");
        rc = 0;
        goto cleanup;
    }
    chosen_stride = gbm_bo_get_stride(bo);
    chosen_offset = gbm_bo_get_offset(bo, 0);
    VkFormat chosen_vk_format = vk_format_for_drm(chosen_drm_format);
    printf("[info] GBM BO: %ux%u drm_format=0x%x vk_format=%d modifier=0x%llx stride=%u offset=%u\n", DEMO_WIDTH,
           DEMO_HEIGHT, chosen_drm_format, (int)chosen_vk_format, (unsigned long long)chosen_modifier,
           chosen_stride, chosen_offset);

    int import_fd = gbm_bo_get_fd(bo);
    if (import_fd < 0) {
        fprintf(stderr, "Wayland demo: gbm_bo_get_fd failed: %s\n", strerror(errno));
        goto cleanup;
    }
    vkshare_image_info_t import_info = {
        .width = DEMO_WIDTH,
        .height = DEMO_HEIGHT,
        .format = chosen_vk_format,
        .usage = DEMO_USAGE,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .drm_modifier = chosen_modifier,
        .handle_type = VKSHARE_HANDLE_DMA_BUF,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = 0,
    };
    VkResult r = vkshare_import_image(share, &import_info, import_fd, &imported);
    close(import_fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "Wayland demo: vkshare_import_image(GBM fd) failed: %d (%s)\n", (int)r,
                vkshare_last_error());
        goto cleanup;
    }
    if (imported.row_pitch != chosen_stride) {
        fprintf(stderr, "Wayland demo: metadata mismatch: GBM stride=%u Vulkan row_pitch=%llu\n", chosen_stride,
                (unsigned long long)imported.row_pitch);
        goto cleanup;
    }
    if (render_pattern_into_image(physical_device, device, queue, queue_family, imported.image) != 0) {
        fprintf(stderr, "Wayland demo: Vulkan pattern render into GBM image failed\n");
        goto cleanup;
    }

    state.surface = wl_compositor_create_surface(state.compositor);
    if (!state.surface) {
        goto cleanup;
    }
    wl_surface_add_listener(state.surface, &surface_listener, &state);
    state.xdg_surface = xdg_wm_base_get_xdg_surface(state.wm_base, state.surface);
    xdg_surface_add_listener(state.xdg_surface, &xdg_surface_listener, &state);
    state.toplevel = xdg_surface_get_toplevel(state.xdg_surface);
    xdg_toplevel_add_listener(state.toplevel, &xdg_toplevel_listener, &state);
    xdg_toplevel_set_title(state.toplevel, "vkshare Wayland/GBM demo");
    xdg_toplevel_set_app_id(state.toplevel, "vkshare.wayland_demo");
    wl_surface_commit(state.surface);
    if (wait_until_configured(&state) != 0) {
        fprintf(stderr, "Wayland demo: window was not configured\n");
        goto cleanup;
    }
    if (create_wl_buffer_from_bo(&state, bo, chosen_drm_format, DEMO_WIDTH, DEMO_HEIGHT) != 0) {
        goto cleanup;
    }
    wl_surface_attach(state.surface, state.buffer, 0, 0);
    if (state.compositor_version >= 4) {
        wl_surface_damage_buffer(state.surface, 0, 0, (int32_t)DEMO_WIDTH, (int32_t)DEMO_HEIGHT);
    } else {
        wl_surface_damage(state.surface, 0, 0, (int32_t)DEMO_WIDTH, (int32_t)DEMO_HEIGHT);
    }
    wl_surface_commit(state.surface);
    if (wl_display_flush(state.display) < 0 && errno != EAGAIN) {
        fprintf(stderr, "Wayland flush failed: %s\n", strerror(errno));
        goto cleanup;
    }

    int duration_ms = 1500;
    const char *duration_env = getenv("VKSHARE_WAYLAND_MS");
    if (duration_env && duration_env[0]) {
        duration_ms = atoi(duration_env);
    }
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    while (!state.closed) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed_ms = (now.tv_sec - start.tv_sec) * 1000L + (now.tv_nsec - start.tv_nsec) / 1000000L;
        if (elapsed_ms >= duration_ms) {
            break;
        }
        if (wl_display_dispatch_pending(state.display) < 0) {
            fprintf(stderr, "Wayland dispatch failed: %s\n", strerror(errno));
            goto cleanup;
        }
        if (wl_display_flush(state.display) < 0 && errno != EAGAIN) {
            fprintf(stderr, "Wayland flush failed: %s\n", strerror(errno));
            goto cleanup;
        }
        struct pollfd pfd = {
            .fd = wl_display_get_fd(state.display),
            .events = POLLIN,
        };
        int remaining = (int)(duration_ms - elapsed_ms);
        if (remaining < 1) {
            remaining = 1;
        }
        int pr = poll(&pfd, 1, remaining);
        if (pr < 0 && errno == EINTR) {
            continue;
        }
        if (pr < 0) {
            fprintf(stderr, "poll on Wayland fd failed: %s\n", strerror(errno));
            goto cleanup;
        }
        if (pr > 0 && (pfd.revents & POLLIN) != 0) {
            if (wl_display_dispatch(state.display) < 0) {
                fprintf(stderr, "Wayland dispatch failed: %s\n", strerror(errno));
                goto cleanup;
            }
        }
    }

    drain_wayland_after_detach(&state);
    printf("[ok] Wayland/GBM demo: displayed %ux%u via xdg-shell + linux-dmabuf (format=0x%x modifier=0x%llx stride=%u released=%d)\n",
           DEMO_WIDTH, DEMO_HEIGHT, chosen_drm_format, (unsigned long long)chosen_modifier, chosen_stride,
           state.buffer_released);
    rc = 0;

cleanup:
    if (state.xdg_surface) {
        if (state.toplevel) {
            xdg_toplevel_destroy(state.toplevel);
        }
        xdg_surface_destroy(state.xdg_surface);
    }
    if (state.surface) {
        wl_surface_destroy(state.surface);
    }
    if (state.buffer) {
        wl_buffer_destroy(state.buffer);
    }
    if (state.dmabuf) {
        zwp_linux_dmabuf_v1_destroy(state.dmabuf);
    }
    if (state.wm_base) {
        xdg_wm_base_destroy(state.wm_base);
    }
    if (state.compositor) {
        wl_compositor_destroy(state.compositor);
    }
    if (state.registry) {
        wl_registry_destroy(state.registry);
    }
    if (state.display) {
        wl_display_flush(state.display);
        wl_display_disconnect(state.display);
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
    if (bo) {
        gbm_bo_destroy(bo);
    }
    if (gbm) {
        gbm_device_destroy(gbm);
    }
    if (drm_fd >= 0) {
        close(drm_fd);
    }
    return rc;
}

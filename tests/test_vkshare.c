/*
 * Headless end-to-end test for vkshare.
 *
 * Creates two logical VkDevices on the first suitable physical device, then:
 *   - exports a shareable image from device A and imports it on device B
 *   - copies a pattern through the shared image and verifies exact contents
 *   - exercises an external OPAQUE_FD semaphore when supported
 *   - verifies capability queries and loud error paths
 *
 * Works on native GPUs (RADV/NVIDIA) and Mesa Lavapipe. Set
 * VKSHARE_REQUIRE_INTEROP=1 to fail instead of skipping when no shareable
 * image configuration is available.
 */
#include "vkshare.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TEST_WIDTH 64u
#define TEST_HEIGHT 64u
#define TEST_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define TEST_USAGE (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)

typedef struct app_device {
    VkPhysicalDevice physical_device;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkDevice device;
    VkQueue queue;
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    VkFence fence;
    vkshare_device_t *share;
} app_device_t;

typedef struct staging_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize size;
} staging_buffer_t;

static int env_truthy(const char *name) {
    const char *v = getenv(name);
    return v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "TRUE") == 0);
}

static int begin_command(VkCommandBuffer cmd, const char *what) {
    VkResult r = vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
                                                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                            });
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer (%s) failed: %d\n", what, (int)r);
        return 1;
    }
    return 0;
}

static int wait_fence(VkDevice device, VkFence fence, const char *what) {
    VkResult r = vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkWaitForFences (%s) failed: %d\n", what, (int)r);
        return 1;
    }
    return 0;
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *properties,
                                 uint32_t type_bits,
                                 VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred) {
    int32_t fallback = -1;
    for (uint32_t i = 0; i < properties->memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags flags = properties->memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            if ((flags & preferred) == preferred) {
                return i;
            }
            if (fallback < 0) {
                fallback = (int32_t)i;
            }
        }
    }
    return fallback >= 0 ? (uint32_t)fallback : UINT32_MAX;
}

static int create_staging_buffer(app_device_t *app, VkDeviceSize size, staging_buffer_t *out) {
    memset(out, 0, sizeof(*out));
    out->size = size;
    VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(app->device, &buffer_info, NULL, &out->buffer);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateBuffer failed: %d\n", (int)r);
        return 1;
    }
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(app->device, out->buffer, &requirements);
    uint32_t memory_type = find_memory_type(&app->memory_properties, requirements.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == UINT32_MAX) {
        fprintf(stderr, "no host-visible memory type for staging buffer\n");
        vkDestroyBuffer(app->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return 1;
    }
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type,
    };
    r = vkAllocateMemory(app->device, &allocate_info, NULL, &out->memory);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory (staging) failed: %d\n", (int)r);
        vkDestroyBuffer(app->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return 1;
    }
    r = vkBindBufferMemory(app->device, out->buffer, out->memory, 0);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkBindBufferMemory failed: %d\n", (int)r);
        vkFreeMemory(app->device, out->memory, NULL);
        vkDestroyBuffer(app->device, out->buffer, NULL);
        memset(out, 0, sizeof(*out));
        return 1;
    }
    r = vkMapMemory(app->device, out->memory, 0, size, 0, &out->mapped);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkMapMemory failed: %d\n", (int)r);
        vkDestroyBuffer(app->device, out->buffer, NULL);
        vkFreeMemory(app->device, out->memory, NULL);
        memset(out, 0, sizeof(*out));
        return 1;
    }
    return 0;
}

static void destroy_staging_buffer(app_device_t *app, staging_buffer_t *staging) {
    if (staging->mapped) {
        vkUnmapMemory(app->device, staging->memory);
    }
    if (staging->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(app->device, staging->buffer, NULL);
    }
    if (staging->memory != VK_NULL_HANDLE) {
        vkFreeMemory(app->device, staging->memory, NULL);
    }
    memset(staging, 0, sizeof(*staging));
}

static void fill_pattern(uint8_t *bytes, uint32_t width, uint32_t height) {
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t *p = bytes + ((size_t)y * width + x) * 4u;
            p[0] = (uint8_t)(x * 3u + 7u);
            p[1] = (uint8_t)(y * 5u + 11u);
            p[2] = (uint8_t)(x * 2u + y * 3u);
            p[3] = 255u;
        }
    }
}

static size_t count_pattern_mismatches(const uint8_t *bytes, uint32_t width, uint32_t height) {
    size_t mismatches = 0;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t *p = (uint8_t *)bytes + ((size_t)y * width + x) * 4u;
            uint8_t expected[4] = {
                (uint8_t)(x * 3u + 7u),
                (uint8_t)(y * 5u + 11u),
                (uint8_t)(x * 2u + y * 3u),
                255u,
            };
            if (memcmp(p, expected, 4) != 0) {
                ++mismatches;
            }
        }
    }
    return mismatches;
}

static int create_instance(VkInstance *out_instance) {
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare-test",
        .pEngineName = "vkshare",
        .apiVersion = VK_API_VERSION_1_2,
    };
    const char *layers[1];
    uint32_t layer_count = 0;
    if (env_truthy("VKSHARE_VALIDATION")) {
        const char *wanted = "VK_LAYER_KHRONOS_validation";
        uint32_t available = 0;
        if (vkEnumerateInstanceLayerProperties(&available, NULL) == VK_SUCCESS) {
            VkLayerProperties *props = (VkLayerProperties *)calloc(available, sizeof(*props));
            if (props) {
                if (vkEnumerateInstanceLayerProperties(&available, props) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < available; ++i) {
                        if (strcmp(props[i].layerName, wanted) == 0) {
                            layers[0] = wanted;
                            layer_count = 1;
                            break;
                        }
                    }
                }
                free(props);
            }
        }
        if (layer_count == 0) {
            fprintf(stderr, "VKSHARE_VALIDATION=1 but %s is not available (set VK_ADD_LAYER_PATH)\n", wanted);
            return 1;
        }
    }
    VkInstanceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = layer_count,
        .ppEnabledLayerNames = layer_count ? layers : NULL,
    };
    VkResult r = vkCreateInstance(&create_info, NULL, out_instance);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)r);
        return 1;
    }
    if (layer_count) {
        printf("[info] validation layer enabled: %s\n", layers[0]);
    }
    return 0;
}

static int pick_physical_device(VkInstance instance, VkPhysicalDevice *out_phys, uint32_t *out_queue_family) {
    uint32_t count = 0;
    VkResult r = vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (r != VK_SUCCESS || count == 0) {
        fprintf(stderr, "no Vulkan physical devices found\n");
        return 1;
    }
    VkPhysicalDevice *devices = (VkPhysicalDevice *)calloc(count, sizeof(*devices));
    if (!devices) {
        return 1;
    }
    r = vkEnumeratePhysicalDevices(instance, &count, devices);
    if (r != VK_SUCCESS) {
        free(devices);
        fprintf(stderr, "vkEnumeratePhysicalDevices failed: %d\n", (int)r);
        return 1;
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count, NULL);
        VkQueueFamilyProperties *families = (VkQueueFamilyProperties *)calloc(family_count, sizeof(*families));
        if (!families) {
            continue;
        }
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count, families);
        uint32_t chosen = UINT32_MAX;
        for (uint32_t f = 0; f < family_count; ++f) {
            if (families[f].queueCount > 0 &&
                (families[f].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0) {
                chosen = f;
                break;
            }
        }
        if (chosen == UINT32_MAX) {
            for (uint32_t f = 0; f < family_count; ++f) {
                if (families[f].queueCount > 0 && (families[f].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) {
                    chosen = f;
                    break;
                }
            }
        }
        free(families);
        if (chosen != UINT32_MAX) {
            *out_phys = devices[i];
            *out_queue_family = chosen;
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(devices[i], &props);
            printf("[info] device: %s (API %u.%u.%u, queue family %u)\n", props.deviceName,
                   VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                   VK_VERSION_PATCH(props.apiVersion), chosen);
            free(devices);
            return 0;
        }
    }
    free(devices);
    fprintf(stderr, "no physical device with a usable queue family found\n");
    return 1;
}

static uint32_t count_device_extensions(VkPhysicalDevice physical_device) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical_device, NULL, &count, NULL) != VK_SUCCESS) {
        return 0;
    }
    return count;
}

static int device_has_extension(VkPhysicalDevice physical_device, const char *name) {
    uint32_t count = count_device_extensions(physical_device);
    if (count == 0) {
        return 0;
    }
    VkExtensionProperties *props = (VkExtensionProperties *)calloc(count, sizeof(*props));
    if (!props) {
        return 0;
    }
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(physical_device, NULL, &count, props) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(props[i].extensionName, name) == 0) {
                found = 1;
                break;
            }
        }
    }
    free(props);
    return found;
}

static int create_app_device(VkInstance instance, VkPhysicalDevice physical_device, uint32_t queue_family,
                             const char *label, app_device_t *out) {
    memset(out, 0, sizeof(*out));
    out->physical_device = physical_device;
    vkGetPhysicalDeviceMemoryProperties(physical_device, &out->memory_properties);

    const char *wanted_extensions[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    };
    const char *enabled[4];
    uint32_t enabled_count = 0;
    for (size_t i = 0; i < sizeof(wanted_extensions) / sizeof(wanted_extensions[0]); ++i) {
        if (device_has_extension(physical_device, wanted_extensions[i])) {
            enabled[enabled_count++] = wanted_extensions[i];
        }
    }
    printf("[info] %s enabling %u device extension(s)\n", label, enabled_count);

    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_supported = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    };
    VkPhysicalDeviceFeatures2 features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &timeline_supported,
    };
    vkGetPhysicalDeviceFeatures2(physical_device, &features);
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .timelineSemaphore = timeline_supported.timelineSemaphore,
    };

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo device_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = timeline_supported.timelineSemaphore ? &timeline_enable : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .enabledExtensionCount = enabled_count,
        .ppEnabledExtensionNames = enabled_count ? enabled : NULL,
    };
    VkResult r = vkCreateDevice(physical_device, &device_info, NULL, &out->device);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice (%s) failed: %d\n", label, (int)r);
        return 1;
    }
    vkGetDeviceQueue(out->device, queue_family, 0, &out->queue);

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue_family,
    };
    r = vkCreateCommandPool(out->device, &pool_info, NULL, &out->command_pool);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateCommandPool (%s) failed: %d\n", label, (int)r);
        return 1;
    }
    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = out->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    r = vkAllocateCommandBuffers(out->device, &cmd_info, &out->command_buffer);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateCommandBuffers (%s) failed: %d\n", label, (int)r);
        return 1;
    }
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    r = vkCreateFence(out->device, &fence_info, NULL, &out->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateFence (%s) failed: %d\n", label, (int)r);
        return 1;
    }
    r = vkshare_device_create(instance, physical_device, out->device, &out->share);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_create (%s) failed: %d (%s)\n", label, (int)r,
                vkshare_last_error());
        return 1;
    }
    return 0;
}

static void destroy_app_device(app_device_t *app) {
    if (app->share) {
        vkshare_device_destroy(app->share);
        app->share = NULL;
    }
    if (app->device != VK_NULL_HANDLE) {
        if (app->fence != VK_NULL_HANDLE) {
            vkDestroyFence(app->device, app->fence, NULL);
        }
        if (app->command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(app->device, app->command_pool, NULL);
        }
        vkDestroyDevice(app->device, NULL);
    }
    memset(app, 0, sizeof(*app));
}

static int run_image_roundtrip(app_device_t *a, app_device_t *b,
                               const vkshare_image_info_t *export_info, int use_semaphores,
                               const char *config_label) {
    int rc = 1;
    vkshare_image_t exported = {0};
    vkshare_image_t imported = {0};
    staging_buffer_t upload = {0};
    staging_buffer_t download = {0};
    vkshare_semaphore_t sem_a = {0};
    vkshare_semaphore_t sem_b = {0};
    int image_fd = -1;
    int sem_fd = -1;
    VkResult r;

    r = vkshare_export_image(a->share, export_info, &exported, &image_fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkshare_export_image failed: %d (%s)\n", config_label, (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (exported.image == VK_NULL_HANDLE || exported.memory == VK_NULL_HANDLE || image_fd < 0) {
        fprintf(stderr, "[%s] export returned invalid handles/fd\n", config_label);
        goto cleanup;
    }
    if (export_info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        export_info->drm_modifier != VKSHARE_DRM_MODIFIER_AUTO &&
        exported.drm_modifier != export_info->drm_modifier) {
        fprintf(stderr, "[%s] exported modifier 0x%llx != requested 0x%llx\n", config_label,
                (unsigned long long)exported.drm_modifier,
                (unsigned long long)export_info->drm_modifier);
        goto cleanup;
    }
    if (export_info->tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        exported.drm_modifier != 0) {
        fprintf(stderr, "[%s] unexpected non-zero modifier 0x%llx for non-modifier tiling\n", config_label,
                (unsigned long long)exported.drm_modifier);
        goto cleanup;
    }
    if (export_info->tiling != VK_IMAGE_TILING_OPTIMAL &&
        (exported.row_pitch < (VkDeviceSize)TEST_WIDTH * 4u || exported.size == 0)) {
        fprintf(stderr, "[%s] invalid layout metadata: offset=%llu size=%llu row_pitch=%llu\n", config_label,
                (unsigned long long)exported.offset, (unsigned long long)exported.size,
                (unsigned long long)exported.row_pitch);
        goto cleanup;
    }

    vkshare_image_info_t import_info = *export_info;
    if (import_info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        import_info.drm_modifier = exported.drm_modifier;
    }
    r = vkshare_import_image(b->share, &import_info, image_fd, &imported);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkshare_import_image failed: %d (%s)\n", config_label, (int)r, vkshare_last_error());
        goto cleanup;
    }
    close(image_fd);
    image_fd = -1;
    if (imported.image == VK_NULL_HANDLE || imported.memory == VK_NULL_HANDLE) {
        fprintf(stderr, "[%s] import returned invalid handles\n", config_label);
        goto cleanup;
    }
    if (export_info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        imported.drm_modifier != exported.drm_modifier) {
        fprintf(stderr, "[%s] imported modifier 0x%llx != exported 0x%llx\n", config_label,
                (unsigned long long)imported.drm_modifier, (unsigned long long)exported.drm_modifier);
        goto cleanup;
    }

    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    if (create_staging_buffer(a, data_size, &upload) != 0 ||
        create_staging_buffer(b, data_size, &download) != 0) {
        goto cleanup;
    }
    fill_pattern((uint8_t *)upload.mapped, TEST_WIDTH, TEST_HEIGHT);
    memset(download.mapped, 0, (size_t)data_size);
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = upload.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(a->device, 1, &flush_range);

    if (use_semaphores) {
        vkshare_semaphore_info_t sem_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_export_semaphore(a->share, &sem_info, &sem_a, &sem_fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[%s] vkshare_export_semaphore failed: %d (%s)\n", config_label, (int)r,
                    vkshare_last_error());
            goto cleanup;
        }
        r = vkshare_import_semaphore(b->share, &sem_info, sem_fd, &sem_b);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[%s] vkshare_import_semaphore failed: %d (%s)\n", config_label, (int)r,
                    vkshare_last_error());
            goto cleanup;
        }
        close(sem_fd);
        sem_fd = -1;
    }

    r = vkResetCommandPool(a->device, a->command_pool, 0);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkResetCommandPool(A) failed: %d\n", (int)r);
        goto cleanup;
    }
    r = vkResetCommandPool(b->device, b->command_pool, 0);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkResetCommandPool(B) failed: %d\n", (int)r);
        goto cleanup;
    }
    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);

    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    VkBufferImageCopy copy_region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
    };

    VkCommandBuffer cmd_a = a->command_buffer;
    VkCommandBuffer cmd_b = b->command_buffer;
    if (begin_command(cmd_a, "A record") != 0) {
        goto cleanup;
    }
    VkImageMemoryBarrier barrier_a = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = exported.image,
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(cmd_a, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL,
                         0, NULL, 1, &barrier_a);
    vkCmdCopyBufferToImage(cmd_a, upload.buffer, exported.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy_region);
    r = vkEndCommandBuffer(cmd_a);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer(A) failed: %d\n", (int)r);
        goto cleanup;
    }

    if (begin_command(cmd_b, "B record") != 0) {
        goto cleanup;
    }
    VkImageMemoryBarrier barrier_b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = imported.image,
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(cmd_b, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL,
                         0, NULL, 1, &barrier_b);
    vkCmdCopyImageToBuffer(cmd_b, imported.image, VK_IMAGE_LAYOUT_GENERAL, download.buffer, 1, &copy_region);
    r = vkEndCommandBuffer(cmd_b);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer(B) failed: %d\n", (int)r);
        goto cleanup;
    }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit_a = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 0,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd_a,
        .signalSemaphoreCount = use_semaphores ? 1u : 0u,
        .pSignalSemaphores = use_semaphores ? &sem_a.semaphore : NULL,
    };
    VkSubmitInfo submit_b = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = use_semaphores ? 1u : 0u,
        .pWaitSemaphores = use_semaphores ? &sem_b.semaphore : NULL,
        .pWaitDstStageMask = use_semaphores ? &wait_stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd_b,
    };

    r = vkQueueSubmit(a->queue, 1, &submit_a, a->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit(A) failed: %d\n", (int)r);
        goto cleanup;
    }
    if (!use_semaphores) {
        if (wait_fence(a->device, a->fence, "A upload") != 0) {
            goto cleanup;
        }
    }
    r = vkQueueSubmit(b->queue, 1, &submit_b, b->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit(B) failed: %d\n", (int)r);
        goto cleanup;
    }
    if (use_semaphores && wait_fence(a->device, a->fence, "A upload") != 0) {
        goto cleanup;
    }
    if (wait_fence(b->device, b->fence, "B download") != 0) {
        goto cleanup;
    }

    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = download.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b->device, 1, &invalidate_range);
    size_t mismatches = count_pattern_mismatches((const uint8_t *)download.mapped, TEST_WIDTH, TEST_HEIGHT);
    if (mismatches != 0) {
        const uint8_t *got = (const uint8_t *)download.mapped;
        fprintf(stderr,
                "[%s] roundtrip pattern mismatch: %zu pixel(s); first bytes: "
                "got=[%u,%u,%u,%u] expected=[7,11,0,255]; modifier=0x%llx "
                "exported(offset=%llu size=%llu pitch=%llu allocation=%llu memory_type=%u) "
                "imported(offset=%llu size=%llu pitch=%llu allocation=%llu memory_type=%u)\n",
                config_label, mismatches, got[0], got[1], got[2], got[3],
                (unsigned long long)exported.drm_modifier,
                (unsigned long long)exported.offset, (unsigned long long)exported.size,
                (unsigned long long)exported.row_pitch, (unsigned long long)exported.allocation_size,
                exported.memory_type_index,
                (unsigned long long)imported.offset, (unsigned long long)imported.size,
                (unsigned long long)imported.row_pitch, (unsigned long long)imported.allocation_size,
                imported.memory_type_index);
        goto cleanup;
    }

    printf("[ok] %s image: tiling=%d modifier=0x%llx handle_type=%d pitch=%llu size=%llu sync=%s\n",
           config_label, (int)exported.tiling, (unsigned long long)exported.drm_modifier,
           (int)export_info->handle_type, (unsigned long long)exported.row_pitch,
           (unsigned long long)exported.size, use_semaphores ? "opaque-fd-semaphore" : "host-fence");
    rc = 0;

cleanup:
    if (sem_fd >= 0) {
        close(sem_fd);
    }
    if (image_fd >= 0) {
        close(image_fd);
    }
    if (sem_a.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(a->share, &sem_a);
    }
    if (sem_b.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(b->share, &sem_b);
    }
    destroy_staging_buffer(b, &download);
    destroy_staging_buffer(a, &upload);
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(b->share, &imported);
    }
    if (exported.image != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(a->share, &exported);
    }
    return rc;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkInstance instance = VK_NULL_HANDLE;
    app_device_t a = {0};
    app_device_t b = {0};
    int rc = 1;

    if (create_instance(&instance) != 0) {
        goto cleanup;
    }
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (pick_physical_device(instance, &physical_device, &queue_family) != 0) {
        goto cleanup;
    }
    if (create_app_device(instance, physical_device, queue_family, "device A", &a) != 0) {
        goto cleanup;
    }
    if (create_app_device(instance, physical_device, queue_family, "device B", &b) != 0) {
        goto cleanup;
    }

    vkshare_caps_t caps_a = {0};
    vkshare_caps_t caps_b = {0};
    if (vkshare_device_caps(a.share, &caps_a) != VK_SUCCESS || vkshare_device_caps(b.share, &caps_b) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_caps failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    printf("[info] caps: ext_mem_fd=%u ext_sem_fd=%u dma_buf=%u drm_modifier=%u "
           "sem_opaque(export=%u import=%u) timeline=%u\n",
           caps_a.external_memory_fd, caps_a.external_semaphore_fd, caps_a.external_memory_dma_buf,
           caps_a.image_drm_format_modifier, caps_a.semaphore_opaque_fd_export,
           caps_a.semaphore_opaque_fd_import, caps_a.timeline_semaphore);

    if (!caps_a.external_memory_fd || !caps_b.external_memory_fd) {
        if (env_truthy("VKSHARE_REQUIRE_INTEROP")) {
            fprintf(stderr, "VKSHARE_REQUIRE_INTEROP=1 but VK_KHR_external_memory_fd is not enabled\n");
            goto cleanup;
        }
        printf("[skip] interop image tests skipped: VK_KHR_external_memory_fd not enabled\n");
        rc = 0;
        goto cleanup;
    }

    vkshare_image_info_t base_info = {
        .width = TEST_WIDTH,
        .height = TEST_HEIGHT,
        .format = TEST_FORMAT,
        .usage = TEST_USAGE,
        .tiling = VK_IMAGE_TILING_LINEAR,
        .drm_modifier = 0,
        .handle_type = VKSHARE_HANDLE_DMA_BUF,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = 0,
    };

    vkshare_image_info_t configs[3];
    const char *labels[3];
    int config_count = 0;

    if (caps_a.image_drm_format_modifier && caps_a.external_memory_dma_buf) {
        uint64_t linear_pref = 0;
        VkResult fr = vkshare_find_drm_modifier(a.share, TEST_FORMAT, TEST_USAGE, VKSHARE_HANDLE_DMA_BUF,
                                               VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                                   VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
                                               VK_TRUE, &linear_pref);
        if (fr == VK_SUCCESS) {
            vkshare_image_info_t info = base_info;
            info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
            info.drm_modifier = VKSHARE_DRM_MODIFIER_AUTO;
            configs[config_count] = info;
            labels[config_count] = "drm-modifier-auto";
            ++config_count;

            uint64_t other = 0;
            if (vkshare_find_drm_modifier(a.share, TEST_FORMAT, TEST_USAGE, VKSHARE_HANDLE_DMA_BUF,
                                          VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                              VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
                                          VK_FALSE, &other) == VK_SUCCESS &&
                other != linear_pref) {
                info.drm_modifier = other;
                configs[config_count] = info;
                labels[config_count] = "drm-modifier-tiled";
                ++config_count;
            }
        }
    }

    VkExternalMemoryFeatureFlags features = 0;
    if (config_count == 0) {
        vkshare_image_info_t linear_dmabuf = base_info;
        if (vkshare_query_image_support(a.share, &linear_dmabuf, &features) == VK_SUCCESS &&
            (features & (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) ==
                (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
            configs[config_count] = linear_dmabuf;
            labels[config_count] = "linear-dmabuf";
            ++config_count;
        }
    }
    if (config_count == 0) {
        vkshare_image_info_t linear_opaque = base_info;
        linear_opaque.handle_type = VKSHARE_HANDLE_OPAQUE_FD;
        if (vkshare_query_image_support(a.share, &linear_opaque, &features) == VK_SUCCESS &&
            (features & (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) ==
                (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
            configs[config_count] = linear_opaque;
            labels[config_count] = "linear-opaque-fd";
            ++config_count;
        }
    }

    if (config_count == 0) {
        if (env_truthy("VKSHARE_REQUIRE_INTEROP")) {
            fprintf(stderr, "VKSHARE_REQUIRE_INTEROP=1 but no exportable/importable image configuration was found\n");
            goto cleanup;
        }
        printf("[skip] no supported shareable image configuration on this device\n");
        rc = 0;
        goto cleanup;
    }

    int use_semaphores = caps_a.semaphore_opaque_fd_export && caps_a.semaphore_opaque_fd_import &&
                         caps_b.semaphore_opaque_fd_export && caps_b.semaphore_opaque_fd_import;
    for (int i = 0; i < config_count; ++i) {
        if (run_image_roundtrip(&a, &b, &configs[i], use_semaphores, labels[i]) != 0) {
            goto cleanup;
        }
    }

    if (use_semaphores && caps_a.timeline_semaphore && caps_b.timeline_semaphore) {
        vkshare_semaphore_info_t timeline_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_TRUE,
            .initial_value = 0,
        };
        vkshare_semaphore_t timeline_a = {0};
        vkshare_semaphore_t timeline_b = {0};
        int timeline_fd = -1;
        VkResult tr = vkshare_export_semaphore(a.share, &timeline_info, &timeline_a, &timeline_fd);
        if (tr != VK_SUCCESS) {
            fprintf(stderr, "timeline vkshare_export_semaphore failed: %d (%s)\n", (int)tr, vkshare_last_error());
            goto cleanup;
        }
        tr = vkshare_import_semaphore(b.share, &timeline_info, timeline_fd, &timeline_b);
        close(timeline_fd);
        if (tr != VK_SUCCESS) {
            vkshare_semaphore_destroy(a.share, &timeline_a);
            fprintf(stderr, "timeline vkshare_import_semaphore failed: %d (%s)\n", (int)tr, vkshare_last_error());
            goto cleanup;
        }
        VkSemaphoreSignalInfo signal_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = timeline_a.semaphore,
            .value = 1,
        };
        VkResult signal_result = vkSignalSemaphore(a.device, &signal_info);
        uint64_t wait_value = 1;
        VkSemaphoreWaitInfo wait_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &timeline_b.semaphore,
            .pValues = &wait_value,
        };
        VkResult wait_result = vkWaitSemaphores(b.device, &wait_info, 1000000000ULL);
        vkshare_semaphore_destroy(a.share, &timeline_a);
        vkshare_semaphore_destroy(b.share, &timeline_b);
        if (signal_result != VK_SUCCESS || wait_result != VK_SUCCESS) {
            fprintf(stderr, "timeline external semaphore signal/wait failed: signal=%d wait=%d\n",
                    (int)signal_result, (int)wait_result);
            goto cleanup;
        }
        printf("[ok] timeline external semaphore export/import/signal/wait\n");
    }

    /* Loud error paths. */
    {
        if (caps_a.image_drm_format_modifier && caps_a.external_memory_dma_buf) {
            VkDrmFormatModifierPropertiesListEXT modifier_list = {
                .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
            };
            VkFormatProperties2 format_properties = {
                .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                .pNext = &modifier_list,
            };
            vkGetPhysicalDeviceFormatProperties2(physical_device, TEST_FORMAT, &format_properties);
            uint32_t modifier_count = modifier_list.drmFormatModifierCount;
            if (modifier_count > 0) {
                VkDrmFormatModifierPropertiesEXT *modifiers =
                    (VkDrmFormatModifierPropertiesEXT *)calloc(modifier_count, sizeof(*modifiers));
                if (modifiers) {
                    modifier_list.drmFormatModifierCount = modifier_count;
                    modifier_list.pDrmFormatModifierProperties = modifiers;
                    memset(&format_properties, 0, sizeof(format_properties));
                    format_properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
                    format_properties.pNext = &modifier_list;
                    vkGetPhysicalDeviceFormatProperties2(physical_device, TEST_FORMAT, &format_properties);
                    for (uint32_t i = 0; i < modifier_list.drmFormatModifierCount; ++i) {
                        if (modifiers[i].drmFormatModifierPlaneCount <= 1) {
                            continue;
                        }
                        vkshare_image_info_t multi_info = base_info;
                        multi_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
                        multi_info.drm_modifier = modifiers[i].drmFormatModifier;
                        vkshare_image_t bad_image = {0};
                        int bad_fd = -1;
                        VkResult br = vkshare_export_image(a.share, &multi_info, &bad_image, &bad_fd);
                        if (br != VK_ERROR_FORMAT_NOT_SUPPORTED || vkshare_last_error()[0] == '\0') {
                            fprintf(stderr, "expected multi-plane DRM modifier export to fail loudly\n");
                            free(modifiers);
                            goto cleanup;
                        }
                        if (bad_fd >= 0) {
                            close(bad_fd);
                        }
                        printf("[ok] multi-plane DRM modifier rejected\n");
                        break;
                    }
                    free(modifiers);
                }
            }
        }

        vkshare_semaphore_info_t bad_sem = {
            .handle_type = VKSHARE_HANDLE_DMA_BUF,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        vkshare_semaphore_t bad = {0};
        int bad_fd = -1;
        if (vkshare_export_semaphore(a.share, &bad_sem, &bad, &bad_fd) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected DMA_BUF semaphore export to fail loudly\n");
            goto cleanup;
        }
        vkshare_image_t bad_image = {0};
        if (vkshare_import_image(b.share, &base_info, -1, &bad_image) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected import with fd=-1 to fail loudly\n");
            goto cleanup;
        }
        vkshare_image_info_t zero = base_info;
        zero.width = 0;
        VkExternalMemoryFeatureFlags f = 0;
        if (vkshare_query_image_support(a.share, &zero, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected zero-width query to fail loudly\n");
            goto cleanup;
        }
        uint64_t mod = 0;
        if (vkshare_find_drm_modifier(a.share, VK_FORMAT_UNDEFINED, TEST_USAGE, VKSHARE_HANDLE_DMA_BUF, 0,
                                      VK_TRUE, &mod) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected undefined-format modifier lookup to fail loudly\n");
            goto cleanup;
        }
        printf("[ok] loud error paths\n");
    }

    printf("vkshare test PASSED\n");
    rc = 0;

cleanup:
    destroy_app_device(&b);
    destroy_app_device(&a);
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, NULL);
    }
    return rc;
}

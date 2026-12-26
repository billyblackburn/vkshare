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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#define TEST_WIDTH 64u
#define TEST_HEIGHT 64u
#define TEST_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define TEST_USAGE (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
#define TEST_BUFFER_SIZE 65536u
#define TEST_BUFFER_USAGE (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)

static int g_validation_errors = 0;
static VkDebugUtilsMessengerEXT g_debug_messenger = VK_NULL_HANDLE;
static VkInstance g_debug_instance = VK_NULL_HANDLE;
static PFN_vkDestroyDebugUtilsMessengerEXT g_destroy_debug_messenger = NULL;

static VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *user_data) {
    (void)type;
    (void)user_data;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++g_validation_errors;
        fprintf(stderr, "[validation error] %s\n", data->pMessage ? data->pMessage : "(null)");
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        fprintf(stderr, "[validation warning] %s\n", data->pMessage ? data->pMessage : "(null)");
    }
    return VK_FALSE;
}

static int check_validation_clean(const char *where) {
    if (g_validation_errors != 0) {
        fprintf(stderr, "%s: %d validation error(s) reported\n", where, g_validation_errors);
        return 1;
    }
    return 0;
}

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

static void fill_pattern_variant(uint8_t *bytes, uint32_t width, uint32_t height, uint32_t seed) {
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t *p = bytes + ((size_t)y * width + x) * 4u;
            p[0] = (uint8_t)(x * 3u + 7u + seed * 17u);
            p[1] = (uint8_t)(y * 5u + 11u + seed * 29u);
            p[2] = (uint8_t)(x * 2u + y * 3u + seed * 43u);
            p[3] = 255u;
        }
    }
}

static void fill_pattern(uint8_t *bytes, uint32_t width, uint32_t height) {
    fill_pattern_variant(bytes, width, height, 0);
}

static size_t count_pattern_mismatches_variant(const uint8_t *bytes, uint32_t width, uint32_t height,
                                               uint32_t seed) {
    size_t mismatches = 0;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t *p = (uint8_t *)bytes + ((size_t)y * width + x) * 4u;
            uint8_t expected[4] = {
                (uint8_t)(x * 3u + 7u + seed * 17u),
                (uint8_t)(y * 5u + 11u + seed * 29u),
                (uint8_t)(x * 2u + y * 3u + seed * 43u),
                255u,
            };
            if (memcmp(p, expected, 4) != 0) {
                ++mismatches;
            }
        }
    }
    return mismatches;
}

static size_t count_pattern_mismatches(const uint8_t *bytes, uint32_t width, uint32_t height) {
    return count_pattern_mismatches_variant(bytes, width, height, 0);
}

static void fill_buffer_pattern(uint8_t *bytes, size_t size, uint32_t seed) {
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = (uint8_t)((i * 37u + seed * 53u + 13u) ^ (i >> 8));
    }
}

static size_t count_buffer_pattern_mismatches(const uint8_t *bytes, size_t size, uint32_t seed) {
    size_t mismatches = 0;
    for (size_t i = 0; i < size; ++i) {
        uint8_t expected = (uint8_t)((i * 37u + seed * 53u + 13u) ^ (i >> 8));
        if (bytes[i] != expected) {
            ++mismatches;
        }
    }
    return mismatches;
}

static int count_open_fds(void) {
    DIR *dir = opendir("/proc/self/fd");
    if (!dir) {
        return -1;
    }
    int count = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        ++count;
    }
    closedir(dir);
    /* The directory's own fd was included in the listing. */
    return count - 1;
}

static int require_cloexec(int fd, const char *what) {
    errno = 0;
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0 || (flags & FD_CLOEXEC) == 0) {
        fprintf(stderr, "%s fd %d is not FD_CLOEXEC (flags=0x%x, errno=%d)\n", what, fd, flags, errno);
        return 1;
    }
    return 0;
}

static int has_instance_extension_from(const char *layer_name, const char *name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(layer_name, &count, NULL) != VK_SUCCESS || count == 0) {
        return 0;
    }
    VkExtensionProperties *props = (VkExtensionProperties *)calloc(count, sizeof(*props));
    if (!props) {
        return 0;
    }
    int found = 0;
    if (vkEnumerateInstanceExtensionProperties(layer_name, &count, props) == VK_SUCCESS) {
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

static int has_instance_extension(const char *layer_name, const char *name) {
    return has_instance_extension_from(NULL, name) || has_instance_extension_from(layer_name, name);
}

static int create_instance(VkInstance *out_instance) {
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare-test",
        .pEngineName = "vkshare",
        .apiVersion = VK_API_VERSION_1_2,
    };
    const char *layers[1];
    const char *extensions[2];
    uint32_t layer_count = 0;
    uint32_t extension_count = 0;
    VkValidationFeaturesEXT validation_features = {
        .sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
    };
    VkValidationFeatureEnableEXT enabled_features[1] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
    };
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
        if (!has_instance_extension(wanted, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) ||
            !has_instance_extension(wanted, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            fprintf(stderr, "VKSHARE_VALIDATION=1 but validation-features/debug-utils instance extensions are missing\n");
            return 1;
        }
        extensions[extension_count++] = VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME;
        extensions[extension_count++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        validation_features.enabledValidationFeatureCount = 1;
        validation_features.pEnabledValidationFeatures = enabled_features;
    }
    VkInstanceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = layer_count ? &validation_features : NULL,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = layer_count,
        .ppEnabledLayerNames = layer_count ? layers : NULL,
        .enabledExtensionCount = extension_count,
        .ppEnabledExtensionNames = extension_count ? extensions : NULL,
    };
    VkResult r = vkCreateInstance(&create_info, NULL, out_instance);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)r);
        return 1;
    }
    if (layer_count) {
        PFN_vkCreateDebugUtilsMessengerEXT create_messenger =
            (PFN_vkCreateDebugUtilsMessengerEXT)(void (*)(void))vkGetInstanceProcAddr(*out_instance,
                                                                                      "vkCreateDebugUtilsMessengerEXT");
        g_destroy_debug_messenger = (PFN_vkDestroyDebugUtilsMessengerEXT)(void (*)(void))vkGetInstanceProcAddr(
            *out_instance, "vkDestroyDebugUtilsMessengerEXT");
        if (!create_messenger || !g_destroy_debug_messenger) {
            fprintf(stderr, "could not resolve debug utils messenger functions\n");
            vkDestroyInstance(*out_instance, NULL);
            *out_instance = VK_NULL_HANDLE;
            return 1;
        }
        VkDebugUtilsMessengerCreateInfoEXT messenger_info = {
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debug_callback,
        };
        r = create_messenger(*out_instance, &messenger_info, NULL, &g_debug_messenger);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "vkCreateDebugUtilsMessengerEXT failed: %d\n", (int)r);
            vkDestroyInstance(*out_instance, NULL);
            *out_instance = VK_NULL_HANDLE;
            return 1;
        }
        g_debug_instance = *out_instance;
        printf("[info] validation layer enabled: %s (synchronization validation on)\n", layers[0]);
    }
    return 0;
}

static void destroy_instance(VkInstance instance) {
    if (g_debug_messenger != VK_NULL_HANDLE && g_destroy_debug_messenger && instance == g_debug_instance) {
        g_destroy_debug_messenger(instance, g_debug_messenger, NULL);
    }
    g_debug_messenger = VK_NULL_HANDLE;
    g_debug_instance = VK_NULL_HANDLE;
    g_destroy_debug_messenger = NULL;
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, NULL);
    }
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

#define PINGPONG_ITERS 4

static vkshare_image_info_t default_image_info(void) {
    vkshare_image_info_t info = {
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
    return info;
}

static int select_image_configs(const vkshare_device_t *share, const vkshare_caps_t *caps,
                                vkshare_image_info_t configs[3], const char *labels[3], int *out_count) {
    vkshare_image_info_t base_info = default_image_info();
    int count = 0;
    const VkExternalMemoryFeatureFlags both =
        VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;

    if (caps->image_drm_format_modifier && caps->external_memory_dma_buf) {
        uint64_t linear_pref = 0;
        VkResult fr = vkshare_find_drm_modifier(share, TEST_FORMAT, TEST_USAGE, VKSHARE_HANDLE_DMA_BUF, both,
                                               VK_TRUE, &linear_pref);
        if (fr == VK_SUCCESS) {
            vkshare_image_info_t info = base_info;
            info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
            info.drm_modifier = VKSHARE_DRM_MODIFIER_AUTO;
            configs[count] = info;
            labels[count] = "drm-modifier-auto";
            ++count;

            uint64_t other = 0;
            if (vkshare_find_drm_modifier(share, TEST_FORMAT, TEST_USAGE, VKSHARE_HANDLE_DMA_BUF, both, VK_FALSE,
                                          &other) == VK_SUCCESS &&
                other != linear_pref) {
                info.drm_modifier = other;
                configs[count] = info;
                labels[count] = "drm-modifier-tiled";
                ++count;
            }
        }
    }

    VkExternalMemoryFeatureFlags features = 0;
    if (count == 0) {
        vkshare_image_info_t linear_dmabuf = base_info;
        if (vkshare_query_image_support(share, &linear_dmabuf, &features) == VK_SUCCESS &&
            (features & both) == both) {
            configs[count] = linear_dmabuf;
            labels[count] = "linear-dmabuf";
            ++count;
        }
    }
    if (count == 0) {
        vkshare_image_info_t linear_opaque = base_info;
        linear_opaque.handle_type = VKSHARE_HANDLE_OPAQUE_FD;
        if (vkshare_query_image_support(share, &linear_opaque, &features) == VK_SUCCESS &&
            (features & both) == both) {
            configs[count] = linear_opaque;
            labels[count] = "linear-opaque-fd";
            ++count;
        }
    }
    *out_count = count;
    return 0;
}

static VkResult export_import_image_pair(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config,
                                         vkshare_image_t *exported, vkshare_image_t *imported) {
    int fd = -1;
    VkResult r = vkshare_export_image(a->share, config, exported, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "export failed: %d (%s)\n", (int)r, vkshare_last_error());
        return r;
    }
    if (require_cloexec(fd, "exported image") != 0) {
        close(fd);
        vkshare_image_destroy(a->share, exported);
        memset(exported, 0, sizeof(*exported));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    vkshare_image_info_t info = *config;
    if (info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        info.drm_modifier = exported->drm_modifier;
    }
    r = vkshare_import_image(b->share, &info, fd, imported);
    close(fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "import failed: %d (%s)\n", (int)r, vkshare_last_error());
        vkshare_image_destroy(a->share, exported);
        memset(exported, 0, sizeof(*exported));
        return r;
    }
    return VK_SUCCESS;
}

static int run_pingpong(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config, int timeline) {
    const char *mode = timeline ? "timeline" : "binary";
    int rc = 1;
    int queues_used = 0;
    vkshare_image_t exported = {0};
    vkshare_image_t imported = {0};
    staging_buffer_t up = {0};
    staging_buffer_t down = {0};
    vkshare_semaphore_t ab_a = {0};
    vkshare_semaphore_t ab_b = {0};
    vkshare_semaphore_t ba_b = {0};
    vkshare_semaphore_t ba_a = {0};
    VkCommandBuffer cmds_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_b[PINGPONG_ITERS] = {0};
    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    VkDeviceSize total_size = data_size * PINGPONG_ITERS;
    VkResult r;

    r = export_import_image_pair(a, b, config, &exported, &imported);
    if (r != VK_SUCCESS) {
        return 1;
    }
    if (create_staging_buffer(a, total_size, &up) != 0 || create_staging_buffer(b, total_size, &down) != 0) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        fill_pattern_variant((uint8_t *)up.mapped + (size_t)i * data_size, TEST_WIDTH, TEST_HEIGHT, i);
    }
    memset(down.mapped, 0, (size_t)total_size);
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(a->device, 1, &flush_range);

    vkshare_semaphore_info_t si = {
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .timeline = timeline ? VK_TRUE : VK_FALSE,
        .initial_value = 0,
    };
    int fd = -1;
    r = vkshare_export_semaphore(a->share, &si, &ab_a, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] export A->B semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(fd, "exported semaphore") != 0) {
        close(fd);
        goto cleanup;
    }
    r = vkshare_import_semaphore(b->share, &si, fd, &ab_b);
    close(fd);
    fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] import A->B semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    r = vkshare_export_semaphore(b->share, &si, &ba_b, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] export B->A semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(fd, "exported semaphore") != 0) {
        close(fd);
        goto cleanup;
    }
    r = vkshare_import_semaphore(a->share, &si, fd, &ba_a);
    close(fd);
    fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] import B->A semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = PINGPONG_ITERS,
    };
    r = vkAllocateCommandBuffers(a->device, &cmd_info, cmds_a);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] allocate commands A failed: %d\n", mode, (int)r);
        goto cleanup;
    }
    cmd_info.commandPool = b->command_pool;
    r = vkAllocateCommandBuffers(b->device, &cmd_info, cmds_b);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "pingpong[%s] allocate commands B failed: %d\n", mode, (int)r);
        goto cleanup;
    }

    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkBufferImageCopy copy = {
            .bufferOffset = data_size * i,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
        };
        r = vkBeginCommandBuffer(cmds_a[i], &(VkCommandBufferBeginInfo){
                                                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              });
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] begin A[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
        VkImageMemoryBarrier barrier_a = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = i == 0 ? 0 : VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = i == 0 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = exported.image,
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmds_a[i], i == 0 ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &barrier_a);
        vkCmdCopyBufferToImage(cmds_a[i], up.buffer, exported.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        r = vkEndCommandBuffer(cmds_a[i]);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] end A[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }

        r = vkBeginCommandBuffer(cmds_b[i], &(VkCommandBufferBeginInfo){
                                                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              });
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] begin B[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
        if (i == 0) {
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
            vkCmdPipelineBarrier(cmds_b[i], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                 NULL, 0, NULL, 1, &barrier_b);
        }
        vkCmdCopyImageToBuffer(cmds_b[i], imported.image, VK_IMAGE_LAYOUT_GENERAL, down.buffer, 1, &copy);
        r = vkEndCommandBuffer(cmds_b[i]);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] end B[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
    }

    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        uint64_t wait_value = i;
        uint64_t signal_value = (uint64_t)i + 1;
        VkTimelineSemaphoreSubmitInfo timeline_a = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = i > 0 ? 1u : 0u,
            .pWaitSemaphoreValues = i > 0 ? &wait_value : NULL,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = &signal_value,
        };
        VkSubmitInfo submit_a = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = timeline ? &timeline_a : NULL,
            .waitSemaphoreCount = i > 0 ? 1u : 0u,
            .pWaitSemaphores = i > 0 ? &ba_a.semaphore : NULL,
            .pWaitDstStageMask = i > 0 ? &wait_stage : NULL,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_a[i],
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &ab_a.semaphore,
        };
        queues_used = 1;
        r = vkQueueSubmit(a->queue, 1, &submit_a, i == PINGPONG_ITERS - 1 ? a->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] submit A[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }

        uint64_t b_wait_value = (uint64_t)i + 1;
        uint64_t b_signal_value = (uint64_t)i + 1;
        int b_signal = i < PINGPONG_ITERS - 1;
        VkTimelineSemaphoreSubmitInfo timeline_b = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = 1,
            .pWaitSemaphoreValues = &b_wait_value,
            .signalSemaphoreValueCount = b_signal ? 1u : 0u,
            .pSignalSemaphoreValues = b_signal ? &b_signal_value : NULL,
        };
        VkSubmitInfo submit_b = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = timeline ? &timeline_b : NULL,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ab_b.semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_b[i],
            .signalSemaphoreCount = b_signal ? 1u : 0u,
            .pSignalSemaphores = b_signal ? &ba_b.semaphore : NULL,
        };
        r = vkQueueSubmit(b->queue, 1, &submit_b, i == PINGPONG_ITERS - 1 ? b->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pingpong[%s] submit B[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
    }
    if (wait_fence(a->device, a->fence, "pingpong A") != 0 || wait_fence(b->device, b->fence, "pingpong B") != 0) {
        goto cleanup;
    }
    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b->device, 1, &invalidate_range);
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        const uint8_t *got = (const uint8_t *)down.mapped + (size_t)i * data_size;
        size_t mismatch = count_pattern_mismatches_variant(got, TEST_WIDTH, TEST_HEIGHT, i);
        if (mismatch != 0) {
            fprintf(stderr, "pingpong[%s] iteration %u mismatch: %zu pixel(s)\n", mode, i, mismatch);
            goto cleanup;
        }
    }
    printf("[ok] %s semaphore ping-pong (%u GPU passes, no vkDeviceWaitIdle)\n", mode, PINGPONG_ITERS);
    rc = 0;

cleanup:
    if (fd >= 0) {
        close(fd);
    }
    if (queues_used && rc != 0) {
        vkQueueWaitIdle(a->queue);
        vkQueueWaitIdle(b->queue);
    }
    if (cmds_a[0] != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(a->device, a->command_pool, PINGPONG_ITERS, cmds_a);
    }
    if (cmds_b[0] != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(b->device, b->command_pool, PINGPONG_ITERS, cmds_b);
    }
    if (ab_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ab_a);
    if (ab_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ab_b);
    if (ba_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ba_b);
    if (ba_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ba_a);
    destroy_staging_buffer(b, &down);
    destroy_staging_buffer(a, &up);
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(b->share, &imported);
    }
    if (exported.image != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(a->share, &exported);
    }
    return rc;
}

static int one_export_import_cycle(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config,
                                   int include_semaphore) {
    vkshare_image_t exported = {0};
    vkshare_image_t imported = {0};
    int fd = -1;
    int rc = 0;
    VkResult r = vkshare_export_image(a->share, config, &exported, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "stress export image failed: %d (%s)\n", (int)r, vkshare_last_error());
        return 1;
    }
    vkshare_image_info_t info = *config;
    if (info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        info.drm_modifier = exported.drm_modifier;
    }
    r = vkshare_import_image(b->share, &info, fd, &imported);
    close(fd);
    fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "stress import image failed: %d (%s)\n", (int)r, vkshare_last_error());
        rc = 1;
        goto cleanup;
    }
    vkshare_image_destroy(b->share, &imported);
    vkshare_image_destroy(a->share, &exported);
    if (include_semaphore) {
        vkshare_semaphore_t sem_a = {0};
        vkshare_semaphore_t sem_b = {0};
        vkshare_semaphore_info_t si = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_export_semaphore(a->share, &si, &sem_a, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "stress export semaphore failed: %d (%s)\n", (int)r, vkshare_last_error());
            rc = 1;
            goto cleanup;
        }
        r = vkshare_import_semaphore(b->share, &si, fd, &sem_b);
        close(fd);
        fd = -1;
        if (r != VK_SUCCESS) {
            fprintf(stderr, "stress import semaphore failed: %d (%s)\n", (int)r, vkshare_last_error());
            vkshare_semaphore_destroy(a->share, &sem_a);
            rc = 1;
            goto cleanup;
        }
        vkshare_semaphore_destroy(b->share, &sem_b);
        vkshare_semaphore_destroy(a->share, &sem_a);
    }
    return 0;

cleanup:
    if (fd >= 0) {
        close(fd);
    }
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(b->share, &imported);
    }
    if (exported.image != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(a->share, &exported);
    }
    return rc;
}

static int run_stress_and_fd_errors(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config,
                                    const vkshare_caps_t *caps_a, const vkshare_caps_t *caps_b) {
    int use_sem = caps_a->semaphore_opaque_fd_export && caps_a->semaphore_opaque_fd_import &&
                  caps_b->semaphore_opaque_fd_export && caps_b->semaphore_opaque_fd_import;
    if (one_export_import_cycle(a, b, config, use_sem) != 0) {
        return 1;
    }
    int baseline = count_open_fds();
    if (baseline < 0) {
        fprintf(stderr, "could not count open fds from /proc/self/fd\n");
        return 1;
    }
    for (int i = 0; i < 1000; ++i) {
        if (one_export_import_cycle(a, b, config, use_sem) != 0) {
            fprintf(stderr, "FD stress failed at iteration %d\n", i);
            return 1;
        }
    }
    int after = count_open_fds();
    if (after != baseline) {
        fprintf(stderr, "FD leak: open fds before=%d after=%d\n", baseline, after);
        return 1;
    }
    printf("[ok] FD stress: 1000 export/import/destroy cycles, open fds flat (%d)\n", baseline);

    /* Closed image fd rejection. */
    {
        vkshare_image_t exported = {0};
        vkshare_image_t bad = {0};
        int fd = -1;
        VkResult r = vkshare_export_image(a->share, config, &exported, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "closed-fd test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        if (require_cloexec(fd, "exported image") != 0) {
            close(fd);
            vkshare_image_destroy(a->share, &exported);
            return 1;
        }
        close(fd);
        vkshare_image_info_t info = *config;
        if (info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            info.drm_modifier = exported.drm_modifier;
        }
        r = vkshare_import_image(b->share, &info, fd, &bad);
        vkshare_image_destroy(a->share, &exported);
        if (r == VK_SUCCESS || vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "import of closed image fd was not rejected loudly\n");
            if (bad.image != VK_NULL_HANDLE || bad.memory != VK_NULL_HANDLE) {
                vkshare_image_destroy(b->share, &bad);
            }
            return 1;
        }
    }

    /* Mismatched size rejection: request far more storage than any padded small BO. */
    {
        vkshare_image_t exported = {0};
        vkshare_image_t bad = {0};
        int fd = -1;
        VkResult r = vkshare_export_image(a->share, config, &exported, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "mismatched-size test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        vkshare_image_info_t wrong = *config;
        wrong.width = TEST_WIDTH * 8;
        wrong.height = TEST_HEIGHT * 8;
        if (wrong.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            wrong.drm_modifier = exported.drm_modifier;
        }
        r = vkshare_import_image(b->share, &wrong, fd, &bad);
        close(fd);
        vkshare_image_destroy(a->share, &exported);
        if (r == VK_SUCCESS) {
            vkshare_image_destroy(b->share, &bad);
            fprintf(stderr, "import with mismatched image size was accepted\n");
            return 1;
        }
        if (vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "mismatched-size import failed without an error message\n");
            return 1;
        }
    }

    /* Mismatched format rejection: 256x256 RGBA32F needs ~1 MiB, far beyond a padded 64x64 BO. */
    {
        vkshare_image_t exported = {0};
        vkshare_image_t bad = {0};
        int fd = -1;
        VkResult r = vkshare_export_image(a->share, config, &exported, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "mismatched-format test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        vkshare_image_info_t wrong = *config;
        wrong.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        wrong.width = TEST_WIDTH * 4;
        wrong.height = TEST_HEIGHT * 4;
        if (wrong.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            wrong.drm_modifier = exported.drm_modifier;
        }
        r = vkshare_import_image(b->share, &wrong, fd, &bad);
        close(fd);
        vkshare_image_destroy(a->share, &exported);
        if (r == VK_SUCCESS) {
            vkshare_image_destroy(b->share, &bad);
            fprintf(stderr, "import with mismatched image format was accepted\n");
            return 1;
        }
        if (vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "mismatched-format import failed without an error message\n");
            return 1;
        }
    }

    /* Closed semaphore fd rejection. */
    if (use_sem) {
        vkshare_semaphore_t sem_a = {0};
        vkshare_semaphore_t sem_b = {0};
        int fd = -1;
        vkshare_semaphore_info_t si = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        VkResult r = vkshare_export_semaphore(a->share, &si, &sem_a, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "closed-semaphore test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        if (require_cloexec(fd, "exported semaphore") != 0) {
            close(fd);
            vkshare_semaphore_destroy(a->share, &sem_a);
            return 1;
        }
        close(fd);
        r = vkshare_import_semaphore(b->share, &si, fd, &sem_b);
        vkshare_semaphore_destroy(a->share, &sem_a);
        if (r == VK_SUCCESS || vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "import of closed semaphore fd was not rejected loudly\n");
            if (sem_b.semaphore != VK_NULL_HANDLE) {
                vkshare_semaphore_destroy(b->share, &sem_b);
            }
            return 1;
        }
    }
    printf("[ok] closed-fd and mismatched format/size imports rejected loudly\n");
    return 0;
}

static vkshare_buffer_info_t default_buffer_info(vkshare_handle_type_t handle_type) {
    vkshare_buffer_info_t info = {
        .size = TEST_BUFFER_SIZE,
        .usage = TEST_BUFFER_USAGE,
        .handle_type = handle_type,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = 0,
    };
    return info;
}

static int select_buffer_configs(const vkshare_device_t *share, const vkshare_caps_t *caps,
                                 vkshare_buffer_info_t configs[2], const char *labels[2], int *out_count) {
    int count = 0;
    const VkExternalMemoryFeatureFlags both =
        VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    VkExternalMemoryFeatureFlags features = 0;

    if (caps->external_memory_dma_buf) {
        vkshare_buffer_info_t dmabuf = default_buffer_info(VKSHARE_HANDLE_DMA_BUF);
        if (vkshare_query_buffer_support(share, &dmabuf, &features) == VK_SUCCESS &&
            (features & both) == both) {
            configs[count] = dmabuf;
            labels[count] = "buffer-dma-buf";
            ++count;
        }
    }
    vkshare_buffer_info_t opaque = default_buffer_info(VKSHARE_HANDLE_OPAQUE_FD);
    if (vkshare_query_buffer_support(share, &opaque, &features) == VK_SUCCESS &&
        (features & both) == both) {
        configs[count] = opaque;
        labels[count] = "buffer-opaque-fd";
        ++count;
    }
    *out_count = count;
    return 0;
}

static VkResult export_import_buffer_pair(app_device_t *a, app_device_t *b,
                                          const vkshare_buffer_info_t *config,
                                          vkshare_buffer_t *exported, vkshare_buffer_t *imported) {
    int fd = -1;
    VkResult r = vkshare_export_buffer(a->share, config, exported, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "export buffer failed: %d (%s)\n", (int)r, vkshare_last_error());
        return r;
    }
    if (require_cloexec(fd, "exported buffer") != 0) {
        close(fd);
        vkshare_buffer_destroy(a->share, exported);
        memset(exported, 0, sizeof(*exported));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    r = vkshare_import_buffer(b->share, config, fd, imported);
    close(fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "import buffer failed: %d (%s)\n", (int)r, vkshare_last_error());
        vkshare_buffer_destroy(a->share, exported);
        memset(exported, 0, sizeof(*exported));
        return r;
    }
    return VK_SUCCESS;
}

static int run_buffer_roundtrip(app_device_t *a, app_device_t *b,
                                const vkshare_buffer_info_t *config, int use_semaphores,
                                const char *config_label) {
    int rc = 1;
    vkshare_buffer_t exported = {0};
    vkshare_buffer_t imported = {0};
    staging_buffer_t upload = {0};
    staging_buffer_t download = {0};
    vkshare_semaphore_t sem_a = {0};
    vkshare_semaphore_t sem_b = {0};
    int buf_fd = -1;
    int sem_fd = -1;
    VkResult r;

    r = vkshare_export_buffer(a->share, config, &exported, &buf_fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkshare_export_buffer failed: %d (%s)\n", config_label, (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (exported.buffer == VK_NULL_HANDLE || exported.memory == VK_NULL_HANDLE || buf_fd < 0) {
        fprintf(stderr, "[%s] buffer export returned invalid handles/fd\n", config_label);
        goto cleanup;
    }
    if (exported.size != config->size || exported.allocation_size < config->size) {
        fprintf(stderr, "[%s] invalid buffer size metadata: size=%llu alloc=%llu requested=%llu\n",
                config_label, (unsigned long long)exported.size,
                (unsigned long long)exported.allocation_size, (unsigned long long)config->size);
        goto cleanup;
    }
    if (require_cloexec(buf_fd, "exported buffer") != 0) {
        goto cleanup;
    }

    r = vkshare_import_buffer(b->share, config, buf_fd, &imported);
    close(buf_fd);
    buf_fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkshare_import_buffer failed: %d (%s)\n", config_label, (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (imported.buffer == VK_NULL_HANDLE || imported.memory == VK_NULL_HANDLE) {
        fprintf(stderr, "[%s] buffer import returned invalid handles\n", config_label);
        goto cleanup;
    }
    if (imported.size != config->size || imported.allocation_size < config->size) {
        fprintf(stderr, "[%s] invalid imported buffer size metadata: size=%llu alloc=%llu\n",
                config_label, (unsigned long long)imported.size,
                (unsigned long long)imported.allocation_size);
        goto cleanup;
    }

    VkDeviceSize data_size = config->size;
    if (create_staging_buffer(a, data_size, &upload) != 0 ||
        create_staging_buffer(b, data_size, &download) != 0) {
        goto cleanup;
    }
    fill_buffer_pattern((uint8_t *)upload.mapped, (size_t)data_size, 0);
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
        close(sem_fd);
        sem_fd = -1;
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[%s] vkshare_import_semaphore failed: %d (%s)\n", config_label, (int)r,
                    vkshare_last_error());
            goto cleanup;
        }
    }

    if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS ||
        vkResetCommandPool(b->device, b->command_pool, 0) != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkResetCommandPool failed\n", config_label);
        goto cleanup;
    }
    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);

    VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = data_size};
    if (begin_command(a->command_buffer, "buffer A record") != 0) {
        goto cleanup;
    }
    vkCmdCopyBuffer(a->command_buffer, upload.buffer, exported.buffer, 1, &region);
    if (vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkEndCommandBuffer(A) failed\n", config_label);
        goto cleanup;
    }

    if (begin_command(b->command_buffer, "buffer B record") != 0) {
        goto cleanup;
    }
    vkCmdCopyBuffer(b->command_buffer, imported.buffer, download.buffer, 1, &region);
    if (vkEndCommandBuffer(b->command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkEndCommandBuffer(B) failed\n", config_label);
        goto cleanup;
    }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit_a = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->command_buffer,
        .signalSemaphoreCount = use_semaphores ? 1u : 0u,
        .pSignalSemaphores = use_semaphores ? &sem_a.semaphore : NULL,
    };
    VkSubmitInfo submit_b = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = use_semaphores ? 1u : 0u,
        .pWaitSemaphores = use_semaphores ? &sem_b.semaphore : NULL,
        .pWaitDstStageMask = use_semaphores ? &wait_stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &b->command_buffer,
    };

    r = vkQueueSubmit(a->queue, 1, &submit_a, a->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkQueueSubmit(A) failed: %d\n", config_label, (int)r);
        goto cleanup;
    }
    if (!use_semaphores && wait_fence(a->device, a->fence, "buffer A upload") != 0) {
        goto cleanup;
    }
    r = vkQueueSubmit(b->queue, 1, &submit_b, b->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[%s] vkQueueSubmit(B) failed: %d\n", config_label, (int)r);
        goto cleanup;
    }
    if (use_semaphores && wait_fence(a->device, a->fence, "buffer A upload") != 0) {
        goto cleanup;
    }
    if (wait_fence(b->device, b->fence, "buffer B download") != 0) {
        goto cleanup;
    }

    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = download.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b->device, 1, &invalidate_range);
    size_t mismatches = count_buffer_pattern_mismatches((const uint8_t *)download.mapped, (size_t)data_size, 0);
    if (mismatches != 0) {
        fprintf(stderr, "[%s] buffer roundtrip mismatch: %zu byte(s)\n", config_label, mismatches);
        goto cleanup;
    }

    printf("[ok] %s: size=%llu alloc=%llu handle_type=%d dedicated=%u sync=%s\n",
           config_label, (unsigned long long)exported.size, (unsigned long long)exported.allocation_size,
           (int)config->handle_type, exported.dedicated_allocation,
           use_semaphores ? "opaque-fd-semaphore" : "host-fence");
    rc = 0;

cleanup:
    if (sem_fd >= 0) close(sem_fd);
    if (buf_fd >= 0) close(buf_fd);
    if (sem_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &sem_a);
    if (sem_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &sem_b);
    destroy_staging_buffer(b, &download);
    destroy_staging_buffer(a, &upload);
    if (imported.buffer != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(b->share, &imported);
    }
    if (exported.buffer != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(a->share, &exported);
    }
    return rc;
}

static int run_buffer_pingpong(app_device_t *a, app_device_t *b,
                               const vkshare_buffer_info_t *config, int timeline) {
    const char *mode = timeline ? "timeline" : "binary";
    int rc = 1;
    int queues_used = 0;
    vkshare_buffer_t exported = {0};
    vkshare_buffer_t imported = {0};
    staging_buffer_t up = {0};
    staging_buffer_t down = {0};
    vkshare_semaphore_t ab_a = {0};
    vkshare_semaphore_t ab_b = {0};
    vkshare_semaphore_t ba_b = {0};
    vkshare_semaphore_t ba_a = {0};
    VkCommandBuffer cmds_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_b[PINGPONG_ITERS] = {0};
    VkDeviceSize data_size = config->size;
    VkDeviceSize total_size = data_size * PINGPONG_ITERS;
    VkResult r;

    r = export_import_buffer_pair(a, b, config, &exported, &imported);
    if (r != VK_SUCCESS) {
        return 1;
    }
    if (create_staging_buffer(a, total_size, &up) != 0 || create_staging_buffer(b, total_size, &down) != 0) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        fill_buffer_pattern((uint8_t *)up.mapped + (size_t)i * data_size, (size_t)data_size, i);
    }
    memset(down.mapped, 0, (size_t)total_size);
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(a->device, 1, &flush_range);

    vkshare_semaphore_info_t si = {
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .timeline = timeline ? VK_TRUE : VK_FALSE,
        .initial_value = 0,
    };
    int fd = -1;
    r = vkshare_export_semaphore(a->share, &si, &ab_a, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] export A->B semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(fd, "exported semaphore") != 0) {
        close(fd);
        goto cleanup;
    }
    r = vkshare_import_semaphore(b->share, &si, fd, &ab_b);
    close(fd);
    fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] import A->B semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    r = vkshare_export_semaphore(b->share, &si, &ba_b, &fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] export B->A semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(fd, "exported semaphore") != 0) {
        close(fd);
        goto cleanup;
    }
    r = vkshare_import_semaphore(a->share, &si, fd, &ba_a);
    close(fd);
    fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] import B->A semaphore failed: %s\n", mode, vkshare_last_error());
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = PINGPONG_ITERS,
    };
    r = vkAllocateCommandBuffers(a->device, &cmd_info, cmds_a);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] allocate commands A failed: %d\n", mode, (int)r);
        goto cleanup;
    }
    cmd_info.commandPool = b->command_pool;
    r = vkAllocateCommandBuffers(b->device, &cmd_info, cmds_b);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "buffer-pingpong[%s] allocate commands B failed: %d\n", mode, (int)r);
        goto cleanup;
    }

    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkBufferCopy copy_a = {.srcOffset = data_size * i, .dstOffset = 0, .size = data_size};
        VkBufferCopy copy_b = {.srcOffset = 0, .dstOffset = data_size * i, .size = data_size};
        r = vkBeginCommandBuffer(cmds_a[i], &(VkCommandBufferBeginInfo){
                                                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              });
        if (r != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] begin A[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
        if (i > 0) {
            VkBufferMemoryBarrier barrier_a = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = exported.buffer,
                .offset = 0,
                .size = data_size,
            };
            vkCmdPipelineBarrier(cmds_a[i], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, NULL, 1, &barrier_a, 0, NULL);
        }
        vkCmdCopyBuffer(cmds_a[i], up.buffer, exported.buffer, 1, &copy_a);
        if (vkEndCommandBuffer(cmds_a[i]) != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] end A[%u] failed\n", mode, i);
            goto cleanup;
        }

        r = vkBeginCommandBuffer(cmds_b[i], &(VkCommandBufferBeginInfo){
                                                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              });
        if (r != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] begin B[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
        vkCmdCopyBuffer(cmds_b[i], imported.buffer, down.buffer, 1, &copy_b);
        if (vkEndCommandBuffer(cmds_b[i]) != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] end B[%u] failed\n", mode, i);
            goto cleanup;
        }
    }

    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        uint64_t wait_value = i;
        uint64_t signal_value = (uint64_t)i + 1;
        VkTimelineSemaphoreSubmitInfo timeline_a = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = i > 0 ? 1u : 0u,
            .pWaitSemaphoreValues = i > 0 ? &wait_value : NULL,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = &signal_value,
        };
        VkSubmitInfo submit_a = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = timeline ? &timeline_a : NULL,
            .waitSemaphoreCount = i > 0 ? 1u : 0u,
            .pWaitSemaphores = i > 0 ? &ba_a.semaphore : NULL,
            .pWaitDstStageMask = i > 0 ? &wait_stage : NULL,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_a[i],
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &ab_a.semaphore,
        };
        queues_used = 1;
        r = vkQueueSubmit(a->queue, 1, &submit_a, i == PINGPONG_ITERS - 1 ? a->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] submit A[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }

        uint64_t b_wait_value = (uint64_t)i + 1;
        uint64_t b_signal_value = (uint64_t)i + 1;
        int b_signal = i < PINGPONG_ITERS - 1;
        VkTimelineSemaphoreSubmitInfo timeline_b = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = 1,
            .pWaitSemaphoreValues = &b_wait_value,
            .signalSemaphoreValueCount = b_signal ? 1u : 0u,
            .pSignalSemaphoreValues = b_signal ? &b_signal_value : NULL,
        };
        VkSubmitInfo submit_b = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = timeline ? &timeline_b : NULL,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ab_b.semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_b[i],
            .signalSemaphoreCount = b_signal ? 1u : 0u,
            .pSignalSemaphores = b_signal ? &ba_b.semaphore : NULL,
        };
        r = vkQueueSubmit(b->queue, 1, &submit_b, i == PINGPONG_ITERS - 1 ? b->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "buffer-pingpong[%s] submit B[%u] failed: %d\n", mode, i, (int)r);
            goto cleanup;
        }
    }
    if (wait_fence(a->device, a->fence, "buffer pingpong A") != 0 ||
        wait_fence(b->device, b->fence, "buffer pingpong B") != 0) {
        goto cleanup;
    }
    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b->device, 1, &invalidate_range);
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        const uint8_t *got = (const uint8_t *)down.mapped + (size_t)i * data_size;
        size_t mismatch = count_buffer_pattern_mismatches(got, (size_t)data_size, i);
        if (mismatch != 0) {
            fprintf(stderr, "buffer-pingpong[%s] iteration %u mismatch: %zu byte(s)\n", mode, i, mismatch);
            goto cleanup;
        }
    }
    printf("[ok] buffer %s semaphore ping-pong (%u GPU passes, no vkDeviceWaitIdle)\n", mode, PINGPONG_ITERS);
    rc = 0;

cleanup:
    if (fd >= 0) close(fd);
    if (queues_used && rc != 0) {
        vkQueueWaitIdle(a->queue);
        vkQueueWaitIdle(b->queue);
    }
    if (cmds_a[0] != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(a->device, a->command_pool, PINGPONG_ITERS, cmds_a);
    }
    if (cmds_b[0] != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(b->device, b->command_pool, PINGPONG_ITERS, cmds_b);
    }
    if (ab_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ab_a);
    if (ab_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ab_b);
    if (ba_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ba_b);
    if (ba_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ba_a);
    destroy_staging_buffer(b, &down);
    destroy_staging_buffer(a, &up);
    if (imported.buffer != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(b->share, &imported);
    }
    if (exported.buffer != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(a->share, &exported);
    }
    return rc;
}

static int one_buffer_export_import_cycle(app_device_t *a, app_device_t *b,
                                          const vkshare_buffer_info_t *config) {
    vkshare_buffer_t exported = {0};
    vkshare_buffer_t imported = {0};
    VkResult r = export_import_buffer_pair(a, b, config, &exported, &imported);
    if (r != VK_SUCCESS) {
        return 1;
    }
    vkshare_buffer_destroy(b->share, &imported);
    vkshare_buffer_destroy(a->share, &exported);
    return 0;
}

static int run_buffer_stress_and_errors(app_device_t *a, app_device_t *b,
                                        const vkshare_buffer_info_t *config) {
    if (one_buffer_export_import_cycle(a, b, config) != 0) {
        return 1;
    }
    int baseline = count_open_fds();
    if (baseline < 0) {
        fprintf(stderr, "could not count open fds from /proc/self/fd\n");
        return 1;
    }
    for (int i = 0; i < 1000; ++i) {
        if (one_buffer_export_import_cycle(a, b, config) != 0) {
            fprintf(stderr, "buffer FD stress failed at iteration %d\n", i);
            return 1;
        }
    }
    int after = count_open_fds();
    if (after != baseline) {
        fprintf(stderr, "buffer FD leak: open fds before=%d after=%d\n", baseline, after);
        return 1;
    }
    printf("[ok] buffer FD stress: 1000 export/import/destroy cycles, open fds flat (%d)\n", baseline);

    /* Closed buffer fd rejection. */
    {
        vkshare_buffer_t exported = {0};
        vkshare_buffer_t bad = {0};
        int fd = -1;
        VkResult r = vkshare_export_buffer(a->share, config, &exported, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "closed-fd buffer test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        if (require_cloexec(fd, "exported buffer") != 0) {
            close(fd);
            vkshare_buffer_destroy(a->share, &exported);
            return 1;
        }
        close(fd);
        r = vkshare_import_buffer(b->share, config, fd, &bad);
        vkshare_buffer_destroy(a->share, &exported);
        if (r == VK_SUCCESS || vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "import of closed buffer fd was not rejected loudly\n");
            if (bad.buffer != VK_NULL_HANDLE || bad.memory != VK_NULL_HANDLE) {
                vkshare_buffer_destroy(b->share, &bad);
            }
            return 1;
        }
    }

    /* Oversized buffer import rejection (1 MiB vs 64 KiB export). */
    {
        vkshare_buffer_t exported = {0};
        vkshare_buffer_t bad = {0};
        int fd = -1;
        VkResult r = vkshare_export_buffer(a->share, config, &exported, &fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "oversized buffer test export failed: %s\n", vkshare_last_error());
            return 1;
        }
        vkshare_buffer_info_t wrong = *config;
        wrong.size = 1048576u;
        r = vkshare_import_buffer(b->share, &wrong, fd, &bad);
        close(fd);
        vkshare_buffer_destroy(a->share, &exported);
        if (r == VK_SUCCESS || vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "import of oversized buffer was not rejected loudly\n");
            if (bad.buffer != VK_NULL_HANDLE || bad.memory != VK_NULL_HANDLE) {
                vkshare_buffer_destroy(b->share, &bad);
            }
            return 1;
        }
    }

    /* Loud invalid-argument paths. */
    {
        vkshare_buffer_t bad = {0};
        int bad_fd = -1;
        VkExternalMemoryFeatureFlags f = 0;

        vkshare_buffer_info_t zero_size = *config;
        zero_size.size = 0;
        if (vkshare_query_buffer_support(a->share, &zero_size, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected zero-size buffer query to fail loudly\n");
            return 1;
        }

        vkshare_buffer_info_t zero_usage = *config;
        zero_usage.usage = 0;
        if (vkshare_query_buffer_support(a->share, &zero_usage, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected zero-usage buffer query to fail loudly\n");
            return 1;
        }

        vkshare_buffer_info_t sparse = *config;
        sparse.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
        if (vkshare_query_buffer_support(a->share, &sparse, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected sparse buffer query to fail loudly\n");
            return 1;
        }

        if (vkshare_import_buffer(b->share, config, -1, &bad) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected buffer import with fd=-1 to fail loudly\n");
            return 1;
        }

        if (vkshare_export_buffer(a->share, config, NULL, &bad_fd) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected buffer export with out_buffer=NULL to fail loudly\n");
            return 1;
        }

        if (vkshare_export_buffer(a->share, config, &bad, NULL) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected buffer export with out_fd=NULL to fail loudly\n");
            return 1;
        }

        vkshare_buffer_info_t bad_mem = *config;
        bad_mem.memory_type_index = 999u;
        if (vkshare_export_buffer(a->share, &bad_mem, &bad, &bad_fd) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected buffer export with out-of-range memory_type_index to fail loudly\n");
            return 1;
        }
    }

    printf("[ok] buffer closed-fd, oversized import, and invalid-arg paths rejected loudly\n");
    return 0;
}

#define IPC_MAGIC 0x564B5348u /* "VKSH" */
#define IPC_VERSION 1u

typedef struct ipc_header {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    int32_t format;
    uint64_t usage;
    int32_t tiling;
    uint64_t drm_modifier;
    int32_t handle_type;
    uint32_t flags;
    uint64_t row_pitch;
    uint64_t size;
    uint64_t allocation_size;
    uint32_t use_semaphore;
    uint32_t reserved;
} ipc_header_t;

static int set_socket_timeout(int sock_fd, int seconds) {
    struct timeval timeout = {.tv_sec = seconds, .tv_usec = 0};
    return setsockopt(sock_fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
}

static int send_header_with_fds(int sock_fd, const ipc_header_t *header, const int *fds, size_t fd_count) {
    struct msghdr message;
    memset(&message, 0, sizeof(message));
    struct iovec iov = {.iov_base = (void *)header, .iov_len = sizeof(*header)};
    char control[CMSG_SPACE(sizeof(int) * 2)];
    memset(control, 0, sizeof(control));
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = CMSG_SPACE(sizeof(int) * fd_count);
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&message);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int) * fd_count);
    memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * fd_count);
    ssize_t sent;
    do {
        sent = sendmsg(sock_fd, &message, 0);
    } while (sent < 0 && errno == EINTR);
    return sent == (ssize_t)sizeof(*header) ? 0 : 1;
}

static int recv_header_with_fds(int sock_fd, ipc_header_t *header, int *fds, size_t max_fds, size_t *out_fd_count) {
    *out_fd_count = 0;
    struct msghdr message;
    memset(&message, 0, sizeof(message));
    struct iovec iov = {.iov_base = header, .iov_len = sizeof(*header)};
    char control[CMSG_SPACE(sizeof(int) * 2)];
    memset(control, 0, sizeof(control));
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    ssize_t received;
    do {
        received = recvmsg(sock_fd, &message, MSG_CMSG_CLOEXEC);
    } while (received < 0 && errno == EINTR);
    if (received != (ssize_t)sizeof(*header) || (message.msg_flags & (MSG_CTRUNC | MSG_TRUNC)) != 0) {
        return 1;
    }
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&message); cmsg != NULL; cmsg = CMSG_NXTHDR(&message, cmsg)) {
        if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
            continue;
        }
        size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        const int *received_fds = (const int *)CMSG_DATA(cmsg);
        for (size_t i = 0; i < count; ++i) {
            if (*out_fd_count < max_fds) {
                fds[(*out_fd_count)++] = received_fds[i];
            } else {
                close(received_fds[i]);
            }
        }
    }
    return 0;
}

static int send_byte(int sock_fd, char value) {
    ssize_t n;
    do {
        n = send(sock_fd, &value, 1, 0);
    } while (n < 0 && errno == EINTR);
    return n == 1 ? 0 : 1;
}

static int recv_byte(int sock_fd, char *value) {
    ssize_t n;
    do {
        n = recv(sock_fd, value, 1, 0);
    } while (n < 0 && errno == EINTR);
    return n == 1 ? 0 : 1;
}

static int run_ipc_consumer(int sock_fd) {
    setvbuf(stdout, NULL, _IONBF, 0);
    set_socket_timeout(sock_fd, 30);
    vkshare_image_t imported = {0};
    vkshare_semaphore_t semaphore = {0};
    staging_buffer_t download = {0};
    app_device_t b = {0};
    VkInstance instance = VK_NULL_HANDLE;
    int image_fd = -1;
    int sem_fd = -1;
    int rc = 1;
    int fds[2] = {-1, -1};
    size_t fd_count = 0;
    ipc_header_t header;

    if (recv_header_with_fds(sock_fd, &header, fds, 2, &fd_count) != 0 || header.magic != IPC_MAGIC ||
        header.version != IPC_VERSION) {
        fprintf(stderr, "[ipc-consumer] failed to receive valid IPC header + fds\n");
        for (size_t i = 0; i < fd_count; ++i) close(fds[i]);
        goto cleanup;
    }
    size_t expected_fds = header.use_semaphore ? 2u : 1u;
    if (fd_count != expected_fds) {
        fprintf(stderr, "[ipc-consumer] expected %zu fds, got %zu\n", expected_fds, fd_count);
        for (size_t i = 0; i < fd_count; ++i) close(fds[i]);
        goto cleanup;
    }
    image_fd = fds[0];
    if (header.use_semaphore) {
        sem_fd = fds[1];
    }
    if (require_cloexec(image_fd, "received image") != 0 ||
        (header.use_semaphore && require_cloexec(sem_fd, "received semaphore") != 0)) {
        goto cleanup;
    }
    if (create_instance(&instance) != 0) {
        goto cleanup;
    }
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (pick_physical_device(instance, &physical_device, &queue_family) != 0 ||
        create_app_device(instance, physical_device, queue_family, "ipc-consumer", &b) != 0) {
        goto cleanup;
    }
    vkshare_image_info_t info = {
        .width = header.width,
        .height = header.height,
        .format = (VkFormat)header.format,
        .usage = (VkImageUsageFlags)header.usage,
        .tiling = (VkImageTiling)header.tiling,
        .drm_modifier = header.drm_modifier,
        .handle_type = (vkshare_handle_type_t)header.handle_type,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = (VkImageCreateFlags)header.flags,
    };
    VkResult r = vkshare_import_image(b.share, &info, image_fd, &imported);
    close(image_fd);
    image_fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[ipc-consumer] vkshare_import_image failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (info.tiling != VK_IMAGE_TILING_OPTIMAL &&
        (imported.row_pitch != header.row_pitch || imported.size != header.size)) {
        fprintf(stderr, "[ipc-consumer] metadata mismatch: header(pitch=%llu size=%llu) imported(pitch=%llu size=%llu)\n",
                (unsigned long long)header.row_pitch, (unsigned long long)header.size,
                (unsigned long long)imported.row_pitch, (unsigned long long)imported.size);
        goto cleanup;
    }
    if (header.use_semaphore) {
        vkshare_semaphore_info_t sem_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_import_semaphore(b.share, &sem_info, sem_fd, &semaphore);
        close(sem_fd);
        sem_fd = -1;
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[ipc-consumer] vkshare_import_semaphore failed: %d (%s)\n", (int)r,
                    vkshare_last_error());
            goto cleanup;
        }
    }
    if (send_byte(sock_fd, 'R') != 0) {
        fprintf(stderr, "[ipc-consumer] failed to send ready\n");
        goto cleanup;
    }
    char go = 0;
    if (recv_byte(sock_fd, &go) != 0 || go != 'G') {
        fprintf(stderr, "[ipc-consumer] failed waiting for go\n");
        goto cleanup;
    }

    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    if (create_staging_buffer(&b, data_size, &download) != 0) {
        goto cleanup;
    }
    memset(download.mapped, 0, (size_t)data_size);
    r = vkResetCommandPool(b.device, b.command_pool, 0);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[ipc-consumer] reset command pool failed: %d\n", (int)r);
        goto cleanup;
    }
    vkResetFences(b.device, 1, &b.fence);
    if (begin_command(b.command_buffer, "ipc-consumer") != 0) {
        goto cleanup;
    }
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = imported.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(b.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         NULL, 0, NULL, 1, &barrier);
    VkBufferImageCopy copy = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
    };
    vkCmdCopyImageToBuffer(b.command_buffer, imported.image, VK_IMAGE_LAYOUT_GENERAL, download.buffer, 1, &copy);
    if (vkEndCommandBuffer(b.command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "[ipc-consumer] end command buffer failed\n");
        goto cleanup;
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = header.use_semaphore ? 1u : 0u,
        .pWaitSemaphores = header.use_semaphore ? &semaphore.semaphore : NULL,
        .pWaitDstStageMask = header.use_semaphore ? &wait_stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &b.command_buffer,
    };
    r = vkQueueSubmit(b.queue, 1, &submit, b.fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[ipc-consumer] vkQueueSubmit failed: %d\n", (int)r);
        goto cleanup;
    }
    if (wait_fence(b.device, b.fence, "ipc-consumer") != 0) {
        goto cleanup;
    }
    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = download.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b.device, 1, &invalidate_range);
    size_t mismatches = count_pattern_mismatches((const uint8_t *)download.mapped, TEST_WIDTH, TEST_HEIGHT);
    if (mismatches != 0) {
        fprintf(stderr, "[ipc-consumer] pattern mismatch: %zu pixel(s)\n", mismatches);
        goto cleanup;
    }
    if (check_validation_clean("ipc-consumer") != 0) {
        goto cleanup;
    }
    printf("[ipc-consumer] imported %ux%u metadata (pitch=%llu size=%llu) and verified pattern\n",
           header.width, header.height, (unsigned long long)imported.row_pitch, (unsigned long long)imported.size);
    if (send_byte(sock_fd, 'D') != 0) {
        fprintf(stderr, "[ipc-consumer] failed to send done\n");
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (image_fd >= 0) close(image_fd);
    if (sem_fd >= 0) close(sem_fd);
    destroy_staging_buffer(&b, &download);
    if (semaphore.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(b.share, &semaphore);
    }
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(b.share, &imported);
    }
    destroy_app_device(&b);
    destroy_instance(instance);
    close(sock_fd);
    return rc;
}

static int run_ipc_producer(app_device_t *a, const vkshare_image_info_t *config) {
    int sv[2] = {-1, -1};
    pid_t child_pid = -1;
    int rc = 1;
    int image_fd = -1;
    int sem_fd = -1;
    int child_reaped = 0;
    int submitted = 0;
    vkshare_image_t exported = {0};
    vkshare_semaphore_t sem_a = {0};
    staging_buffer_t upload = {0};

    if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) {
        fprintf(stderr, "socketpair failed: %s\n", strerror(errno));
        return 1;
    }
    set_socket_timeout(sv[0], 30);
    child_pid = fork();
    if (child_pid < 0) {
        fprintf(stderr, "fork failed: %s\n", strerror(errno));
        goto cleanup;
    }
    if (child_pid == 0) {
        close(sv[0]);
        char fd_arg[32];
        snprintf(fd_arg, sizeof(fd_arg), "%d", sv[1]);
        execl("/proc/self/exe", "vkshare_test", "--ipc-consumer", fd_arg, (char *)NULL);
        fprintf(stderr, "execl consumer failed: %s\n", strerror(errno));
        _exit(127);
    }
    close(sv[1]);
    sv[1] = -1;

    VkResult r = vkshare_export_image(a->share, config, &exported, &image_fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "IPC export image failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(image_fd, "IPC exported image") != 0) {
        goto cleanup;
    }
    vkshare_caps_t caps = {0};
    vkshare_device_caps(a->share, &caps);
    int use_semaphore = caps.semaphore_opaque_fd_export && caps.semaphore_opaque_fd_import;
    if (use_semaphore) {
        vkshare_semaphore_info_t sem_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_export_semaphore(a->share, &sem_info, &sem_a, &sem_fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "IPC export semaphore failed: %d (%s)\n", (int)r, vkshare_last_error());
            goto cleanup;
        }
        if (require_cloexec(sem_fd, "IPC exported semaphore") != 0) {
            goto cleanup;
        }
    }

    ipc_header_t header;
    memset(&header, 0, sizeof(header));
    header.magic = IPC_MAGIC;
    header.version = IPC_VERSION;
    header.width = config->width;
    header.height = config->height;
    header.format = (int32_t)config->format;
    header.usage = (uint64_t)config->usage;
    header.tiling = (int32_t)config->tiling;
    header.drm_modifier = exported.drm_modifier;
    header.handle_type = (int32_t)config->handle_type;
    header.flags = (uint32_t)config->flags;
    header.row_pitch = (uint64_t)exported.row_pitch;
    header.size = (uint64_t)exported.size;
    header.allocation_size = (uint64_t)exported.allocation_size;
    header.use_semaphore = use_semaphore ? 1u : 0u;
    int pass_fds[2] = {image_fd, sem_fd};
    if (send_header_with_fds(sv[0], &header, pass_fds, use_semaphore ? 2u : 1u) != 0) {
        fprintf(stderr, "IPC sendmsg failed: %s\n", strerror(errno));
        goto cleanup;
    }
    close(image_fd);
    image_fd = -1;
    if (sem_fd >= 0) {
        close(sem_fd);
        sem_fd = -1;
    }

    char ready = 0;
    if (recv_byte(sv[0], &ready) != 0 || ready != 'R') {
        fprintf(stderr, "IPC child did not become ready\n");
        goto cleanup;
    }

    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    if (create_staging_buffer(a, data_size, &upload) != 0) {
        goto cleanup;
    }
    fill_pattern((uint8_t *)upload.mapped, TEST_WIDTH, TEST_HEIGHT);
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = upload.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(a->device, 1, &flush_range);
    if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS) {
        fprintf(stderr, "IPC reset command pool failed\n");
        goto cleanup;
    }
    vkResetFences(a->device, 1, &a->fence);
    if (begin_command(a->command_buffer, "ipc-producer") != 0) {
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
        .image = exported.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         NULL, 0, NULL, 1, &barrier);
    VkBufferImageCopy copy = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
    };
    vkCmdCopyBufferToImage(a->command_buffer, upload.buffer, exported.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    if (vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "IPC end command buffer failed\n");
        goto cleanup;
    }
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->command_buffer,
        .signalSemaphoreCount = use_semaphore ? 1u : 0u,
        .pSignalSemaphores = use_semaphore ? &sem_a.semaphore : NULL,
    };
    r = vkQueueSubmit(a->queue, 1, &submit, a->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "IPC vkQueueSubmit failed: %d\n", (int)r);
        goto cleanup;
    }
    submitted = 1;
    if (!use_semaphore) {
        if (wait_fence(a->device, a->fence, "ipc producer") != 0) {
            goto cleanup;
        }
    }
    if (send_byte(sv[0], 'G') != 0) {
        fprintf(stderr, "IPC failed to send go\n");
        goto cleanup;
    }
    char done = 0;
    if (recv_byte(sv[0], &done) != 0 || done != 'D') {
        fprintf(stderr, "IPC consumer did not report done\n");
        goto cleanup;
    }
    if (wait_fence(a->device, a->fence, "ipc-producer") != 0) {
        goto cleanup;
    }
    int status = 0;
    if (waitpid(child_pid, &status, 0) < 0) {
        fprintf(stderr, "waitpid failed: %s\n", strerror(errno));
        goto cleanup;
    }
    child_reaped = 1;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "IPC consumer exited abnormally (status=0x%x)\n", status);
        goto cleanup;
    }
    if (check_validation_clean("ipc-producer") != 0) {
        goto cleanup;
    }
    printf("[ok] cross-process IPC: fd passed via SCM_RIGHTS, pattern verified (tiling=%d modifier=0x%llx)\n",
           (int)exported.tiling, (unsigned long long)exported.drm_modifier);
    rc = 0;

cleanup:
    if (image_fd >= 0) close(image_fd);
    if (sem_fd >= 0) close(sem_fd);
    if (sv[0] >= 0) close(sv[0]);
    if (sv[1] >= 0) close(sv[1]);
    if (child_pid > 0 && !child_reaped) {
        kill(child_pid, SIGKILL);
        waitpid(child_pid, NULL, 0);
    }
    if (submitted && rc != 0) {
        vkQueueWaitIdle(a->queue);
    }
    destroy_staging_buffer(a, &upload);
    if (sem_a.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(a->share, &sem_a);
    }
    if (exported.image != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(a->share, &exported);
    }
    return rc;
}

static int run_timeline_suite(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config,
                              const vkshare_buffer_info_t *buf_config,
                              const vkshare_caps_t *caps_a, const vkshare_caps_t *caps_b) {
    int can_run = caps_a->semaphore_opaque_fd_export && caps_a->semaphore_opaque_fd_import &&
                  caps_b->semaphore_opaque_fd_export && caps_b->semaphore_opaque_fd_import &&
                  caps_a->timeline_semaphore && caps_b->timeline_semaphore;
    if (!can_run) {
        printf("[skip] timeline semaphore tests skipped: timeline/OPAQUE_FD external semaphores unavailable\n");
        return 0;
    }
    vkshare_semaphore_info_t timeline_info = {
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .timeline = VK_TRUE,
        .initial_value = 0,
    };
    vkshare_semaphore_t timeline_a = {0};
    vkshare_semaphore_t timeline_b = {0};
    int timeline_fd = -1;
    VkResult tr = vkshare_export_semaphore(a->share, &timeline_info, &timeline_a, &timeline_fd);
    if (tr != VK_SUCCESS) {
        fprintf(stderr, "timeline vkshare_export_semaphore failed: %d (%s)\n", (int)tr, vkshare_last_error());
        return 1;
    }
    tr = vkshare_import_semaphore(b->share, &timeline_info, timeline_fd, &timeline_b);
    close(timeline_fd);
    if (tr != VK_SUCCESS) {
        vkshare_semaphore_destroy(a->share, &timeline_a);
        fprintf(stderr, "timeline vkshare_import_semaphore failed: %d (%s)\n", (int)tr, vkshare_last_error());
        return 1;
    }
    VkSemaphoreSignalInfo signal_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = timeline_a.semaphore,
        .value = 1,
    };
    VkResult signal_result = vkSignalSemaphore(a->device, &signal_info);
    uint64_t wait_value = 1;
    VkSemaphoreWaitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &timeline_b.semaphore,
        .pValues = &wait_value,
    };
    VkResult wait_result = vkWaitSemaphores(b->device, &wait_info, 1000000000ULL);
    vkshare_semaphore_destroy(a->share, &timeline_a);
    vkshare_semaphore_destroy(b->share, &timeline_b);
    if (signal_result != VK_SUCCESS || wait_result != VK_SUCCESS) {
        fprintf(stderr, "timeline external semaphore signal/wait failed: signal=%d wait=%d\n",
                (int)signal_result, (int)wait_result);
        return 1;
    }
    printf("[ok] timeline external semaphore export/import/signal/wait\n");
    if (run_pingpong(a, b, config, 1) != 0) {
        return 1;
    }
    if (buf_config) {
        if (run_buffer_pingpong(a, b, buf_config, 1) != 0) {
            return 1;
        }
    } else {
        printf("[skip] buffer timeline ping-pong skipped: no shareable buffer configuration\n");
    }
    return 0;
}

static int run_sync_fd_pingpong_image(app_device_t *a, app_device_t *b,
                                      const vkshare_image_info_t *config) {
    int rc = 1;
    int queues_used = 0;
    vkshare_image_t exported = {0};
    vkshare_image_t imported = {0};
    staging_buffer_t up = {0};
    staging_buffer_t down = {0};
    vkshare_semaphore_t ab_a[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ab_b[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ba_b[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ba_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_b[PINGPONG_ITERS] = {0};
    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    VkDeviceSize total_size = data_size * PINGPONG_ITERS;
    vkshare_semaphore_info_t si = {
        .handle_type = VKSHARE_HANDLE_SYNC_FD,
        .timeline = VK_FALSE,
        .initial_value = 0,
    };
    VkResult r = export_import_image_pair(a, b, config, &exported, &imported);
    if (r != VK_SUCCESS) {
        return 1;
    }
    if (create_staging_buffer(a, total_size, &up) != 0 || create_staging_buffer(b, total_size, &down) != 0) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        fill_pattern_variant((uint8_t *)up.mapped + (size_t)i * data_size, TEST_WIDTH, TEST_HEIGHT, i);
    }
    memset(down.mapped, 0, (size_t)total_size);
    vkFlushMappedMemoryRanges(a->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        if (vkshare_create_semaphore(a->share, &si, &ab_a[i]) != VK_SUCCESS ||
            (i < PINGPONG_ITERS - 1 && vkshare_create_semaphore(b->share, &si, &ba_b[i]) != VK_SUCCESS)) {
            fprintf(stderr, "sync_fd image pingpong create semaphore failed: %s\n", vkshare_last_error());
            goto cleanup;
        }
    }
    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = PINGPONG_ITERS,
    };
    if (vkAllocateCommandBuffers(a->device, &cmd_info, cmds_a) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd image pingpong alloc cmds A failed\n");
        goto cleanup;
    }
    cmd_info.commandPool = b->command_pool;
    if (vkAllocateCommandBuffers(b->device, &cmd_info, cmds_b) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd image pingpong alloc cmds B failed\n");
        goto cleanup;
    }
    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkBufferImageCopy copy_a = {
            .bufferOffset = data_size * i,
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
            .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
        };
        if (begin_command(cmds_a[i], "sync_fd img pp A") != 0) {
            goto cleanup;
        }
        VkImageMemoryBarrier ba = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = i > 0 ? VK_ACCESS_TRANSFER_WRITE_BIT : 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = i > 0 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = exported.image,
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmds_a[i],
                             i > 0 ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ba);
        vkCmdCopyBufferToImage(cmds_a[i], up.buffer, exported.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy_a);
        if (vkEndCommandBuffer(cmds_a[i]) != VK_SUCCESS) {
            goto cleanup;
        }
        if (begin_command(cmds_b[i], "sync_fd img pp B") != 0) {
            goto cleanup;
        }
        VkImageMemoryBarrier bb = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = imported.image,
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmds_b[i], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, NULL, 0, NULL, 1, &bb);
        vkCmdCopyImageToBuffer(cmds_b[i], imported.image, VK_IMAGE_LAYOUT_GENERAL, down.buffer, 1, &copy_a);
        if (vkEndCommandBuffer(cmds_b[i]) != VK_SUCCESS) {
            goto cleanup;
        }
    }
    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkSubmitInfo submit_a = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = i > 0 ? 1u : 0u,
            .pWaitSemaphores = i > 0 ? &ba_a[i - 1].semaphore : NULL,
            .pWaitDstStageMask = i > 0 ? &wait_stage : NULL,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_a[i],
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &ab_a[i].semaphore,
        };
        queues_used = 1;
        r = vkQueueSubmit(a->queue, 1, &submit_a, i == PINGPONG_ITERS - 1 ? a->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd image pingpong submit A[%u] failed: %d\n", i, (int)r);
            goto cleanup;
        }
        int fd_ab = -1;
        r = vkshare_export_sync_fd(a->share, &ab_a[i], &fd_ab);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd image pingpong export A->B[%u] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        r = vkshare_import_semaphore(b->share, &si, fd_ab, &ab_b[i]);
        if (fd_ab >= 0) close(fd_ab);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd image pingpong import A->B[%u] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        int b_signal = i < PINGPONG_ITERS - 1;
        VkSubmitInfo submit_b = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ab_b[i].semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_b[i],
            .signalSemaphoreCount = b_signal ? 1u : 0u,
            .pSignalSemaphores = b_signal ? &ba_b[i].semaphore : NULL,
        };
        r = vkQueueSubmit(b->queue, 1, &submit_b, i == PINGPONG_ITERS - 1 ? b->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd image pingpong submit B[%u] failed: %d\n", i, (int)r);
            goto cleanup;
        }
        if (b_signal) {
            int fd_ba = -1;
            r = vkshare_export_sync_fd(b->share, &ba_b[i], &fd_ba);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "sync_fd image pingpong export B->A[%u] failed: %s\n", i, vkshare_last_error());
                goto cleanup;
            }
            r = vkshare_import_semaphore(a->share, &si, fd_ba, &ba_a[i]);
            if (fd_ba >= 0) close(fd_ba);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "sync_fd image pingpong import B->A[%u] failed: %s\n", i, vkshare_last_error());
                goto cleanup;
            }
        }
    }
    if (wait_fence(a->device, a->fence, "sync_fd image pp A") != 0 ||
        wait_fence(b->device, b->fence, "sync_fd image pp B") != 0) {
        goto cleanup;
    }
    vkInvalidateMappedMemoryRanges(b->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        const uint8_t *got = (const uint8_t *)down.mapped + (size_t)i * data_size;
        size_t mismatch = count_pattern_mismatches_variant(got, TEST_WIDTH, TEST_HEIGHT, i);
        if (mismatch != 0) {
            fprintf(stderr, "sync_fd image pingpong pass %u mismatch: %zu pixel(s)\n", i, mismatch);
            goto cleanup;
        }
    }
    printf("[ok] image SYNC_FD pipelined ping-pong (%u GPU passes, no vkDeviceWaitIdle)\n", PINGPONG_ITERS);
    rc = 0;

cleanup:
    if (queues_used && rc != 0) {
        vkQueueWaitIdle(a->queue);
        vkQueueWaitIdle(b->queue);
    }
    if (cmds_a[0] != VK_NULL_HANDLE) vkFreeCommandBuffers(a->device, a->command_pool, PINGPONG_ITERS, cmds_a);
    if (cmds_b[0] != VK_NULL_HANDLE) vkFreeCommandBuffers(b->device, b->command_pool, PINGPONG_ITERS, cmds_b);
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        if (ab_a[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ab_a[i]);
        if (ab_b[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ab_b[i]);
        if (ba_b[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ba_b[i]);
        if (ba_a[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ba_a[i]);
    }
    destroy_staging_buffer(b, &down);
    destroy_staging_buffer(a, &up);
    if (imported.image != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(b->share, &imported);
    }
    if (exported.image != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_image_destroy(a->share, &exported);
    }
    return rc;
}

static int run_sync_fd_pingpong_buffer(app_device_t *a, app_device_t *b,
                                       const vkshare_buffer_info_t *config) {
    int rc = 1;
    int queues_used = 0;
    vkshare_buffer_t exported = {0};
    vkshare_buffer_t imported = {0};
    staging_buffer_t up = {0};
    staging_buffer_t down = {0};
    vkshare_semaphore_t ab_a[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ab_b[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ba_b[PINGPONG_ITERS] = {0};
    vkshare_semaphore_t ba_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_a[PINGPONG_ITERS] = {0};
    VkCommandBuffer cmds_b[PINGPONG_ITERS] = {0};
    VkDeviceSize data_size = config->size;
    VkDeviceSize total_size = data_size * PINGPONG_ITERS;
    vkshare_semaphore_info_t si = {
        .handle_type = VKSHARE_HANDLE_SYNC_FD,
        .timeline = VK_FALSE,
        .initial_value = 0,
    };
    VkResult r = export_import_buffer_pair(a, b, config, &exported, &imported);
    if (r != VK_SUCCESS) {
        return 1;
    }
    if (create_staging_buffer(a, total_size, &up) != 0 || create_staging_buffer(b, total_size, &down) != 0) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        fill_buffer_pattern((uint8_t *)up.mapped + (size_t)i * data_size, (size_t)data_size, i);
    }
    memset(down.mapped, 0, (size_t)total_size);
    vkFlushMappedMemoryRanges(a->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        if (vkshare_create_semaphore(a->share, &si, &ab_a[i]) != VK_SUCCESS ||
            (i < PINGPONG_ITERS - 1 && vkshare_create_semaphore(b->share, &si, &ba_b[i]) != VK_SUCCESS)) {
            fprintf(stderr, "sync_fd buffer pingpong create semaphore failed: %s\n", vkshare_last_error());
            goto cleanup;
        }
    }
    VkCommandBufferAllocateInfo cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = PINGPONG_ITERS,
    };
    if (vkAllocateCommandBuffers(a->device, &cmd_info, cmds_a) != VK_SUCCESS) {
        goto cleanup;
    }
    cmd_info.commandPool = b->command_pool;
    if (vkAllocateCommandBuffers(b->device, &cmd_info, cmds_b) != VK_SUCCESS) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkBufferCopy copy_a = {.srcOffset = data_size * i, .dstOffset = 0, .size = data_size};
        VkBufferCopy copy_b = {.srcOffset = 0, .dstOffset = data_size * i, .size = data_size};
        if (begin_command(cmds_a[i], "sync_fd buf pp A") != 0) {
            goto cleanup;
        }
        if (i > 0) {
            VkBufferMemoryBarrier barrier_a = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = exported.buffer,
                .offset = 0,
                .size = data_size,
            };
            vkCmdPipelineBarrier(cmds_a[i], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, NULL, 1, &barrier_a, 0, NULL);
        }
        vkCmdCopyBuffer(cmds_a[i], up.buffer, exported.buffer, 1, &copy_a);
        if (vkEndCommandBuffer(cmds_a[i]) != VK_SUCCESS) {
            goto cleanup;
        }
        if (begin_command(cmds_b[i], "sync_fd buf pp B") != 0) {
            goto cleanup;
        }
        vkCmdCopyBuffer(cmds_b[i], imported.buffer, down.buffer, 1, &copy_b);
        if (vkEndCommandBuffer(cmds_b[i]) != VK_SUCCESS) {
            goto cleanup;
        }
    }
    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        VkSubmitInfo submit_a = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = i > 0 ? 1u : 0u,
            .pWaitSemaphores = i > 0 ? &ba_a[i - 1].semaphore : NULL,
            .pWaitDstStageMask = i > 0 ? &wait_stage : NULL,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_a[i],
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &ab_a[i].semaphore,
        };
        queues_used = 1;
        r = vkQueueSubmit(a->queue, 1, &submit_a, i == PINGPONG_ITERS - 1 ? a->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd buffer pingpong submit A[%u] failed: %d\n", i, (int)r);
            goto cleanup;
        }
        int fd_ab = -1;
        r = vkshare_export_sync_fd(a->share, &ab_a[i], &fd_ab);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd buffer pingpong export A->B[%u] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        r = vkshare_import_semaphore(b->share, &si, fd_ab, &ab_b[i]);
        if (fd_ab >= 0) close(fd_ab);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd buffer pingpong import A->B[%u] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        int b_signal = i < PINGPONG_ITERS - 1;
        VkSubmitInfo submit_b = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ab_b[i].semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmds_b[i],
            .signalSemaphoreCount = b_signal ? 1u : 0u,
            .pSignalSemaphores = b_signal ? &ba_b[i].semaphore : NULL,
        };
        r = vkQueueSubmit(b->queue, 1, &submit_b, i == PINGPONG_ITERS - 1 ? b->fence : VK_NULL_HANDLE);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "sync_fd buffer pingpong submit B[%u] failed: %d\n", i, (int)r);
            goto cleanup;
        }
        if (b_signal) {
            int fd_ba = -1;
            r = vkshare_export_sync_fd(b->share, &ba_b[i], &fd_ba);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "sync_fd buffer pingpong export B->A[%u] failed: %s\n", i, vkshare_last_error());
                goto cleanup;
            }
            r = vkshare_import_semaphore(a->share, &si, fd_ba, &ba_a[i]);
            if (fd_ba >= 0) close(fd_ba);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "sync_fd buffer pingpong import B->A[%u] failed: %s\n", i, vkshare_last_error());
                goto cleanup;
            }
        }
    }
    if (wait_fence(a->device, a->fence, "sync_fd buffer pp A") != 0 ||
        wait_fence(b->device, b->fence, "sync_fd buffer pp B") != 0) {
        goto cleanup;
    }
    vkInvalidateMappedMemoryRanges(b->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        const uint8_t *got = (const uint8_t *)down.mapped + (size_t)i * data_size;
        size_t mismatch = count_buffer_pattern_mismatches(got, (size_t)data_size, i);
        if (mismatch != 0) {
            fprintf(stderr, "sync_fd buffer pingpong pass %u mismatch: %zu byte(s)\n", i, mismatch);
            goto cleanup;
        }
    }
    printf("[ok] buffer SYNC_FD pipelined ping-pong (%u GPU passes, no vkDeviceWaitIdle)\n", PINGPONG_ITERS);
    rc = 0;

cleanup:
    if (queues_used && rc != 0) {
        vkQueueWaitIdle(a->queue);
        vkQueueWaitIdle(b->queue);
    }
    if (cmds_a[0] != VK_NULL_HANDLE) vkFreeCommandBuffers(a->device, a->command_pool, PINGPONG_ITERS, cmds_a);
    if (cmds_b[0] != VK_NULL_HANDLE) vkFreeCommandBuffers(b->device, b->command_pool, PINGPONG_ITERS, cmds_b);
    for (uint32_t i = 0; i < PINGPONG_ITERS; ++i) {
        if (ab_a[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ab_a[i]);
        if (ab_b[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ab_b[i]);
        if (ba_b[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &ba_b[i]);
        if (ba_a[i].semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &ba_a[i]);
    }
    destroy_staging_buffer(b, &down);
    destroy_staging_buffer(a, &up);
    if (imported.buffer != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(b->share, &imported);
    }
    if (exported.buffer != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(a->share, &exported);
    }
    return rc;
}

static int run_sync_fd_suite(app_device_t *a, app_device_t *b, const vkshare_image_info_t *config,
                             const vkshare_buffer_info_t *buf_config,
                             const vkshare_caps_t *caps_a, const vkshare_caps_t *caps_b) {
    int can_run = caps_a->semaphore_sync_fd_export && caps_a->semaphore_sync_fd_import &&
                  caps_b->semaphore_sync_fd_export && caps_b->semaphore_sync_fd_import;
    if (!can_run) {
        printf("[skip] SYNC_FD semaphore tests skipped: SYNC_FD export/import unavailable\n");
        return 0;
    }

    int rc = 1;
    vkshare_image_t exported = {0};
    vkshare_image_t imported = {0};
    staging_buffer_t upload = {0};
    staging_buffer_t download = {0};
    vkshare_semaphore_t sem_a = {0};
    vkshare_semaphore_t sem_b = {0};
    vkshare_semaphore_t sem_sig = {0};
    int sync_fd = -1;
    int queues_used = 0;
    VkDeviceSize data_size = (VkDeviceSize)TEST_WIDTH * TEST_HEIGHT * 4u;
    vkshare_semaphore_info_t si = {
        .handle_type = VKSHARE_HANDLE_SYNC_FD,
        .timeline = VK_FALSE,
        .initial_value = 0,
    };
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    VkBufferImageCopy copy_region = {
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
        .imageExtent = {TEST_WIDTH, TEST_HEIGHT, 1},
    };

    if (export_import_image_pair(a, b, config, &exported, &imported) != VK_SUCCESS) {
        goto cleanup;
    }
    if (create_staging_buffer(a, data_size, &upload) != 0 ||
        create_staging_buffer(b, data_size, &download) != 0) {
        goto cleanup;
    }
    if (vkshare_create_semaphore(a->share, &si, &sem_a) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd vkshare_create_semaphore failed: %s\n", vkshare_last_error());
        goto cleanup;
    }

    /* Test 1: single-pass image roundtrip + FD_CLOEXEC + poll() readiness. */
    fill_pattern_variant((uint8_t *)upload.mapped, TEST_WIDTH, TEST_HEIGHT, 10);
    memset(download.mapped, 0, (size_t)data_size);
    vkFlushMappedMemoryRanges(a->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = upload.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS ||
        vkResetCommandPool(b->device, b->command_pool, 0) != VK_SUCCESS) {
        goto cleanup;
    }
    vkResetFences(a->device, 1, &a->fence);
    vkResetFences(b->device, 1, &b->fence);
    if (begin_command(a->command_buffer, "sync_fd t1 A") != 0) goto cleanup;
    vkCmdPipelineBarrier(a->command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                         &(VkImageMemoryBarrier){
                             .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                             .srcAccessMask = 0,
                             .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                             .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                             .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                             .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .image = exported.image,
                             .subresourceRange = range,
                         });
    vkCmdCopyBufferToImage(a->command_buffer, upload.buffer, exported.image,
                           VK_IMAGE_LAYOUT_GENERAL, 1, &copy_region);
    if (vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS) goto cleanup;

    if (begin_command(b->command_buffer, "sync_fd t1 B") != 0) goto cleanup;
    vkCmdPipelineBarrier(b->command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                         &(VkImageMemoryBarrier){
                             .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                             .srcAccessMask = 0,
                             .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                             .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                             .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                             .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .image = imported.image,
                             .subresourceRange = range,
                         });
    vkCmdCopyImageToBuffer(b->command_buffer, imported.image, VK_IMAGE_LAYOUT_GENERAL,
                           download.buffer, 1, &copy_region);
    if (vkEndCommandBuffer(b->command_buffer) != VK_SUCCESS) goto cleanup;

    queues_used = 1;
    if (vkQueueSubmit(a->queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &a->command_buffer,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &sem_a.semaphore,
        }, a->fence) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd t1 submit A failed\n");
        goto cleanup;
    }
    if (vkshare_export_sync_fd(a->share, &sem_a, &sync_fd) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd t1 export failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    if (sync_fd >= 0 && require_cloexec(sync_fd, "exported sync_fd semaphore") != 0) {
        goto cleanup;
    }
    if (vkshare_import_semaphore(b->share, &si, sync_fd, &sem_b) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd t1 import failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    if (vkQueueSubmit(b->queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &sem_b.semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &b->command_buffer,
        }, b->fence) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd t1 submit B failed\n");
        goto cleanup;
    }
    if (sync_fd >= 0) {
        struct pollfd pfd = {.fd = sync_fd, .events = POLLIN};
        int pr = poll(&pfd, 1, 5000);
        if (pr <= 0 || (pfd.revents & POLLIN) == 0) {
            fprintf(stderr, "sync_fd poll() failed: pr=%d revents=0x%x errno=%d\n",
                    pr, pfd.revents, errno);
            goto cleanup;
        }
        close(sync_fd);
        sync_fd = -1;
    }
    if (wait_fence(a->device, a->fence, "sync_fd t1 A") != 0 ||
        wait_fence(b->device, b->fence, "sync_fd t1 B") != 0) {
        goto cleanup;
    }
    vkInvalidateMappedMemoryRanges(b->device, 1, &(VkMappedMemoryRange){
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = download.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    });
    if (count_pattern_mismatches_variant((const uint8_t *)download.mapped, TEST_WIDTH, TEST_HEIGHT, 10) != 0) {
        fprintf(stderr, "sync_fd t1 image pattern mismatch\n");
        goto cleanup;
    }
    printf("[ok] SYNC_FD single-pass export/import + FD_CLOEXEC + poll() readiness\n");

    /* Test 2: fd == -1 (already signaled) import via both entry points. */
    if (vkshare_import_semaphore(b->share, &si, -1, &sem_sig) != VK_SUCCESS) {
        fprintf(stderr, "sync_fd vkshare_import_semaphore(-1) failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && vkshare_import_sync_fd(b->share, &sem_sig, -1) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd vkshare_import_sync_fd(-1) failed: %s\n", vkshare_last_error());
            goto cleanup;
        }
        if (vkResetCommandPool(b->device, b->command_pool, 0) != VK_SUCCESS) goto cleanup;
        vkResetFences(b->device, 1, &b->fence);
        if (begin_command(b->command_buffer, "sync_fd -1") != 0) goto cleanup;
        if (vkEndCommandBuffer(b->command_buffer) != VK_SUCCESS) goto cleanup;
        if (vkQueueSubmit(b->queue, 1, &(VkSubmitInfo){
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &sem_sig.semaphore,
                .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1,
                .pCommandBuffers = &b->command_buffer,
            }, b->fence) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd fd==-1 submit failed (pass %d)\n", pass);
            goto cleanup;
        }
        if (wait_fence(b->device, b->fence, "sync_fd fd==-1") != 0) goto cleanup;
    }
    vkshare_semaphore_destroy(b->share, &sem_sig);
    printf("[ok] SYNC_FD fd == -1 already-signaled import (both APIs)\n");

    /* Test 3: reusable semaphore pair across 4 fence-delimited passes. */
    for (uint32_t pass = 0; pass < 4; ++pass) {
        fill_pattern_variant((uint8_t *)upload.mapped, TEST_WIDTH, TEST_HEIGHT, 20 + pass);
        memset(download.mapped, 0, (size_t)data_size);
        vkFlushMappedMemoryRanges(a->device, 1, &(VkMappedMemoryRange){
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = upload.memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        });
        if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS ||
            vkResetCommandPool(b->device, b->command_pool, 0) != VK_SUCCESS) {
            goto cleanup;
        }
        vkResetFences(a->device, 1, &a->fence);
        vkResetFences(b->device, 1, &b->fence);
        if (begin_command(a->command_buffer, "sync_fd reuse A") != 0) goto cleanup;
        vkCmdPipelineBarrier(a->command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                             &(VkImageMemoryBarrier){
                                 .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                 .srcAccessMask = 0,
                                 .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                 .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .image = exported.image,
                                 .subresourceRange = range,
                             });
        vkCmdCopyBufferToImage(a->command_buffer, upload.buffer, exported.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &copy_region);
        if (vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS) goto cleanup;
        if (begin_command(b->command_buffer, "sync_fd reuse B") != 0) goto cleanup;
        vkCmdPipelineBarrier(b->command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                             &(VkImageMemoryBarrier){
                                 .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                 .srcAccessMask = 0,
                                 .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                                 .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .image = imported.image,
                                 .subresourceRange = range,
                             });
        vkCmdCopyImageToBuffer(b->command_buffer, imported.image, VK_IMAGE_LAYOUT_GENERAL,
                               download.buffer, 1, &copy_region);
        if (vkEndCommandBuffer(b->command_buffer) != VK_SUCCESS) goto cleanup;
        if (vkQueueSubmit(a->queue, 1, &(VkSubmitInfo){
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &a->command_buffer,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &sem_a.semaphore,
            }, a->fence) != VK_SUCCESS) {
            goto cleanup;
        }
        if (vkshare_export_sync_fd(a->share, &sem_a, &sync_fd) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd reuse export failed (pass %u): %s\n", pass, vkshare_last_error());
            goto cleanup;
        }
        if (vkshare_import_sync_fd(b->share, &sem_b, sync_fd) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd reuse import failed (pass %u): %s\n", pass, vkshare_last_error());
            goto cleanup;
        }
        if (sync_fd >= 0) {
            close(sync_fd);
            sync_fd = -1;
        }
        if (vkQueueSubmit(b->queue, 1, &(VkSubmitInfo){
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &sem_b.semaphore,
                .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1,
                .pCommandBuffers = &b->command_buffer,
            }, b->fence) != VK_SUCCESS) {
            goto cleanup;
        }
        if (wait_fence(a->device, a->fence, "sync_fd reuse A") != 0 ||
            wait_fence(b->device, b->fence, "sync_fd reuse B") != 0) {
            goto cleanup;
        }
        vkInvalidateMappedMemoryRanges(b->device, 1, &(VkMappedMemoryRange){
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = download.memory,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        });
        if (count_pattern_mismatches_variant((const uint8_t *)download.mapped, TEST_WIDTH, TEST_HEIGHT, 20 + pass) != 0) {
            fprintf(stderr, "sync_fd reuse pass %u mismatch\n", pass);
            goto cleanup;
        }
    }
    printf("[ok] SYNC_FD reusable semaphore multi-pass (4 passes)\n");

    /* Test 4: pipelined 4-pass ping-pong (image + buffer). */
    if (run_sync_fd_pingpong_image(a, b, config) != 0) {
        goto cleanup;
    }
    if (buf_config) {
        if (run_sync_fd_pingpong_buffer(a, b, buf_config) != 0) {
            goto cleanup;
        }
    } else {
        printf("[skip] buffer SYNC_FD ping-pong skipped: no shareable buffer configuration\n");
    }

    /* Test 5: FD leak check (100 submit/export/import/close cycles) + bad fd rejection. */
    if (vkshare_import_sync_fd(b->share, &sem_b, -2) == VK_SUCCESS ||
        vkshare_last_error()[0] == '\0') {
        fprintf(stderr, "expected vkshare_import_sync_fd(-2) to fail loudly\n");
        goto cleanup;
    }
    int fds_before = count_open_fds();
    for (int i = 0; i < 100; ++i) {
        if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS ||
            vkResetCommandPool(b->device, b->command_pool, 0) != VK_SUCCESS) {
            goto cleanup;
        }
        vkResetFences(a->device, 1, &a->fence);
        vkResetFences(b->device, 1, &b->fence);
        if (begin_command(a->command_buffer, "sync_fd leak A") != 0 ||
            vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS ||
            begin_command(b->command_buffer, "sync_fd leak B") != 0 ||
            vkEndCommandBuffer(b->command_buffer) != VK_SUCCESS) {
            goto cleanup;
        }
        if (vkQueueSubmit(a->queue, 1, &(VkSubmitInfo){
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &a->command_buffer,
                .signalSemaphoreCount = 1,
                .pSignalSemaphores = &sem_a.semaphore,
            }, a->fence) != VK_SUCCESS) {
            goto cleanup;
        }
        if (vkshare_export_sync_fd(a->share, &sem_a, &sync_fd) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd leak export[%d] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        if (vkshare_import_sync_fd(b->share, &sem_b, sync_fd) != VK_SUCCESS) {
            fprintf(stderr, "sync_fd leak import[%d] failed: %s\n", i, vkshare_last_error());
            goto cleanup;
        }
        if (sync_fd >= 0) {
            close(sync_fd);
            sync_fd = -1;
        }
        if (vkQueueSubmit(b->queue, 1, &(VkSubmitInfo){
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1,
                .pWaitSemaphores = &sem_b.semaphore,
                .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1,
                .pCommandBuffers = &b->command_buffer,
            }, b->fence) != VK_SUCCESS) {
            goto cleanup;
        }
        if (wait_fence(a->device, a->fence, "sync_fd leak A") != 0 ||
            wait_fence(b->device, b->fence, "sync_fd leak B") != 0) {
            goto cleanup;
        }
    }
    int fds_after = count_open_fds();
    if (fds_before >= 0 && fds_after >= 0 && fds_after != fds_before) {
        fprintf(stderr, "SYNC_FD leak detected: open fds %d -> %d\n", fds_before, fds_after);
        goto cleanup;
    }
    printf("[ok] SYNC_FD stress/leak check (100 cycles, open fds %d -> %d)\n", fds_before, fds_after);
    rc = 0;

cleanup:
    if (sync_fd >= 0) close(sync_fd);
    if (queues_used && rc != 0) {
        vkQueueWaitIdle(a->queue);
        vkQueueWaitIdle(b->queue);
    }
    if (sem_sig.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &sem_sig);
    if (sem_b.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(b->share, &sem_b);
    if (sem_a.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(a->share, &sem_a);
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

#define IPC_BUF_MAGIC 0x564B5342u /* "VKSB" */
#define IPC_BUF_VERSION 1u

typedef struct ipc_buffer_header {
    uint32_t magic;
    uint32_t version;
    uint64_t size;
    uint64_t allocation_size;
    uint64_t usage;
    int32_t handle_type;
    uint32_t flags;
    uint32_t use_semaphore;
    uint32_t reserved;
} ipc_buffer_header_t;

static int send_buf_header_with_fds(int sock_fd, const ipc_buffer_header_t *header,
                                    const int *fds, size_t fd_count) {
    struct msghdr message;
    memset(&message, 0, sizeof(message));
    struct iovec iov = {.iov_base = (void *)header, .iov_len = sizeof(*header)};
    char control[CMSG_SPACE(sizeof(int) * 2)];
    memset(control, 0, sizeof(control));
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = CMSG_SPACE(sizeof(int) * fd_count);
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&message);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int) * fd_count);
    memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * fd_count);
    ssize_t sent;
    do {
        sent = sendmsg(sock_fd, &message, 0);
    } while (sent < 0 && errno == EINTR);
    return sent == (ssize_t)sizeof(*header) ? 0 : 1;
}

static int recv_buf_header_with_fds(int sock_fd, ipc_buffer_header_t *header,
                                    int *fds, size_t max_fds, size_t *out_fd_count) {
    *out_fd_count = 0;
    struct msghdr message;
    memset(&message, 0, sizeof(message));
    struct iovec iov = {.iov_base = header, .iov_len = sizeof(*header)};
    char control[CMSG_SPACE(sizeof(int) * 2)];
    memset(control, 0, sizeof(control));
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    ssize_t received;
    do {
        received = recvmsg(sock_fd, &message, MSG_CMSG_CLOEXEC);
    } while (received < 0 && errno == EINTR);
    if (received != (ssize_t)sizeof(*header) || (message.msg_flags & (MSG_CTRUNC | MSG_TRUNC)) != 0) {
        return 1;
    }
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&message); cmsg != NULL; cmsg = CMSG_NXTHDR(&message, cmsg)) {
        if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) {
            continue;
        }
        size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        const int *received_fds = (const int *)CMSG_DATA(cmsg);
        for (size_t i = 0; i < count; ++i) {
            if (*out_fd_count < max_fds) {
                fds[(*out_fd_count)++] = received_fds[i];
            } else {
                close(received_fds[i]);
            }
        }
    }
    return 0;
}

static int run_buffer_ipc_consumer(int sock_fd) {
    setvbuf(stdout, NULL, _IONBF, 0);
    set_socket_timeout(sock_fd, 30);
    vkshare_buffer_t imported = {0};
    vkshare_semaphore_t semaphore = {0};
    staging_buffer_t download = {0};
    app_device_t b = {0};
    VkInstance instance = VK_NULL_HANDLE;
    int buf_fd = -1;
    int sem_fd = -1;
    int rc = 1;
    int fds[2] = {-1, -1};
    size_t fd_count = 0;
    ipc_buffer_header_t header;

    if (recv_buf_header_with_fds(sock_fd, &header, fds, 2, &fd_count) != 0 ||
        header.magic != IPC_BUF_MAGIC || header.version != IPC_BUF_VERSION) {
        fprintf(stderr, "[ipc-buffer-consumer] failed to receive valid IPC header + fds\n");
        for (size_t i = 0; i < fd_count; ++i) close(fds[i]);
        goto cleanup;
    }
    size_t expected_fds = header.use_semaphore ? 2u : 1u;
    if (fd_count != expected_fds) {
        fprintf(stderr, "[ipc-buffer-consumer] expected %zu fds, got %zu\n", expected_fds, fd_count);
        for (size_t i = 0; i < fd_count; ++i) close(fds[i]);
        goto cleanup;
    }
    buf_fd = fds[0];
    if (header.use_semaphore) {
        sem_fd = fds[1];
    }
    if (require_cloexec(buf_fd, "received buffer") != 0 ||
        (header.use_semaphore && require_cloexec(sem_fd, "received semaphore") != 0)) {
        goto cleanup;
    }
    if (create_instance(&instance) != 0) {
        goto cleanup;
    }
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    if (pick_physical_device(instance, &physical_device, &queue_family) != 0 ||
        create_app_device(instance, physical_device, queue_family, "ipc-buffer-consumer", &b) != 0) {
        goto cleanup;
    }
    vkshare_buffer_info_t info = {
        .size = (VkDeviceSize)header.size,
        .usage = (VkBufferUsageFlags)header.usage,
        .handle_type = (vkshare_handle_type_t)header.handle_type,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = (VkBufferCreateFlags)header.flags,
    };
    VkResult r = vkshare_import_buffer(b.share, &info, buf_fd, &imported);
    close(buf_fd);
    buf_fd = -1;
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[ipc-buffer-consumer] vkshare_import_buffer failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (imported.size != (VkDeviceSize)header.size || imported.allocation_size < (VkDeviceSize)header.size) {
        fprintf(stderr, "[ipc-buffer-consumer] metadata mismatch: header(size=%llu alloc=%llu) imported(size=%llu alloc=%llu)\n",
                (unsigned long long)header.size, (unsigned long long)header.allocation_size,
                (unsigned long long)imported.size, (unsigned long long)imported.allocation_size);
        goto cleanup;
    }
    if (header.use_semaphore) {
        vkshare_semaphore_info_t sem_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_import_semaphore(b.share, &sem_info, sem_fd, &semaphore);
        close(sem_fd);
        sem_fd = -1;
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[ipc-buffer-consumer] vkshare_import_semaphore failed: %d (%s)\n", (int)r,
                    vkshare_last_error());
            goto cleanup;
        }
    }
    if (send_byte(sock_fd, 'R') != 0) {
        fprintf(stderr, "[ipc-buffer-consumer] failed to send ready\n");
        goto cleanup;
    }
    char go = 0;
    if (recv_byte(sock_fd, &go) != 0 || go != 'G') {
        fprintf(stderr, "[ipc-buffer-consumer] failed waiting for go\n");
        goto cleanup;
    }

    VkDeviceSize data_size = (VkDeviceSize)header.size;
    if (create_staging_buffer(&b, data_size, &download) != 0) {
        goto cleanup;
    }
    memset(download.mapped, 0, (size_t)data_size);
    if (vkResetCommandPool(b.device, b.command_pool, 0) != VK_SUCCESS) {
        fprintf(stderr, "[ipc-buffer-consumer] reset command pool failed\n");
        goto cleanup;
    }
    vkResetFences(b.device, 1, &b.fence);
    if (begin_command(b.command_buffer, "ipc-buffer-consumer") != 0) {
        goto cleanup;
    }
    VkBufferCopy copy = {.srcOffset = 0, .dstOffset = 0, .size = data_size};
    vkCmdCopyBuffer(b.command_buffer, imported.buffer, download.buffer, 1, &copy);
    if (vkEndCommandBuffer(b.command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "[ipc-buffer-consumer] end command buffer failed\n");
        goto cleanup;
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = header.use_semaphore ? 1u : 0u,
        .pWaitSemaphores = header.use_semaphore ? &semaphore.semaphore : NULL,
        .pWaitDstStageMask = header.use_semaphore ? &wait_stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &b.command_buffer,
    };
    r = vkQueueSubmit(b.queue, 1, &submit, b.fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[ipc-buffer-consumer] vkQueueSubmit failed: %d\n", (int)r);
        goto cleanup;
    }
    if (wait_fence(b.device, b.fence, "ipc-buffer-consumer") != 0) {
        goto cleanup;
    }
    VkMappedMemoryRange invalidate_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = download.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(b.device, 1, &invalidate_range);
    size_t mismatches = count_buffer_pattern_mismatches((const uint8_t *)download.mapped, (size_t)data_size, 7);
    if (mismatches != 0) {
        fprintf(stderr, "[ipc-buffer-consumer] pattern mismatch: %zu byte(s)\n", mismatches);
        goto cleanup;
    }
    if (check_validation_clean("ipc-buffer-consumer") != 0) {
        goto cleanup;
    }
    printf("[ipc-buffer-consumer] imported %llu bytes (alloc=%llu) and verified pattern\n",
           (unsigned long long)imported.size, (unsigned long long)imported.allocation_size);
    if (send_byte(sock_fd, 'D') != 0) {
        fprintf(stderr, "[ipc-buffer-consumer] failed to send done\n");
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (buf_fd >= 0) close(buf_fd);
    if (sem_fd >= 0) close(sem_fd);
    destroy_staging_buffer(&b, &download);
    if (semaphore.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(b.share, &semaphore);
    }
    if (imported.buffer != VK_NULL_HANDLE || imported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(b.share, &imported);
    }
    destroy_app_device(&b);
    destroy_instance(instance);
    close(sock_fd);
    return rc;
}

static int run_buffer_ipc_producer(app_device_t *a, const vkshare_buffer_info_t *config) {
    int sv[2] = {-1, -1};
    pid_t child_pid = -1;
    int rc = 1;
    int buf_fd = -1;
    int sem_fd = -1;
    int child_reaped = 0;
    int submitted = 0;
    vkshare_buffer_t exported = {0};
    vkshare_semaphore_t sem_a = {0};
    staging_buffer_t upload = {0};

    if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) {
        fprintf(stderr, "socketpair failed: %s\n", strerror(errno));
        return 1;
    }
    set_socket_timeout(sv[0], 30);
    child_pid = fork();
    if (child_pid < 0) {
        fprintf(stderr, "fork failed: %s\n", strerror(errno));
        goto cleanup;
    }
    if (child_pid == 0) {
        close(sv[0]);
        char fd_arg[32];
        snprintf(fd_arg, sizeof(fd_arg), "%d", sv[1]);
        execl("/proc/self/exe", "vkshare_test", "--ipc-buffer-consumer", fd_arg, (char *)NULL);
        fprintf(stderr, "execl buffer consumer failed: %s\n", strerror(errno));
        _exit(127);
    }
    close(sv[1]);
    sv[1] = -1;

    VkResult r = vkshare_export_buffer(a->share, config, &exported, &buf_fd);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "IPC export buffer failed: %d (%s)\n", (int)r, vkshare_last_error());
        goto cleanup;
    }
    if (require_cloexec(buf_fd, "IPC exported buffer") != 0) {
        goto cleanup;
    }
    vkshare_caps_t caps = {0};
    vkshare_device_caps(a->share, &caps);
    int use_semaphore = caps.semaphore_opaque_fd_export && caps.semaphore_opaque_fd_import;
    if (use_semaphore) {
        vkshare_semaphore_info_t sem_info = {
            .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        r = vkshare_export_semaphore(a->share, &sem_info, &sem_a, &sem_fd);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "IPC export semaphore failed: %d (%s)\n", (int)r, vkshare_last_error());
            goto cleanup;
        }
        if (require_cloexec(sem_fd, "IPC exported semaphore") != 0) {
            goto cleanup;
        }
    }

    ipc_buffer_header_t header;
    memset(&header, 0, sizeof(header));
    header.magic = IPC_BUF_MAGIC;
    header.version = IPC_BUF_VERSION;
    header.size = (uint64_t)exported.size;
    header.allocation_size = (uint64_t)exported.allocation_size;
    header.usage = (uint64_t)config->usage;
    header.handle_type = (int32_t)config->handle_type;
    header.flags = (uint32_t)config->flags;
    header.use_semaphore = use_semaphore ? 1u : 0u;
    int pass_fds[2] = {buf_fd, sem_fd};
    if (send_buf_header_with_fds(sv[0], &header, pass_fds, use_semaphore ? 2u : 1u) != 0) {
        fprintf(stderr, "IPC buffer sendmsg failed: %s\n", strerror(errno));
        goto cleanup;
    }
    close(buf_fd);
    buf_fd = -1;
    if (sem_fd >= 0) {
        close(sem_fd);
        sem_fd = -1;
    }

    char ready = 0;
    if (recv_byte(sv[0], &ready) != 0 || ready != 'R') {
        fprintf(stderr, "IPC buffer child did not become ready\n");
        goto cleanup;
    }

    VkDeviceSize data_size = config->size;
    if (create_staging_buffer(a, data_size, &upload) != 0) {
        goto cleanup;
    }
    fill_buffer_pattern((uint8_t *)upload.mapped, (size_t)data_size, 7);
    VkMappedMemoryRange flush_range = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = upload.memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(a->device, 1, &flush_range);
    if (vkResetCommandPool(a->device, a->command_pool, 0) != VK_SUCCESS) {
        fprintf(stderr, "IPC buffer reset command pool failed\n");
        goto cleanup;
    }
    vkResetFences(a->device, 1, &a->fence);
    if (begin_command(a->command_buffer, "ipc-buffer-producer") != 0) {
        goto cleanup;
    }
    VkBufferCopy copy = {.srcOffset = 0, .dstOffset = 0, .size = data_size};
    vkCmdCopyBuffer(a->command_buffer, upload.buffer, exported.buffer, 1, &copy);
    if (vkEndCommandBuffer(a->command_buffer) != VK_SUCCESS) {
        fprintf(stderr, "IPC buffer end command buffer failed\n");
        goto cleanup;
    }
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->command_buffer,
        .signalSemaphoreCount = use_semaphore ? 1u : 0u,
        .pSignalSemaphores = use_semaphore ? &sem_a.semaphore : NULL,
    };
    r = vkQueueSubmit(a->queue, 1, &submit, a->fence);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "IPC buffer vkQueueSubmit failed: %d\n", (int)r);
        goto cleanup;
    }
    submitted = 1;
    if (!use_semaphore && wait_fence(a->device, a->fence, "ipc buffer producer") != 0) {
        goto cleanup;
    }
    if (send_byte(sv[0], 'G') != 0) {
        fprintf(stderr, "IPC buffer failed to send go\n");
        goto cleanup;
    }
    char done = 0;
    if (recv_byte(sv[0], &done) != 0 || done != 'D') {
        fprintf(stderr, "IPC buffer consumer did not report done\n");
        goto cleanup;
    }
    if (wait_fence(a->device, a->fence, "ipc-buffer-producer") != 0) {
        goto cleanup;
    }
    int status = 0;
    if (waitpid(child_pid, &status, 0) < 0) {
        fprintf(stderr, "waitpid failed: %s\n", strerror(errno));
        goto cleanup;
    }
    child_reaped = 1;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "IPC buffer consumer exited abnormally (status=0x%x)\n", status);
        goto cleanup;
    }
    if (check_validation_clean("ipc-buffer-producer") != 0) {
        goto cleanup;
    }
    printf("[ok] cross-process buffer IPC: fd passed via SCM_RIGHTS, pattern verified (size=%llu handle_type=%d)\n",
           (unsigned long long)exported.size, (int)config->handle_type);
    rc = 0;

cleanup:
    if (buf_fd >= 0) close(buf_fd);
    if (sem_fd >= 0) close(sem_fd);
    if (sv[0] >= 0) close(sv[0]);
    if (sv[1] >= 0) close(sv[1]);
    if (child_pid > 0 && !child_reaped) {
        kill(child_pid, SIGKILL);
        waitpid(child_pid, NULL, 0);
    }
    if (submitted && rc != 0) {
        vkQueueWaitIdle(a->queue);
    }
    destroy_staging_buffer(a, &upload);
    if (sem_a.semaphore != VK_NULL_HANDLE) {
        vkshare_semaphore_destroy(a->share, &sem_a);
    }
    if (exported.buffer != VK_NULL_HANDLE || exported.memory != VK_NULL_HANDLE) {
        vkshare_buffer_destroy(a->share, &exported);
    }
    return rc;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--ipc-consumer") == 0) {
        return run_ipc_consumer(atoi(argv[2]));
    }
    if (argc >= 3 && strcmp(argv[1], "--ipc-buffer-consumer") == 0) {
        return run_buffer_ipc_consumer(atoi(argv[2]));
    }
    if (argc >= 2 && strcmp(argv[1], "--ipc") != 0 && strcmp(argv[1], "--ipc-buffer") != 0 &&
        strcmp(argv[1], "--timeline") != 0 && strcmp(argv[1], "--sync-fd") != 0) {
        fprintf(stderr, "usage: %s [--ipc | --ipc-buffer | --timeline | --sync-fd | --ipc-consumer <fd> | --ipc-buffer-consumer <fd>]\n", argv[0]);
        return 2;
    }
    int ipc_only = argc >= 2 && strcmp(argv[1], "--ipc") == 0;
    int ipc_buffer_only = argc >= 2 && strcmp(argv[1], "--ipc-buffer") == 0;
    int timeline_only = argc >= 2 && strcmp(argv[1], "--timeline") == 0;
    int sync_fd_only = argc >= 2 && strcmp(argv[1], "--sync-fd") == 0;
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
           "buf_opaque(export=%u import=%u) buf_dma_buf(export=%u import=%u) "
           "sem_opaque(export=%u import=%u) sem_sync_fd(export=%u import=%u) timeline=%u\n",
           caps_a.external_memory_fd, caps_a.external_semaphore_fd, caps_a.external_memory_dma_buf,
           caps_a.image_drm_format_modifier, caps_a.opaque_fd_buffer_export,
           caps_a.opaque_fd_buffer_import, caps_a.dma_buf_buffer_export, caps_a.dma_buf_buffer_import,
           caps_a.semaphore_opaque_fd_export, caps_a.semaphore_opaque_fd_import,
           caps_a.semaphore_sync_fd_export, caps_a.semaphore_sync_fd_import,
           caps_a.timeline_semaphore);

    if (!caps_a.external_memory_fd || !caps_b.external_memory_fd) {
        if (env_truthy("VKSHARE_REQUIRE_INTEROP")) {
            fprintf(stderr, "VKSHARE_REQUIRE_INTEROP=1 but VK_KHR_external_memory_fd is not enabled\n");
            goto cleanup;
        }
        printf("[skip] interop image tests skipped: VK_KHR_external_memory_fd not enabled\n");
        rc = 0;
        goto cleanup;
    }

    vkshare_image_info_t configs[3];
    const char *labels[3];
    int config_count = 0;
    if (select_image_configs(a.share, &caps_a, configs, labels, &config_count) != 0) {
        goto cleanup;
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

    vkshare_buffer_info_t buf_configs[2];
    const char *buf_labels[2];
    int buf_config_count = 0;
    if (select_buffer_configs(a.share, &caps_a, buf_configs, buf_labels, &buf_config_count) != 0) {
        goto cleanup;
    }

    if (ipc_only) {
        if (run_ipc_producer(&a, &configs[0]) != 0) {
            goto cleanup;
        }
        printf("vkshare IPC test PASSED\n");
        rc = 0;
        goto cleanup;
    }
    if (ipc_buffer_only) {
        if (buf_config_count == 0) {
            if (env_truthy("VKSHARE_REQUIRE_INTEROP")) {
                fprintf(stderr, "VKSHARE_REQUIRE_INTEROP=1 but no exportable/importable buffer configuration was found\n");
                goto cleanup;
            }
            printf("[skip] buffer IPC test skipped: no shareable buffer configuration\n");
            rc = 0;
            goto cleanup;
        }
        if (run_buffer_ipc_producer(&a, &buf_configs[0]) != 0) {
            goto cleanup;
        }
        printf("vkshare buffer IPC test PASSED\n");
        rc = 0;
        goto cleanup;
    }
    if (timeline_only) {
        if (run_timeline_suite(&a, &b, &configs[0], buf_config_count > 0 ? &buf_configs[0] : NULL,
                               &caps_a, &caps_b) != 0) {
            goto cleanup;
        }
        if (check_validation_clean("vkshare_test --timeline") != 0) {
            goto cleanup;
        }
        printf("vkshare timeline test PASSED\n");
        rc = 0;
        goto cleanup;
    }
    if (sync_fd_only) {
        if (run_sync_fd_suite(&a, &b, &configs[0], buf_config_count > 0 ? &buf_configs[0] : NULL,
                              &caps_a, &caps_b) != 0) {
            goto cleanup;
        }
        if (check_validation_clean("vkshare_test --sync-fd") != 0) {
            goto cleanup;
        }
        printf("vkshare sync_fd test PASSED\n");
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

    if (use_semaphores) {
        if (run_pingpong(&a, &b, &configs[0], 0) != 0) {
            goto cleanup;
        }
    } else {
        printf("[skip] binary ping-pong skipped: OPAQUE_FD external semaphores unavailable\n");
    }

    if (run_stress_and_fd_errors(&a, &b, &configs[0], &caps_a, &caps_b) != 0) {
        goto cleanup;
    }

    if (buf_config_count == 0) {
        if (env_truthy("VKSHARE_REQUIRE_INTEROP")) {
            fprintf(stderr, "VKSHARE_REQUIRE_INTEROP=1 but no exportable/importable buffer configuration was found\n");
            goto cleanup;
        }
        printf("[skip] buffer tests skipped: no shareable buffer configuration\n");
    } else {
        for (int i = 0; i < buf_config_count; ++i) {
            if (run_buffer_roundtrip(&a, &b, &buf_configs[i], use_semaphores, buf_labels[i]) != 0) {
                goto cleanup;
            }
        }
        if (use_semaphores) {
            if (run_buffer_pingpong(&a, &b, &buf_configs[0], 0) != 0) {
                goto cleanup;
            }
        } else {
            printf("[skip] buffer binary ping-pong skipped: OPAQUE_FD external semaphores unavailable\n");
        }
        if (run_buffer_stress_and_errors(&a, &b, &buf_configs[0]) != 0) {
            goto cleanup;
        }
    }

    vkshare_image_info_t base_info = default_image_info();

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
        vkshare_image_info_t sync_img = base_info;
        sync_img.handle_type = VKSHARE_HANDLE_SYNC_FD;
        if (vkshare_query_image_support(a.share, &sync_img, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD image query to fail loudly\n");
            goto cleanup;
        }
        vkshare_buffer_info_t sync_buf = default_buffer_info(VKSHARE_HANDLE_SYNC_FD);
        if (vkshare_query_buffer_support(a.share, &sync_buf, &f) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD buffer query to fail loudly\n");
            goto cleanup;
        }
        vkshare_semaphore_info_t sync_sem = {
            .handle_type = VKSHARE_HANDLE_SYNC_FD,
            .timeline = VK_FALSE,
            .initial_value = 0,
        };
        if (vkshare_export_semaphore(a.share, &sync_sem, &bad, &bad_fd) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD vkshare_export_semaphore to fail loudly\n");
            goto cleanup;
        }
        vkshare_semaphore_info_t sync_timeline = {
            .handle_type = VKSHARE_HANDLE_SYNC_FD,
            .timeline = VK_TRUE,
            .initial_value = 0,
        };
        if (vkshare_create_semaphore(a.share, &sync_timeline, &bad) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD timeline vkshare_create_semaphore to fail loudly\n");
            goto cleanup;
        }
        if (vkshare_import_semaphore(b.share, &sync_timeline, -1, &bad) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD timeline vkshare_import_semaphore to fail loudly\n");
            goto cleanup;
        }
        if (vkshare_import_semaphore(b.share, &sync_sem, -2, &bad) == VK_SUCCESS ||
            vkshare_last_error()[0] == '\0') {
            fprintf(stderr, "expected SYNC_FD fd==-2 import to fail loudly\n");
            goto cleanup;
        }
        if (use_semaphores) {
            vkshare_semaphore_info_t op_sem = {
                .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
                .timeline = VK_FALSE,
                .initial_value = 0,
            };
            vkshare_semaphore_t op = {0};
            if (vkshare_create_semaphore(a.share, &op_sem, &op) == VK_SUCCESS) {
                int sfd = -1;
                VkResult sr = vkshare_export_sync_fd(a.share, &op, &sfd);
                vkshare_semaphore_destroy(a.share, &op);
                if (sr == VK_SUCCESS || vkshare_last_error()[0] == '\0') {
                    if (sfd >= 0) close(sfd);
                    fprintf(stderr, "expected vkshare_export_sync_fd on OPAQUE_FD semaphore to fail loudly\n");
                    goto cleanup;
                }
            }
        }
        printf("[ok] loud error paths\n");
    }

    if (check_validation_clean("vkshare_test") != 0) {
        goto cleanup;
    }
    printf("vkshare test PASSED\n");
    rc = 0;

cleanup:
    destroy_app_device(&b);
    destroy_app_device(&a);
    if (check_validation_clean("cleanup") != 0) {
        rc = 1;
    }
    destroy_instance(instance);
    return rc;
}

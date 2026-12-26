/*
 * vkshare — generic Linux Vulkan external memory + external semaphore bridge.
 *
 * Uses only standard Vulkan extensions; never creates a VkDevice or VkQueue and
 * never submits work on the caller's behalf.
 */
#include "vkshare.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static _Thread_local char g_last_error[512] = "";

struct vkshare_device {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkPhysicalDeviceMemoryProperties memory_properties;

    PFN_vkGetMemoryFdKHR get_memory_fd;
    PFN_vkGetMemoryFdPropertiesKHR get_memory_fd_properties;
    PFN_vkGetSemaphoreFdKHR get_semaphore_fd;
    PFN_vkImportSemaphoreFdKHR import_semaphore_fd;
    PFN_vkGetImageDrmFormatModifierPropertiesEXT get_image_drm_format_modifier_properties;

    VkBool32 has_external_memory_fd_ext;
    VkBool32 has_dma_buf_ext;
    VkBool32 has_external_semaphore_fd_ext;
    VkBool32 has_image_drm_format_modifier_ext;
    VkBool32 timeline_semaphore;
};

static void clear_error(void) {
    g_last_error[0] = '\0';
}

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

static const char *vk_result_name(VkResult result) {
    switch (result) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_FRAGMENTATION: return "VK_ERROR_FRAGMENTATION";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS";
        default: return "VK_ERROR_<unknown>";
    }
}

static VkBool32 has_device_extension(VkPhysicalDevice physical_device, const char *name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical_device, NULL, &count, NULL) != VK_SUCCESS || count == 0) {
        return VK_FALSE;
    }
    VkExtensionProperties *props = (VkExtensionProperties *)calloc(count, sizeof(*props));
    if (!props) {
        return VK_FALSE;
    }
    VkBool32 found = VK_FALSE;
    if (vkEnumerateDeviceExtensionProperties(physical_device, NULL, &count, props) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(props[i].extensionName, name) == 0) {
                found = VK_TRUE;
                break;
            }
        }
    }
    free(props);
    return found;
}

static VkBool32 drm_modifier_plane_count(const vkshare_device_t *device,
                                         VkFormat format,
                                         uint64_t modifier,
                                         uint32_t *out_plane_count) {
    VkDrmFormatModifierPropertiesListEXT modifier_list = {
        .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
    };
    VkFormatProperties2 format_properties = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &modifier_list,
    };
    vkGetPhysicalDeviceFormatProperties2(device->physical_device, format, &format_properties);
    uint32_t count = modifier_list.drmFormatModifierCount;
    if (count == 0) {
        return VK_FALSE;
    }
    VkDrmFormatModifierPropertiesEXT *modifiers =
        (VkDrmFormatModifierPropertiesEXT *)calloc(count, sizeof(*modifiers));
    if (!modifiers) {
        return VK_FALSE;
    }
    modifier_list.drmFormatModifierCount = count;
    modifier_list.pDrmFormatModifierProperties = modifiers;
    memset(&format_properties, 0, sizeof(format_properties));
    format_properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    format_properties.pNext = &modifier_list;
    vkGetPhysicalDeviceFormatProperties2(device->physical_device, format, &format_properties);
    VkBool32 found = VK_FALSE;
    for (uint32_t i = 0; i < modifier_list.drmFormatModifierCount; ++i) {
        if (modifiers[i].drmFormatModifier == modifier) {
            *out_plane_count = modifiers[i].drmFormatModifierPlaneCount;
            found = VK_TRUE;
            break;
        }
    }
    free(modifiers);
    return found;
}

static VkResult ensure_fd_cloexec(int fd, const char *what) {
    errno = 0;
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0) {
        set_error("fcntl(F_GETFD) on exported %s fd %d failed: %s", what, fd, strerror(errno));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((flags & FD_CLOEXEC) == 0) {
        if (fcntl(fd, F_SETFD, flags | FD_CLOEXEC) != 0) {
            set_error("fcntl(F_SETFD, FD_CLOEXEC) on exported %s fd %d failed: %s", what, fd, strerror(errno));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    return VK_SUCCESS;
}

static int dup_cloexec(int fd) {
    int out = -1;
#ifdef F_DUPFD_CLOEXEC
    out = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (out >= 0 || errno != EINVAL) {
        return out;
    }
#endif
    out = dup(fd);
    if (out >= 0) {
        (void)fcntl(out, F_SETFD, FD_CLOEXEC);
    }
    return out;
}

static VkResult validate_import_fd_size(int fd, VkDeviceSize required_size, const char *what) {
    struct stat st;
    if (fstat(fd, &st) != 0) {
        set_error("fstat(%d) failed: %s", fd, strerror(errno));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (st.st_size <= 0) {
        /* Some exporters report zero st_size; fall back to lseek if supported. */
        off_t position = lseek(fd, 0, SEEK_CUR);
        if (position >= 0) {
            off_t end = lseek(fd, 0, SEEK_END);
            if (end > 0) {
                (void)lseek(fd, position, SEEK_SET);
                st.st_size = (off_t)end;
            }
        }
    }
    if (st.st_size > 0 && (uint64_t)st.st_size < (uint64_t)required_size) {
        set_error("import fd is too small (%lld bytes) for the requested %s (%llu bytes); "
                  "check metadata",
                  (long long)st.st_size, what, (unsigned long long)required_size);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    return VK_SUCCESS;
}

static VkImageAspectFlagBits format_aspect(VkFormat format) {
    switch (format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

static VkResult map_memory_handle_type(vkshare_handle_type_t handle_type,
                                        VkExternalMemoryHandleTypeFlagBits *out_bit) {
    switch (handle_type) {
        case VKSHARE_HANDLE_DMA_BUF:
            *out_bit = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            return VK_SUCCESS;
        case VKSHARE_HANDLE_OPAQUE_FD:
            *out_bit = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            return VK_SUCCESS;
        case VKSHARE_HANDLE_SYNC_FD:
            set_error("VKSHARE_HANDLE_SYNC_FD is for binary external semaphores only, not memory");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        default:
            set_error("unknown handle type %d (expected VKSHARE_HANDLE_DMA_BUF or VKSHARE_HANDLE_OPAQUE_FD)",
                      (int)handle_type);
            return VK_ERROR_INITIALIZATION_FAILED;
    }
}

static VkResult validate_image_info_common(const vkshare_device_t *device,
                                           const vkshare_image_info_t *info,
                                           VkBool32 allow_auto_modifier) {
    VkExternalMemoryHandleTypeFlagBits handle_bit;
    if (!device || !info) {
        set_error("device and info must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->width == 0 || info->height == 0) {
        set_error("image extent must be non-zero (got %ux%u)", info->width, info->height);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->format == VK_FORMAT_UNDEFINED) {
        set_error("image format must not be VK_FORMAT_UNDEFINED");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->usage == 0) {
        set_error("image usage must include at least one VkImageUsageFlagBits");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->tiling != VK_IMAGE_TILING_LINEAR &&
        info->tiling != VK_IMAGE_TILING_OPTIMAL &&
        info->tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        set_error("unsupported image tiling %d (expected LINEAR, OPTIMAL, or DRM_FORMAT_MODIFIER_EXT)",
                  (int)info->tiling);
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        if (info->drm_modifier == VKSHARE_DRM_MODIFIER_AUTO && !allow_auto_modifier) {
            set_error("DRM_FORMAT_MODIFIER_EXT tiling requires an explicit modifier here; "
                      "resolve VKSHARE_DRM_MODIFIER_AUTO with vkshare_find_drm_modifier() first");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    } else if (info->drm_modifier != 0) {
        set_error("drm_modifier must be 0 unless tiling is VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (info->memory_type_index != VKSHARE_INVALID_MEMORY_TYPE &&
        info->memory_type_index >= device->memory_properties.memoryTypeCount) {
        set_error("memory_type_index %u is out of range (device has %u memory types)",
                  info->memory_type_index, device->memory_properties.memoryTypeCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

static VkResult validate_buffer_info_common(const vkshare_device_t *device,
                                            const vkshare_buffer_info_t *info) {
    VkExternalMemoryHandleTypeFlagBits handle_bit;
    if (!device || !info) {
        set_error("device and info must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->size == 0) {
        set_error("buffer size must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->usage == 0) {
        set_error("buffer usage must include at least one VkBufferUsageFlagBits");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkBufferCreateFlags sparse_flags =
        VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
        VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
        VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    if ((info->flags & sparse_flags) != 0) {
        set_error("sparse buffer flags (0x%x) are not supported by vkshare", info->flags);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (info->memory_type_index != VKSHARE_INVALID_MEMORY_TYPE &&
        info->memory_type_index >= device->memory_properties.memoryTypeCount) {
        set_error("memory_type_index %u is out of range (device has %u memory types)",
                  info->memory_type_index, device->memory_properties.memoryTypeCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

static VkResult query_buffer_support_impl(const vkshare_device_t *device,
                                          const vkshare_buffer_info_t *info,
                                          VkExternalMemoryFeatureFlags *out_features) {
    VkExternalMemoryHandleTypeFlagBits handle_bit;
    VkResult r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    *out_features = 0;
    if (info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        return VK_SUCCESS;
    }
    VkPhysicalDeviceExternalBufferInfo ext_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .flags = info->flags,
        .usage = info->usage,
        .handleType = handle_bit,
    };
    VkExternalBufferProperties ext_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
    };
    vkGetPhysicalDeviceExternalBufferProperties(device->physical_device, &ext_info, &ext_props);
    *out_features = ext_props.externalMemoryProperties.externalMemoryFeatures;
    return VK_SUCCESS;
}

static VkResult create_external_buffer(const vkshare_device_t *device,
                                       const vkshare_buffer_info_t *info,
                                       VkExternalMemoryHandleTypeFlagBits handle_bit,
                                       VkBuffer *out_buffer) {
    VkExternalMemoryBufferCreateInfo ext_info = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = handle_bit,
    };
    VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_info,
        .flags = info->flags,
        .size = info->size,
        .usage = info->usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult r = vkCreateBuffer(device->device, &buffer_info, NULL, &buffer);
    if (r != VK_SUCCESS) {
        set_error("vkCreateBuffer failed (%s)", vk_result_name(r));
        return r;
    }
    *out_buffer = buffer;
    return VK_SUCCESS;
}

static void get_buffer_memory_requirements(const vkshare_device_t *device,
                                           VkBuffer buffer,
                                           VkMemoryRequirements *out_requirements,
                                           VkMemoryDedicatedRequirements *out_dedicated) {
    VkBufferMemoryRequirementsInfo2 requirements_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
        .buffer = buffer,
    };
    memset(out_dedicated, 0, sizeof(*out_dedicated));
    out_dedicated->sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    VkMemoryRequirements2 requirements = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        .pNext = out_dedicated,
    };
    vkGetBufferMemoryRequirements2(device->device, &requirements_info, &requirements);
    *out_requirements = requirements.memoryRequirements;
}

static VkBool32 should_use_dedicated_buffer_allocation(VkExternalMemoryFeatureFlags features,
                                                       const VkMemoryDedicatedRequirements *dedicated) {
    return (VkBool32)(((features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0) ||
                      (dedicated->requiresDedicatedAllocation != VK_FALSE) ||
                      (dedicated->prefersDedicatedAllocation != VK_FALSE));
}

static VkResult query_image_support_impl(const vkshare_device_t *device,
                                         const vkshare_image_info_t *info,
                                         VkExternalMemoryFeatureFlags *out_features) {
    VkExternalMemoryHandleTypeFlagBits handle_bit;
    VkResult r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    *out_features = 0;
    if (info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        return VK_SUCCESS;
    }
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        if (!device->has_image_drm_format_modifier_ext) {
            return VK_SUCCESS;
        }
        if (info->drm_modifier != VKSHARE_DRM_MODIFIER_AUTO) {
            uint32_t plane_count = 0;
            if (!drm_modifier_plane_count(device, info->format, info->drm_modifier, &plane_count)) {
                return VK_SUCCESS;
            }
            if (plane_count != 1) {
                set_error("DRM modifier 0x%llx requires %u memory planes; vkshare supports single-plane "
                          "DRM modifiers only",
                          (unsigned long long)info->drm_modifier, plane_count);
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
    }

    VkPhysicalDeviceExternalImageFormatInfo external_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .handleType = handle_bit,
    };
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = info->drm_modifier,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkPhysicalDeviceImageFormatInfo2 format_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .format = info->format,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = info->tiling,
        .usage = info->usage,
        .flags = info->flags,
    };
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        format_info.pNext = &modifier_info;
        modifier_info.pNext = &external_info;
    } else {
        format_info.pNext = &external_info;
    }

    VkExternalImageFormatProperties external_properties = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    };
    VkImageFormatProperties2 format_properties = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        .pNext = &external_properties,
    };
    r = vkGetPhysicalDeviceImageFormatProperties2(device->physical_device, &format_info, &format_properties);
    if (r == VK_ERROR_FORMAT_NOT_SUPPORTED) {
        return VK_SUCCESS;
    }
    if (r != VK_SUCCESS) {
        set_error("vkGetPhysicalDeviceImageFormatProperties2 failed (%s)", vk_result_name(r));
        return r;
    }
    *out_features = external_properties.externalMemoryProperties.externalMemoryFeatures;
    return VK_SUCCESS;
}

static VkResult choose_memory_type(const vkshare_device_t *device,
                                   const VkMemoryRequirements *requirements,
                                   uint32_t requested,
                                   const char *what,
                                   uint32_t *out_index) {
    if (requirements->memoryTypeBits == 0) {
        set_error("%s memory requirements returned an empty memoryTypeBits mask", what);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (requested != VKSHARE_INVALID_MEMORY_TYPE) {
        if (requested >= device->memory_properties.memoryTypeCount ||
            (requirements->memoryTypeBits & (1u << requested)) == 0) {
            set_error("memory_type_index %u is not allowed by this %s's memory requirements (bits=0x%x)",
                      requested, what, requirements->memoryTypeBits);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        *out_index = requested;
        return VK_SUCCESS;
    }

    int32_t device_local = -1;
    int32_t fallback = -1;
    for (uint32_t i = 0; i < device->memory_properties.memoryTypeCount; ++i) {
        if ((requirements->memoryTypeBits & (1u << i)) == 0) {
            continue;
        }
        if (fallback < 0) {
            fallback = (int32_t)i;
        }
        if ((device->memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            device_local = (int32_t)i;
            break;
        }
    }
    *out_index = (uint32_t)(device_local >= 0 ? device_local : fallback);
    return VK_SUCCESS;
}

static VkResult create_external_image(const vkshare_device_t *device,
                                      const vkshare_image_info_t *info,
                                      VkExternalMemoryHandleTypeFlagBits handle_bit,
                                      VkImage *out_image,
                                      uint64_t *out_modifier) {
    VkExternalMemoryImageCreateInfo external_info = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = handle_bit,
    };
    VkImageDrmFormatModifierListCreateInfoEXT modifier_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .drmFormatModifierCount = 1,
        .pDrmFormatModifiers = &info->drm_modifier,
    };
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        if (!device->get_image_drm_format_modifier_properties) {
            set_error("DRM format modifier tiling requires VK_EXT_image_drm_format_modifier enabled on the device");
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        external_info.pNext = &modifier_info;
    }

    VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &external_info,
        .flags = info->flags,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = info->format,
        .extent = {info->width, info->height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = info->tiling,
        .usage = info->usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage image = VK_NULL_HANDLE;
    VkResult r = vkCreateImage(device->device, &image_info, NULL, &image);
    if (r != VK_SUCCESS) {
        set_error("vkCreateImage failed (%s)", vk_result_name(r));
        return r;
    }

    uint64_t actual_modifier = 0;
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        VkImageDrmFormatModifierPropertiesEXT properties = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
        };
        r = device->get_image_drm_format_modifier_properties(device->device, image, &properties);
        if (r != VK_SUCCESS) {
            set_error("vkGetImageDrmFormatModifierPropertiesEXT failed (%s)", vk_result_name(r));
            vkDestroyImage(device->device, image, NULL);
            return r;
        }
        if (properties.drmFormatModifier != info->drm_modifier) {
            set_error("driver selected DRM modifier 0x%llx instead of requested 0x%llx",
                      (unsigned long long)properties.drmFormatModifier,
                      (unsigned long long)info->drm_modifier);
            vkDestroyImage(device->device, image, NULL);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        actual_modifier = properties.drmFormatModifier;
    }
    *out_image = image;
    *out_modifier = actual_modifier;
    return VK_SUCCESS;
}

static void get_image_memory_requirements(const vkshare_device_t *device,
                                          VkImage image,
                                          VkMemoryRequirements *out_requirements) {
    VkImageMemoryRequirementsInfo2 requirements_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        .image = image,
    };
    VkMemoryDedicatedRequirements dedicated_requirements = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
    };
    VkMemoryRequirements2 requirements = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        .pNext = &dedicated_requirements,
    };
    vkGetImageMemoryRequirements2(device->device, &requirements_info, &requirements);
    *out_requirements = requirements.memoryRequirements;
}

static void fill_image_record(const vkshare_device_t *device,
                              const vkshare_image_info_t *info,
                              VkImage image,
                              VkDeviceMemory memory,
                              VkDeviceSize allocation_size,
                              uint32_t memory_type_index,
                              uint64_t modifier,
                              vkshare_image_t *out_image) {
    VkDeviceSize offset = 0;
    VkDeviceSize size = allocation_size;
    VkDeviceSize row_pitch = 0;
    if (info->tiling == VK_IMAGE_TILING_LINEAR ||
        info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        VkImageSubresource subresource = {
            .aspectMask = info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
                              ? VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT
                              : format_aspect(info->format),
            .mipLevel = 0,
            .arrayLayer = 0,
        };
        VkSubresourceLayout layout = {0};
        vkGetImageSubresourceLayout(device->device, image, &subresource, &layout);
        offset = layout.offset;
        row_pitch = layout.rowPitch;
        if (layout.size != 0) {
            size = layout.size;
        }
    }
    memset(out_image, 0, sizeof(*out_image));
    out_image->image = image;
    out_image->memory = memory;
    out_image->allocation_size = allocation_size;
    out_image->offset = offset;
    out_image->size = size;
    out_image->row_pitch = row_pitch;
    out_image->format = info->format;
    out_image->tiling = info->tiling;
    out_image->drm_modifier = modifier;
    out_image->width = info->width;
    out_image->height = info->height;
    out_image->memory_type_index = memory_type_index;
}

const char *vkshare_last_error(void) {
    return g_last_error;
}

VkResult vkshare_device_create(VkInstance instance,
                               VkPhysicalDevice physical_device,
                               VkDevice device,
                               vkshare_device_t **out_device) {
    clear_error();
    if (!out_device) {
        set_error("out_device must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out_device = NULL;
    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE || device == VK_NULL_HANDLE) {
        set_error("instance, physical_device, and device must be valid non-null handles");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    vkshare_device_t *ctx = (vkshare_device_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        set_error("out of host memory allocating vkshare_device_t");
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    ctx->instance = instance;
    ctx->physical_device = physical_device;
    ctx->device = device;
    vkGetPhysicalDeviceMemoryProperties(physical_device, &ctx->memory_properties);

    ctx->get_memory_fd = (PFN_vkGetMemoryFdKHR)(void (*)(void))vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR");
    ctx->get_memory_fd_properties =
        (PFN_vkGetMemoryFdPropertiesKHR)(void (*)(void))vkGetDeviceProcAddr(device, "vkGetMemoryFdPropertiesKHR");
    ctx->get_semaphore_fd =
        (PFN_vkGetSemaphoreFdKHR)(void (*)(void))vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR");
    ctx->import_semaphore_fd =
        (PFN_vkImportSemaphoreFdKHR)(void (*)(void))vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR");
    ctx->get_image_drm_format_modifier_properties =
        (PFN_vkGetImageDrmFormatModifierPropertiesEXT)(void (*)(void))vkGetDeviceProcAddr(
            device, "vkGetImageDrmFormatModifierPropertiesEXT");

    ctx->has_external_memory_fd_ext =
        has_device_extension(physical_device, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    ctx->has_dma_buf_ext =
        has_device_extension(physical_device, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    ctx->has_external_semaphore_fd_ext =
        has_device_extension(physical_device, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    ctx->has_image_drm_format_modifier_ext =
        has_device_extension(physical_device, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);

    VkPhysicalDeviceTimelineSemaphoreFeatures timeline_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    };
    VkPhysicalDeviceFeatures2 features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &timeline_features,
    };
    vkGetPhysicalDeviceFeatures2(physical_device, &features);
    ctx->timeline_semaphore = timeline_features.timelineSemaphore;

    *out_device = ctx;
    return VK_SUCCESS;
}

void vkshare_device_destroy(vkshare_device_t *device) {
    free(device);
}

static VkExternalSemaphoreFeatureFlags query_semaphore_features(
    const vkshare_device_t *device,
    VkExternalSemaphoreHandleTypeFlagBits handle_bit) {
    VkPhysicalDeviceExternalSemaphoreInfo semaphore_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        .handleType = handle_bit,
    };
    VkExternalSemaphoreProperties semaphore_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES,
    };
    vkGetPhysicalDeviceExternalSemaphoreProperties(device->physical_device, &semaphore_info, &semaphore_props);
    return semaphore_props.externalSemaphoreFeatures;
}

VkResult vkshare_device_caps(const vkshare_device_t *device, vkshare_caps_t *out_caps) {
    clear_error();
    if (!device || !out_caps) {
        set_error("device and out_caps must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->external_memory_fd =
        (VkBool32)(device->has_external_memory_fd_ext && device->get_memory_fd != NULL);
    out_caps->external_semaphore_fd = (VkBool32)(device->has_external_semaphore_fd_ext &&
                                                 device->get_semaphore_fd != NULL &&
                                                 device->import_semaphore_fd != NULL);
    out_caps->external_memory_dma_buf = device->has_dma_buf_ext;
    out_caps->image_drm_format_modifier = (VkBool32)(device->has_image_drm_format_modifier_ext &&
                                                     device->get_image_drm_format_modifier_properties != NULL);
    out_caps->timeline_semaphore = device->timeline_semaphore;

    VkPhysicalDeviceExternalBufferInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkExternalBufferProperties buffer_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
    };
    buffer_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    vkGetPhysicalDeviceExternalBufferProperties(device->physical_device, &buffer_info, &buffer_props);
    out_caps->opaque_fd_buffer_export =
        (VkBool32)((buffer_props.externalMemoryProperties.externalMemoryFeatures &
                    VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0);
    out_caps->opaque_fd_buffer_import =
        (VkBool32)((buffer_props.externalMemoryProperties.externalMemoryFeatures &
                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0);

    if (device->has_dma_buf_ext) {
        buffer_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        memset(&buffer_props, 0, sizeof(buffer_props));
        buffer_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(device->physical_device, &buffer_info, &buffer_props);
        out_caps->dma_buf_buffer_export =
            (VkBool32)((buffer_props.externalMemoryProperties.externalMemoryFeatures &
                        VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0);
        out_caps->dma_buf_buffer_import =
            (VkBool32)((buffer_props.externalMemoryProperties.externalMemoryFeatures &
                        VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0);
    }

    VkExternalSemaphoreFeatureFlags opaque_features =
        query_semaphore_features(device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT);
    out_caps->semaphore_opaque_fd_export =
        (VkBool32)((opaque_features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0);
    out_caps->semaphore_opaque_fd_import =
        (VkBool32)((opaque_features & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0);

    VkExternalSemaphoreFeatureFlags sync_fd_features =
        query_semaphore_features(device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT);
    out_caps->semaphore_sync_fd_export =
        (VkBool32)((sync_fd_features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) != 0);
    out_caps->semaphore_sync_fd_import =
        (VkBool32)((sync_fd_features & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0);
    return VK_SUCCESS;
}

VkResult vkshare_query_image_support(const vkshare_device_t *device,
                                     const vkshare_image_info_t *info,
                                     VkExternalMemoryFeatureFlags *out_features) {
    clear_error();
    if (!out_features) {
        set_error("out_features must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult r = validate_image_info_common(device, info, VK_FALSE);
    if (r != VK_SUCCESS) {
        return r;
    }
    return query_image_support_impl(device, info, out_features);
}

VkResult vkshare_find_drm_modifier(const vkshare_device_t *device,
                                   VkFormat format,
                                   VkImageUsageFlags usage,
                                   vkshare_handle_type_t handle_type,
                                   VkExternalMemoryFeatureFlags required_features,
                                   VkBool32 prefer_linear,
                                   uint64_t *out_modifier) {
    clear_error();
    if (!device || !out_modifier) {
        set_error("device and out_modifier must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (format == VK_FORMAT_UNDEFINED || usage == 0) {
        set_error("format must not be undefined and usage must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkExternalMemoryHandleTypeFlagBits handle_bit;
    VkResult r = map_memory_handle_type(handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        set_error("DMA-BUF images require VK_EXT_external_memory_dma_buf (not advertised by this device)");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!device->has_image_drm_format_modifier_ext || !device->get_image_drm_format_modifier_properties) {
        set_error("DRM format modifier images require VK_EXT_image_drm_format_modifier enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (required_features == 0) {
        required_features = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    }

    VkDrmFormatModifierPropertiesListEXT modifier_list = {
        .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
    };
    VkFormatProperties2 format_properties = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &modifier_list,
    };
    vkGetPhysicalDeviceFormatProperties2(device->physical_device, format, &format_properties);
    uint32_t count = modifier_list.drmFormatModifierCount;
    if (count == 0) {
        set_error("device reports no DRM format modifiers for format %d", (int)format);
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    VkDrmFormatModifierPropertiesEXT *modifiers =
        (VkDrmFormatModifierPropertiesEXT *)calloc(count, sizeof(*modifiers));
    if (!modifiers) {
        set_error("out of host memory enumerating DRM format modifiers");
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    modifier_list.drmFormatModifierCount = count;
    modifier_list.pDrmFormatModifierProperties = modifiers;
    memset(&format_properties, 0, sizeof(format_properties));
    format_properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    format_properties.pNext = &modifier_list;
    vkGetPhysicalDeviceFormatProperties2(device->physical_device, format, &format_properties);
    if (modifier_list.drmFormatModifierCount == 0) {
        set_error("device returned zero DRM format modifiers on second query for format %d", (int)format);
        free(modifiers);
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    count = modifier_list.drmFormatModifierCount;

    uint64_t found = VKSHARE_DRM_MODIFIER_AUTO;
    for (int pass = 0; pass < 2 && found == VKSHARE_DRM_MODIFIER_AUTO; ++pass) {
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t candidate = modifiers[i].drmFormatModifier;
            if (pass == 0 && (!prefer_linear || candidate != VKSHARE_DRM_MODIFIER_LINEAR)) {
                continue;
            }
            if (pass == 1 && prefer_linear && candidate == VKSHARE_DRM_MODIFIER_LINEAR) {
                continue;
            }
            if (modifiers[i].drmFormatModifierPlaneCount != 1) {
                continue;
            }
            vkshare_image_info_t probe = {
                .width = 1,
                .height = 1,
                .format = format,
                .usage = usage,
                .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                .drm_modifier = candidate,
                .handle_type = handle_type,
                .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
                .flags = 0,
            };
            VkExternalMemoryFeatureFlags features = 0;
            r = query_image_support_impl(device, &probe, &features);
            if (r == VK_SUCCESS && (features & required_features) == required_features) {
                found = candidate;
                break;
            }
        }
    }
    free(modifiers);
    if (found == VKSHARE_DRM_MODIFIER_AUTO) {
        set_error("no DRM format modifier supports format %d, usage 0x%x, handle type %d, features 0x%x",
                  (int)format, usage, (int)handle_type, required_features);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    *out_modifier = found;
    return VK_SUCCESS;
}

VkResult vkshare_export_image(const vkshare_device_t *device,
                              const vkshare_image_info_t *in_info,
                              vkshare_image_t *out_image,
                              int *out_fd) {
    clear_error();
    if (!out_image || !out_fd) {
        set_error("out_image and out_fd must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_image, 0, sizeof(*out_image));
    *out_fd = -1;
    VkResult r = validate_image_info_common(device, in_info, VK_TRUE);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (!device->has_external_memory_fd_ext || !device->get_memory_fd) {
        set_error("externally shareable images require VK_KHR_external_memory_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (in_info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        set_error("DMA-BUF images require VK_EXT_external_memory_dma_buf enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (in_info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        !device->get_image_drm_format_modifier_properties) {
        set_error("DRM format modifier tiling requires VK_EXT_image_drm_format_modifier enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }

    vkshare_image_info_t info = *in_info;
    if (info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        info.drm_modifier == VKSHARE_DRM_MODIFIER_AUTO) {
        r = vkshare_find_drm_modifier(device, info.format, info.usage, info.handle_type,
                                      VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT, VK_TRUE, &info.drm_modifier);
        if (r != VK_SUCCESS) {
            return r;
        }
    }

    if (info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        uint32_t plane_count = 0;
        if (!drm_modifier_plane_count(device, info.format, info.drm_modifier, &plane_count)) {
            set_error("DRM modifier 0x%llx is not advertised for format %d",
                      (unsigned long long)info.drm_modifier, (int)info.format);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (plane_count != 1) {
            set_error("DRM modifier 0x%llx requires %u memory planes; vkshare supports single-plane "
                      "DRM modifiers only",
                      (unsigned long long)info.drm_modifier, plane_count);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }

    VkExternalMemoryFeatureFlags features = 0;
    r = query_image_support_impl(device, &info, &features);
    if (r != VK_SUCCESS) {
        return r;
    }
    if ((features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) == 0) {
        if (info.handle_type == VKSHARE_HANDLE_DMA_BUF &&
            info.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
            set_error("this image configuration is not exportable; on drivers such as RADV, DMA-BUF "
                      "images require VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT "
                      "(use vkshare_find_drm_modifier or VKSHARE_DRM_MODIFIER_AUTO)");
        } else {
            set_error("image configuration is not exportable (format=%d tiling=%d handle_type=%d features=0x%x)",
                      (int)info.format, (int)info.tiling, (int)info.handle_type, features);
        }
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkExternalMemoryHandleTypeFlagBits handle_bit;
    r = map_memory_handle_type(info.handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkImage image = VK_NULL_HANDLE;
    uint64_t modifier = 0;
    r = create_external_image(device, &info, handle_bit, &image, &modifier);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkMemoryRequirements requirements;
    get_image_memory_requirements(device, image, &requirements);
    uint32_t memory_type_index = 0;
    r = choose_memory_type(device, &requirements, info.memory_type_index, "image", &memory_type_index);
    if (r != VK_SUCCESS) {
        vkDestroyImage(device->device, image, NULL);
        return r;
    }

    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = image,
    };
    VkExportMemoryAllocateInfo export_info = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &dedicated,
        .handleTypes = handle_bit,
    };
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &export_info,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type_index,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    r = vkAllocateMemory(device->device, &allocate_info, NULL, &memory);
    if (r != VK_SUCCESS) {
        set_error("vkAllocateMemory (exportable image) failed (%s)", vk_result_name(r));
        vkDestroyImage(device->device, image, NULL);
        return r;
    }
    r = vkBindImageMemory(device->device, image, memory, 0);
    if (r != VK_SUCCESS) {
        set_error("vkBindImageMemory failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyImage(device->device, image, NULL);
        return r;
    }

    VkMemoryGetFdInfoKHR get_fd_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = memory,
        .handleType = handle_bit,
    };
    int fd = -1;
    r = device->get_memory_fd(device->device, &get_fd_info, &fd);
    if (r != VK_SUCCESS) {
        set_error("vkGetMemoryFdKHR failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyImage(device->device, image, NULL);
        return r;
    }
    r = ensure_fd_cloexec(fd, "image");
    if (r != VK_SUCCESS) {
        if (fd >= 0) {
            close(fd);
        }
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyImage(device->device, image, NULL);
        return r;
    }

    fill_image_record(device, &info, image, memory, requirements.size, memory_type_index, modifier, out_image);
    *out_fd = fd;
    return VK_SUCCESS;
}

VkResult vkshare_import_image(const vkshare_device_t *device,
                              const vkshare_image_info_t *in_info,
                              int fd,
                              vkshare_image_t *out_image) {
    clear_error();
    if (!out_image) {
        set_error("out_image must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_image, 0, sizeof(*out_image));
    if (fd < 0) {
        set_error("fd must be a valid non-negative file descriptor (got %d)", fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VkResult r = validate_image_info_common(device, in_info, VK_FALSE);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (!device->has_external_memory_fd_ext) {
        set_error("importing external memory requires VK_KHR_external_memory_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (in_info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        set_error("DMA-BUF images require VK_EXT_external_memory_dma_buf enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (in_info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
        !device->get_image_drm_format_modifier_properties) {
        set_error("DRM format modifier tiling requires VK_EXT_image_drm_format_modifier enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }

    const vkshare_image_info_t *info = in_info;
    if (info->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
        uint32_t plane_count = 0;
        if (!drm_modifier_plane_count(device, info->format, info->drm_modifier, &plane_count)) {
            set_error("DRM modifier 0x%llx is not advertised for format %d",
                      (unsigned long long)info->drm_modifier, (int)info->format);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (plane_count != 1) {
            set_error("DRM modifier 0x%llx requires %u memory planes; vkshare supports single-plane "
                      "DRM modifiers only",
                      (unsigned long long)info->drm_modifier, plane_count);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }

    VkExternalMemoryFeatureFlags features = 0;
    r = query_image_support_impl(device, info, &features);
    if (r != VK_SUCCESS) {
        return r;
    }
    if ((features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
        set_error("image configuration is not importable (format=%d tiling=%d handle_type=%d features=0x%x)",
                  (int)info->format, (int)info->tiling, (int)info->handle_type, features);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkExternalMemoryHandleTypeFlagBits handle_bit;
    r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkImage image = VK_NULL_HANDLE;
    uint64_t modifier = 0;
    r = create_external_image(device, info, handle_bit, &image, &modifier);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkMemoryRequirements requirements;
    get_image_memory_requirements(device, image, &requirements);
    r = validate_import_fd_size(fd, requirements.size, "image layout");
    if (r != VK_SUCCESS) {
        vkDestroyImage(device->device, image, NULL);
        return r;
    }
    uint32_t memory_type_index = 0;
    r = choose_memory_type(device, &requirements, info->memory_type_index, "image", &memory_type_index);
    if (r != VK_SUCCESS) {
        vkDestroyImage(device->device, image, NULL);
        return r;
    }

    int dup_fd = dup_cloexec(fd);
    if (dup_fd < 0) {
        set_error("dup(%d) failed: %s", fd, strerror(errno));
        vkDestroyImage(device->device, image, NULL);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = image,
    };
    VkImportMemoryFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = &dedicated,
        .handleType = handle_bit,
        .fd = dup_fd,
    };
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type_index,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    r = vkAllocateMemory(device->device, &allocate_info, NULL, &memory);
    if (r != VK_SUCCESS) {
        set_error("vkAllocateMemory (imported image) failed (%s)", vk_result_name(r));
        close(dup_fd);
        vkDestroyImage(device->device, image, NULL);
        return r;
    }
    r = vkBindImageMemory(device->device, image, memory, 0);
    if (r != VK_SUCCESS) {
        set_error("vkBindImageMemory failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyImage(device->device, image, NULL);
        return r;
    }

    fill_image_record(device, info, image, memory, requirements.size, memory_type_index, modifier, out_image);
    return VK_SUCCESS;
}

void vkshare_image_destroy(const vkshare_device_t *device, vkshare_image_t *image) {
    if (!device || !image) {
        return;
    }
    if (image->image != VK_NULL_HANDLE) {
        vkDestroyImage(device->device, image->image, NULL);
    }
    if (image->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device->device, image->memory, NULL);
    }
    memset(image, 0, sizeof(*image));
}

VkResult vkshare_query_buffer_support(const vkshare_device_t *device,
                                      const vkshare_buffer_info_t *info,
                                      VkExternalMemoryFeatureFlags *out_features) {
    clear_error();
    if (!out_features) {
        set_error("out_features must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult r = validate_buffer_info_common(device, info);
    if (r != VK_SUCCESS) {
        return r;
    }
    return query_buffer_support_impl(device, info, out_features);
}

VkResult vkshare_export_buffer(const vkshare_device_t *device,
                               const vkshare_buffer_info_t *info,
                               vkshare_buffer_t *out_buffer,
                               int *out_fd) {
    clear_error();
    if (!out_buffer || !out_fd) {
        set_error("out_buffer and out_fd must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_buffer, 0, sizeof(*out_buffer));
    *out_fd = -1;
    VkResult r = validate_buffer_info_common(device, info);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (!device->has_external_memory_fd_ext || !device->get_memory_fd) {
        set_error("externally shareable buffers require VK_KHR_external_memory_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        set_error("DMA-BUF buffers require VK_EXT_external_memory_dma_buf enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }

    VkExternalMemoryFeatureFlags features = 0;
    r = query_buffer_support_impl(device, info, &features);
    if (r != VK_SUCCESS) {
        return r;
    }
    if ((features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) == 0) {
        set_error("buffer configuration is not exportable (size=%llu usage=0x%x handle_type=%d features=0x%x)",
                  (unsigned long long)info->size, info->usage, (int)info->handle_type, features);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkExternalMemoryHandleTypeFlagBits handle_bit;
    r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkBuffer buffer = VK_NULL_HANDLE;
    r = create_external_buffer(device, info, handle_bit, &buffer);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkMemoryRequirements requirements;
    VkMemoryDedicatedRequirements dedicated_requirements;
    get_buffer_memory_requirements(device, buffer, &requirements, &dedicated_requirements);
    uint32_t memory_type_index = 0;
    r = choose_memory_type(device, &requirements, info->memory_type_index, "buffer", &memory_type_index);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    VkBool32 use_dedicated = should_use_dedicated_buffer_allocation(features, &dedicated_requirements);
    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = buffer,
    };
    VkExportMemoryAllocateInfo export_info = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = use_dedicated ? &dedicated : NULL,
        .handleTypes = handle_bit,
    };
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &export_info,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type_index,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    r = vkAllocateMemory(device->device, &allocate_info, NULL, &memory);
    if (r != VK_SUCCESS) {
        set_error("vkAllocateMemory (exportable buffer) failed (%s)", vk_result_name(r));
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }
    r = vkBindBufferMemory(device->device, buffer, memory, 0);
    if (r != VK_SUCCESS) {
        set_error("vkBindBufferMemory failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    VkMemoryGetFdInfoKHR get_fd_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = memory,
        .handleType = handle_bit,
    };
    int fd = -1;
    r = device->get_memory_fd(device->device, &get_fd_info, &fd);
    if (r != VK_SUCCESS) {
        set_error("vkGetMemoryFdKHR failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }
    r = ensure_fd_cloexec(fd, "buffer");
    if (r != VK_SUCCESS) {
        if (fd >= 0) {
            close(fd);
        }
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    out_buffer->buffer = buffer;
    out_buffer->memory = memory;
    out_buffer->size = info->size;
    out_buffer->allocation_size = requirements.size;
    out_buffer->usage = info->usage;
    out_buffer->memory_type_index = memory_type_index;
    out_buffer->dedicated_allocation = use_dedicated;
    *out_fd = fd;
    return VK_SUCCESS;
}

VkResult vkshare_import_buffer(const vkshare_device_t *device,
                               const vkshare_buffer_info_t *info,
                               int fd,
                               vkshare_buffer_t *out_buffer) {
    clear_error();
    if (!out_buffer) {
        set_error("out_buffer must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_buffer, 0, sizeof(*out_buffer));
    if (fd < 0) {
        set_error("fd must be a valid non-negative file descriptor (got %d)", fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VkResult r = validate_buffer_info_common(device, info);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (!device->has_external_memory_fd_ext) {
        set_error("importing external memory requires VK_KHR_external_memory_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (info->handle_type == VKSHARE_HANDLE_DMA_BUF && !device->has_dma_buf_ext) {
        set_error("DMA-BUF buffers require VK_EXT_external_memory_dma_buf enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }

    VkExternalMemoryFeatureFlags features = 0;
    r = query_buffer_support_impl(device, info, &features);
    if (r != VK_SUCCESS) {
        return r;
    }
    if ((features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
        set_error("buffer configuration is not importable (size=%llu usage=0x%x handle_type=%d features=0x%x)",
                  (unsigned long long)info->size, info->usage, (int)info->handle_type, features);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkExternalMemoryHandleTypeFlagBits handle_bit;
    r = map_memory_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkBuffer buffer = VK_NULL_HANDLE;
    r = create_external_buffer(device, info, handle_bit, &buffer);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkMemoryRequirements requirements;
    VkMemoryDedicatedRequirements dedicated_requirements;
    get_buffer_memory_requirements(device, buffer, &requirements, &dedicated_requirements);
    r = validate_import_fd_size(fd, requirements.size, "buffer size");
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    /*
     * Only query fd memory-type properties for DMA_BUF handles; Vulkan forbids
     * calling vkGetMemoryFdPropertiesKHR with OPAQUE_FD
     * (VUID-vkGetMemoryFdPropertiesKHR-handleType-00674).
     */
    if (info->handle_type == VKSHARE_HANDLE_DMA_BUF && device->get_memory_fd_properties != NULL) {
        VkMemoryFdPropertiesKHR fd_props = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
        };
        r = device->get_memory_fd_properties(device->device, handle_bit, fd, &fd_props);
        if (r != VK_SUCCESS) {
            set_error("vkGetMemoryFdPropertiesKHR failed (%s)", vk_result_name(r));
            vkDestroyBuffer(device->device, buffer, NULL);
            return r;
        }
        requirements.memoryTypeBits &= fd_props.memoryTypeBits;
    }

    uint32_t memory_type_index = 0;
    r = choose_memory_type(device, &requirements, info->memory_type_index, "buffer", &memory_type_index);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    int dup_fd = dup_cloexec(fd);
    if (dup_fd < 0) {
        set_error("dup(%d) failed: %s", fd, strerror(errno));
        vkDestroyBuffer(device->device, buffer, NULL);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    VkBool32 use_dedicated = should_use_dedicated_buffer_allocation(features, &dedicated_requirements);
    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = buffer,
    };
    VkImportMemoryFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = use_dedicated ? &dedicated : NULL,
        .handleType = handle_bit,
        .fd = dup_fd,
    };
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type_index,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    r = vkAllocateMemory(device->device, &allocate_info, NULL, &memory);
    if (r != VK_SUCCESS) {
        set_error("vkAllocateMemory (imported buffer) failed (%s)", vk_result_name(r));
        close(dup_fd);
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }
    r = vkBindBufferMemory(device->device, buffer, memory, 0);
    if (r != VK_SUCCESS) {
        set_error("vkBindBufferMemory failed (%s)", vk_result_name(r));
        vkFreeMemory(device->device, memory, NULL);
        vkDestroyBuffer(device->device, buffer, NULL);
        return r;
    }

    out_buffer->buffer = buffer;
    out_buffer->memory = memory;
    out_buffer->size = info->size;
    out_buffer->allocation_size = requirements.size;
    out_buffer->usage = info->usage;
    out_buffer->memory_type_index = memory_type_index;
    out_buffer->dedicated_allocation = use_dedicated;
    return VK_SUCCESS;
}

void vkshare_buffer_destroy(const vkshare_device_t *device, vkshare_buffer_t *buffer) {
    if (!device || !buffer) {
        return;
    }
    if (buffer->buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device->device, buffer->buffer, NULL);
    }
    if (buffer->memory != VK_NULL_HANDLE) {
        vkFreeMemory(device->device, buffer->memory, NULL);
    }
    memset(buffer, 0, sizeof(*buffer));
}

static VkResult map_semaphore_handle_type(vkshare_handle_type_t handle_type,
                                            VkExternalSemaphoreHandleTypeFlagBits *out_bit) {
    switch (handle_type) {
        case VKSHARE_HANDLE_OPAQUE_FD:
            *out_bit = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
            return VK_SUCCESS;
        case VKSHARE_HANDLE_SYNC_FD:
            *out_bit = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
            return VK_SUCCESS;
        case VKSHARE_HANDLE_DMA_BUF:
            set_error("external semaphores support VKSHARE_HANDLE_OPAQUE_FD or VKSHARE_HANDLE_SYNC_FD, not VKSHARE_HANDLE_DMA_BUF");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        default:
            set_error("unknown semaphore handle type %d (expected VKSHARE_HANDLE_OPAQUE_FD or VKSHARE_HANDLE_SYNC_FD)",
                      (int)handle_type);
            return VK_ERROR_INITIALIZATION_FAILED;
    }
}

static VkResult validate_semaphore_info(const vkshare_device_t *device,
                                        const vkshare_semaphore_info_t *info,
                                        VkBool32 for_import) {
    VkExternalSemaphoreHandleTypeFlagBits handle_bit;
    if (!device || !info) {
        set_error("device and info must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult r = map_semaphore_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (info->handle_type == VKSHARE_HANDLE_SYNC_FD && info->timeline != VK_FALSE) {
        set_error("SYNC_FD external semaphores support binary semaphores only (timeline must be VK_FALSE)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!device->has_external_semaphore_fd_ext ||
        !device->get_semaphore_fd ||
        !device->import_semaphore_fd) {
        set_error("external semaphores require VK_KHR_external_semaphore_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (info->timeline && !device->timeline_semaphore) {
        set_error("timeline semaphores are not supported by this Vulkan device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info->timeline && for_import && info->initial_value != 0) {
        set_error("imported timeline semaphores require initial_value == 0");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

static VkResult import_sync_fd_into_vk_semaphore(const vkshare_device_t *device,
                                                 VkSemaphore semaphore,
                                                 int fd) {
    if (fd < -1) {
        set_error("SYNC_FD import fd must be >= 0 or -1 (already signaled); got %d", fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (!device->has_external_semaphore_fd_ext || !device->import_semaphore_fd) {
        set_error("external semaphores require VK_KHR_external_semaphore_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkExternalSemaphoreFeatureFlags features =
        query_semaphore_features(device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT);
    if ((features & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) == 0) {
        set_error("SYNC_FD external semaphore import is not supported by this Vulkan device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    int dup_fd = -1;
    if (fd >= 0) {
        dup_fd = dup_cloexec(fd);
        if (dup_fd < 0) {
            set_error("dup(%d) failed: %s", fd, strerror(errno));
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
    }
    VkImportSemaphoreFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
        .semaphore = semaphore,
        .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        .fd = dup_fd,
    };
    VkResult r = device->import_semaphore_fd(device->device, &import_info);
    if (r != VK_SUCCESS) {
        set_error("vkImportSemaphoreFdKHR (SYNC_FD) failed (%s); ensure fd is a valid Linux sync_file fd or -1",
                  vk_result_name(r));
        if (dup_fd >= 0) {
            close(dup_fd);
        }
        return r;
    }
    return VK_SUCCESS;
}

VkResult vkshare_create_semaphore(const vkshare_device_t *device,
                                  const vkshare_semaphore_info_t *info,
                                  vkshare_semaphore_t *out_semaphore) {
    clear_error();
    if (!out_semaphore) {
        set_error("out_semaphore must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_semaphore, 0, sizeof(*out_semaphore));
    VkResult r = validate_semaphore_info(device, info, VK_FALSE);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkExternalSemaphoreHandleTypeFlagBits handle_bit;
    r = map_semaphore_handle_type(info->handle_type, &handle_bit);
    if (r != VK_SUCCESS) {
        return r;
    }
    VkExternalSemaphoreFeatureFlags features = query_semaphore_features(device, handle_bit);
    if ((features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) == 0) {
        set_error("%s external semaphore export is not supported by this Vulkan device",
                  info->handle_type == VKSHARE_HANDLE_SYNC_FD ? "SYNC_FD" : "OPAQUE_FD");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkSemaphoreTypeCreateInfo type_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = info->timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY,
        .initialValue = info->timeline ? info->initial_value : 0,
    };
    VkExportSemaphoreCreateInfo export_info = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = handle_bit,
    };
    VkSemaphoreCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &export_info,
    };
    if (info->timeline) {
        export_info.pNext = &type_info;
    }
    VkSemaphore semaphore = VK_NULL_HANDLE;
    r = vkCreateSemaphore(device->device, &create_info, NULL, &semaphore);
    if (r != VK_SUCCESS) {
        set_error("vkCreateSemaphore (exportable) failed (%s)", vk_result_name(r));
        return r;
    }
    out_semaphore->semaphore = semaphore;
    out_semaphore->timeline = info->timeline;
    out_semaphore->handle_type = info->handle_type;
    return VK_SUCCESS;
}

VkResult vkshare_export_semaphore(const vkshare_device_t *device,
                                  const vkshare_semaphore_info_t *info,
                                  vkshare_semaphore_t *out_semaphore,
                                  int *out_fd) {
    clear_error();
    if (!out_semaphore || !out_fd) {
        set_error("out_semaphore and out_fd must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_semaphore, 0, sizeof(*out_semaphore));
    *out_fd = -1;
    if (info && info->handle_type == VKSHARE_HANDLE_SYNC_FD) {
        set_error("SYNC_FD semaphores must be signaled on a queue before exporting an fd; "
                  "use vkshare_create_semaphore() followed by vkshare_export_sync_fd() after vkQueueSubmit");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult r = validate_semaphore_info(device, info, VK_FALSE);
    if (r != VK_SUCCESS) {
        return r;
    }

    VkSemaphoreTypeCreateInfo type_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = info->timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY,
        .initialValue = info->timeline ? info->initial_value : 0,
    };
    VkExportSemaphoreCreateInfo export_info = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkSemaphoreCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &export_info,
    };
    if (info->timeline) {
        export_info.pNext = &type_info;
    }
    VkSemaphore semaphore = VK_NULL_HANDLE;
    r = vkCreateSemaphore(device->device, &create_info, NULL, &semaphore);
    if (r != VK_SUCCESS) {
        set_error("vkCreateSemaphore (exportable) failed (%s)", vk_result_name(r));
        return r;
    }
    VkSemaphoreGetFdInfoKHR get_fd_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = semaphore,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int fd = -1;
    r = device->get_semaphore_fd(device->device, &get_fd_info, &fd);
    if (r != VK_SUCCESS) {
        set_error("vkGetSemaphoreFdKHR failed (%s)", vk_result_name(r));
        vkDestroySemaphore(device->device, semaphore, NULL);
        return r;
    }
    r = ensure_fd_cloexec(fd, "semaphore");
    if (r != VK_SUCCESS) {
        if (fd >= 0) {
            close(fd);
        }
        vkDestroySemaphore(device->device, semaphore, NULL);
        return r;
    }
    out_semaphore->semaphore = semaphore;
    out_semaphore->timeline = info->timeline;
    out_semaphore->handle_type = VKSHARE_HANDLE_OPAQUE_FD;
    *out_fd = fd;
    return VK_SUCCESS;
}

VkResult vkshare_export_sync_fd(const vkshare_device_t *device,
                                const vkshare_semaphore_t *semaphore,
                                int *out_fd) {
    clear_error();
    if (!device || !semaphore || !out_fd) {
        set_error("device, semaphore, and out_fd must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out_fd = -1;
    if (semaphore->semaphore == VK_NULL_HANDLE) {
        set_error("semaphore handle must not be VK_NULL_HANDLE");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (semaphore->timeline) {
        set_error("SYNC_FD export supports binary semaphores only");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (semaphore->handle_type != VKSHARE_HANDLE_SYNC_FD) {
        set_error("vkshare_export_sync_fd() requires a semaphore created with VKSHARE_HANDLE_SYNC_FD");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!device->has_external_semaphore_fd_ext || !device->get_semaphore_fd) {
        set_error("external semaphores require VK_KHR_external_semaphore_fd enabled on the device");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    VkExternalSemaphoreFeatureFlags features =
        query_semaphore_features(device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT);
    if ((features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) == 0) {
        set_error("SYNC_FD external semaphore export is not supported by this Vulkan device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkSemaphoreGetFdInfoKHR get_fd_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = semaphore->semaphore,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    int fd = -1;
    VkResult r = device->get_semaphore_fd(device->device, &get_fd_info, &fd);
    if (r != VK_SUCCESS) {
        set_error("vkGetSemaphoreFdKHR (SYNC_FD) failed (%s)", vk_result_name(r));
        return r;
    }
    if (fd >= 0) {
        r = ensure_fd_cloexec(fd, "sync_fd semaphore");
        if (r != VK_SUCCESS) {
            close(fd);
            return r;
        }
    }
    *out_fd = fd;
    return VK_SUCCESS;
}

VkResult vkshare_import_sync_fd(const vkshare_device_t *device,
                                vkshare_semaphore_t *semaphore,
                                int fd) {
    clear_error();
    if (!device || !semaphore) {
        set_error("device and semaphore must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (semaphore->semaphore == VK_NULL_HANDLE) {
        set_error("semaphore handle must not be VK_NULL_HANDLE");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (semaphore->timeline) {
        set_error("SYNC_FD import supports binary semaphores only");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return import_sync_fd_into_vk_semaphore(device, semaphore->semaphore, fd);
}

VkResult vkshare_import_semaphore(const vkshare_device_t *device,
                                  const vkshare_semaphore_info_t *info,
                                  int fd,
                                  vkshare_semaphore_t *out_semaphore) {
    clear_error();
    if (!out_semaphore) {
        set_error("out_semaphore must not be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(out_semaphore, 0, sizeof(*out_semaphore));
    VkResult r = validate_semaphore_info(device, info, VK_TRUE);
    if (r != VK_SUCCESS) {
        return r;
    }
    if (info->handle_type == VKSHARE_HANDLE_SYNC_FD) {
        if (fd < -1) {
            set_error("SYNC_FD import fd must be >= 0 or -1 (already signaled); got %d", fd);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        VkExternalSemaphoreFeatureFlags features =
            query_semaphore_features(device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT);
        if ((features & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) == 0) {
            set_error("SYNC_FD external semaphore import is not supported by this Vulkan device");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkSemaphoreCreateInfo create_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        };
        VkSemaphore semaphore = VK_NULL_HANDLE;
        r = vkCreateSemaphore(device->device, &create_info, NULL, &semaphore);
        if (r != VK_SUCCESS) {
            set_error("vkCreateSemaphore (SYNC_FD import target) failed (%s)", vk_result_name(r));
            return r;
        }
        r = import_sync_fd_into_vk_semaphore(device, semaphore, fd);
        if (r != VK_SUCCESS) {
            vkDestroySemaphore(device->device, semaphore, NULL);
            return r;
        }
        out_semaphore->semaphore = semaphore;
        out_semaphore->timeline = VK_FALSE;
        out_semaphore->handle_type = VKSHARE_HANDLE_SYNC_FD;
        return VK_SUCCESS;
    }

    if (fd < 0) {
        set_error("fd must be a valid non-negative file descriptor (got %d)", fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    VkSemaphoreTypeCreateInfo type_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = info->timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY,
        .initialValue = 0,
    };
    VkSemaphoreCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = info->timeline ? &type_info : NULL,
    };
    VkSemaphore semaphore = VK_NULL_HANDLE;
    r = vkCreateSemaphore(device->device, &create_info, NULL, &semaphore);
    if (r != VK_SUCCESS) {
        set_error("vkCreateSemaphore (import target) failed (%s)", vk_result_name(r));
        return r;
    }
    int dup_fd = dup_cloexec(fd);
    if (dup_fd < 0) {
        set_error("dup(%d) failed: %s", fd, strerror(errno));
        vkDestroySemaphore(device->device, semaphore, NULL);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VkImportSemaphoreFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
        .semaphore = semaphore,
        .flags = 0,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        .fd = dup_fd,
    };
    r = device->import_semaphore_fd(device->device, &import_info);
    if (r != VK_SUCCESS) {
        set_error("vkImportSemaphoreFdKHR failed (%s); ensure the producer exported OPAQUE_FD "
                  "with matching binary/timeline type", vk_result_name(r));
        close(dup_fd);
        vkDestroySemaphore(device->device, semaphore, NULL);
        return r;
    }
    out_semaphore->semaphore = semaphore;
    out_semaphore->timeline = info->timeline;
    out_semaphore->handle_type = VKSHARE_HANDLE_OPAQUE_FD;
    return VK_SUCCESS;
}

void vkshare_semaphore_destroy(const vkshare_device_t *device, vkshare_semaphore_t *semaphore) {
    if (!device || !semaphore) {
        return;
    }
    if (semaphore->semaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(device->device, semaphore->semaphore, NULL);
    }
    memset(semaphore, 0, sizeof(*semaphore));
}

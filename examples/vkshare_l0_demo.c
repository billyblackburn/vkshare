/*
 * vkshare_l0_demo.c — Intel Level Zero zero-copy Vulkan <-> Level Zero DMA-BUF
 * buffer interop scaffold.
 *
 * Built automatically when <level_zero/ze_api.h> and libze_loader are present.
 * Untested locally without an Intel Level Zero runtime; ready to validate on
 * Intel Arc / Data Center GPU Max hosts (DMA_BUF, 16-byte device UUID match).
 *
 * Flow:
 *   1. Vulkan exports a 64 KiB VkBuffer via vkshare_export_buffer(VKSHARE_HANDLE_DMA_BUF).
 *   2. Level Zero imports the DMA-BUF fd via zeMemAllocDevice with a chained
 *      ze_external_memory_import_fd_t (ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF).
 *   3. Pass 1 (Vulkan -> Level Zero): Vulkan writes pattern A and waits on its fence;
 *      Level Zero copies from the imported device pointer and verifies bit-for-bit.
 *   4. Pass 2 (Level Zero -> Vulkan): Level Zero writes pattern B and waits on its
 *      command queue; Vulkan reads back and verifies bit-for-bit.
 *
 * Note: Cross-API GPU-side semaphore sync with Level Zero will become even cleaner
 * once optional VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT lands in vkshare.
 */
#include "vkshare.h"

#include <level_zero/ze_api.h>
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEMO_NUM_WORDS 16384u
#define DEMO_BUF_BYTES ((VkDeviceSize)DEMO_NUM_WORDS * sizeof(uint32_t))

static bool vk_has_ext(VkPhysicalDevice phys, const char *name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, NULL) != VK_SUCCESS || count == 0) {
        return false;
    }
    VkExtensionProperties *props = (VkExtensionProperties *)calloc(count, sizeof(*props));
    if (!props) {
        return false;
    }
    bool found = false;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &count, props) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (strcmp(props[i].extensionName, name) == 0) {
                found = true;
                break;
            }
        }
    }
    free(props);
    return found;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t bits,
                              VkMemoryPropertyFlags req,
                              VkMemoryPropertyFlags pref) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) == 0) {
            continue;
        }
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req) {
            if ((f & pref) == pref) {
                return i;
            }
            if (fallback == UINT32_MAX) {
                fallback = i;
            }
        }
    }
    return fallback;
}

static int create_staging(VkDevice dev,
                          const VkPhysicalDeviceMemoryProperties *mp,
                          VkDeviceSize size,
                          VkBuffer *out_buf,
                          VkDeviceMemory *out_mem,
                          void **out_map) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(dev, &bci, NULL, out_buf) != VK_SUCCESS) {
        return 1;
    }
    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(dev, *out_buf, &reqs);
    uint32_t idx = find_mem_type(mp, reqs.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx == UINT32_MAX) {
        return 1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = reqs.size,
        .memoryTypeIndex = idx,
    };
    if (vkAllocateMemory(dev, &mai, NULL, out_mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev, *out_buf, *out_mem, 0) != VK_SUCCESS ||
        vkMapMemory(dev, *out_mem, 0, size, 0, out_map) != VK_SUCCESS) {
        return 1;
    }
    return 0;
}

int main(void) {
    int rc = 1;
    ze_driver_handle_t ze_drv = NULL;
    ze_device_handle_t ze_dev = NULL;
    ze_context_handle_t ze_ctx = NULL;
    ze_command_queue_handle_t ze_queue = NULL;
    ze_command_list_handle_t ze_list = NULL;
    void *ze_imported = NULL;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = UINT32_MAX;
    vkshare_device_t *share = NULL;
    vkshare_buffer_t shared_buf = {0};
    int buf_fd = -1;

    VkBuffer up_buf = VK_NULL_HANDLE, down_buf = VK_NULL_HANDLE;
    VkDeviceMemory up_mem = VK_NULL_HANDLE, down_mem = VK_NULL_HANDLE;
    void *up_map = NULL, *down_map = NULL;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fence = VK_NULL_HANDLE;
    uint32_t *host_buf = NULL;

    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) {
        printf("[skip] Level Zero GPU runtime unavailable\n");
        return 0;
    }
    uint32_t drv_count = 0;
    if (zeDriverGet(&drv_count, NULL) != ZE_RESULT_SUCCESS || drv_count == 0) {
        printf("[skip] no Level Zero drivers found\n");
        return 0;
    }
    ze_driver_handle_t *drivers = (ze_driver_handle_t *)calloc(drv_count, sizeof(*drivers));
    zeDriverGet(&drv_count, drivers);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare_l0_demo",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        free(drivers);
        fprintf(stderr, "vkCreateInstance failed\n");
        goto cleanup;
    }

    uint32_t phys_count = 0;
    vkEnumeratePhysicalDevices(instance, &phys_count, NULL);
    VkPhysicalDevice *phys_list = (VkPhysicalDevice *)calloc(phys_count, sizeof(*phys_list));
    vkEnumeratePhysicalDevices(instance, &phys_count, phys_list);

    for (uint32_t i = 0; i < phys_count && !ze_dev; ++i) {
        if (!vk_has_ext(phys_list[i], VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) ||
            !vk_has_ext(phys_list[i], VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
            continue;
        }
        VkPhysicalDeviceIDProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idp};
        vkGetPhysicalDeviceProperties2(phys_list[i], &p2);
        for (uint32_t d = 0; d < drv_count && !ze_dev; ++d) {
            uint32_t dev_count = 0;
            if (zeDeviceGet(drivers[d], &dev_count, NULL) != ZE_RESULT_SUCCESS || dev_count == 0) {
                continue;
            }
            ze_device_handle_t *zdevs = (ze_device_handle_t *)calloc(dev_count, sizeof(*zdevs));
            zeDeviceGet(drivers[d], &dev_count, zdevs);
            for (uint32_t z = 0; z < dev_count; ++z) {
                ze_device_properties_t zprops = {.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
                if (zeDeviceGetProperties(zdevs[z], &zprops) == ZE_RESULT_SUCCESS &&
                    memcmp(idp.deviceUUID, zprops.uuid.id, 16) == 0) {
                    phys = phys_list[i];
                    ze_drv = drivers[d];
                    ze_dev = zdevs[z];
                    printf("[info] matched Vulkan '%s' <-> Level Zero '%s' by 16-byte UUID\n",
                           p2.properties.deviceName, zprops.name);
                    break;
                }
            }
            free(zdevs);
        }
    }
    free(phys_list);
    free(drivers);
    if (!ze_dev || phys == VK_NULL_HANDLE) {
        printf("[skip] no Vulkan device matches a Level Zero device UUID with DMA_BUF interop\n");
        rc = 0;
        goto cleanup;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs);
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            queue_family = i;
            break;
        }
    }
    free(qfs);
    if (queue_family == UINT32_MAX) {
        goto cleanup;
    }

    const char *exts[2] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = exts,
    };
    if (vkCreateDevice(phys, &dci, NULL, &device) != VK_SUCCESS) {
        goto cleanup;
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    if (vkshare_device_create(instance, phys, device, &share) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_create failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    vkshare_buffer_info_t binfo = {
        .size = DEMO_BUF_BYTES,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .handle_type = VKSHARE_HANDLE_DMA_BUF,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
    };
    if (vkshare_export_buffer(share, &binfo, &shared_buf, &buf_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_buffer (DMA_BUF) failed: %s\n", vkshare_last_error());
        goto cleanup;
    }

    ze_context_desc_t ctx_desc = {.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ze_command_queue_desc_t q_desc = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
    };
    ze_command_list_desc_t cl_desc = {.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    if (zeContextCreate(ze_drv, &ctx_desc, &ze_ctx) != ZE_RESULT_SUCCESS ||
        zeCommandQueueCreate(ze_ctx, ze_dev, &q_desc, &ze_queue) != ZE_RESULT_SUCCESS ||
        zeCommandListCreate(ze_ctx, ze_dev, &cl_desc, &ze_list) != ZE_RESULT_SUCCESS) {
        fprintf(stderr, "Level Zero context/queue/list creation failed\n");
        goto cleanup;
    }

    ze_external_memory_import_fd_t import_fd = {
        .stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD,
        .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
        .fd = buf_fd,
    };
    ze_device_mem_alloc_desc_t alloc_desc = {
        .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        .pNext = &import_fd,
    };
    if (zeMemAllocDevice(ze_ctx, &alloc_desc, (size_t)shared_buf.allocation_size, 0, ze_dev, &ze_imported) !=
        ZE_RESULT_SUCCESS) {
        fprintf(stderr, "zeMemAllocDevice(DMA_BUF import) failed\n");
        goto cleanup;
    }
    close(buf_fd);
    buf_fd = -1;

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    if (create_staging(device, &mp, DEMO_BUF_BYTES, &up_buf, &up_mem, &up_map) != 0 ||
        create_staging(device, &mp, DEMO_BUF_BYTES, &down_buf, &down_mem, &down_map) != 0) {
        goto cleanup;
    }
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = queue_family,
    };
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateCommandPool(device, &cpci, NULL, &cmd_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    cbai.commandPool = cmd_pool;
    if (vkAllocateCommandBuffers(device, &cbai, cmds) != VK_SUCCESS ||
        vkCreateFence(device, &fci, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }

    /* Pass 1 (Vulkan -> Level Zero) */
    uint32_t *up_words = (uint32_t *)up_map;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        up_words[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
    }
    VkMappedMemoryRange flush_r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = up_mem, .size = VK_WHOLE_SIZE};
    vkFlushMappedMemoryRanges(device, 1, &flush_r);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkBufferCopy region = {.size = DEMO_BUF_BYTES};
    vkBeginCommandBuffer(cmds[0], &bi);
    vkCmdCopyBuffer(cmds[0], up_buf, shared_buf.buffer, 1, &region);
    vkEndCommandBuffer(cmds[0]);
    VkSubmitInfo sub1 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmds[0]};
    if (vkQueueSubmit(queue, 1, &sub1, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        goto cleanup;
    }

    host_buf = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    zeCommandListAppendMemoryCopy(ze_list, host_buf, ze_imported, (size_t)DEMO_BUF_BYTES, NULL, 0, NULL);
    zeCommandListClose(ze_list);
    if (zeCommandQueueExecuteCommandLists(ze_queue, 1, &ze_list, NULL) != ZE_RESULT_SUCCESS) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (host_buf[i] != up_words[i]) {
            fprintf(stderr, "Pass 1 (Vulkan -> Level Zero) mismatch at word %u\n", i);
            goto cleanup;
        }
    }
    printf("[ok] Pass 1 (Vulkan -> Level Zero): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);

    /* Pass 2 (Level Zero -> Vulkan) */
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        host_buf[i] = (i * 40503u) ^ 0x5A3C96E1u;
    }
    zeCommandListReset(ze_list);
    zeCommandListAppendMemoryCopy(ze_list, ze_imported, host_buf, (size_t)DEMO_BUF_BYTES, NULL, 0, NULL);
    zeCommandListClose(ze_list);
    if (zeCommandQueueExecuteCommandLists(ze_queue, 1, &ze_list, NULL) != ZE_RESULT_SUCCESS) {
        goto cleanup;
    }

    vkResetFences(device, 1, &fence);
    vkBeginCommandBuffer(cmds[1], &bi);
    vkCmdCopyBuffer(cmds[1], shared_buf.buffer, down_buf, 1, &region);
    vkEndCommandBuffer(cmds[1]);
    VkSubmitInfo sub2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmds[1]};
    if (vkQueueSubmit(queue, 1, &sub2, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        goto cleanup;
    }
    VkMappedMemoryRange inv_r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = down_mem, .size = VK_WHOLE_SIZE};
    vkInvalidateMappedMemoryRanges(device, 1, &inv_r);
    const uint32_t *down_words = (const uint32_t *)down_map;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (down_words[i] != host_buf[i]) {
            fprintf(stderr, "Pass 2 (Level Zero -> Vulkan) mismatch at word %u\n", i);
            goto cleanup;
        }
    }
    printf("[ok] Pass 2 (Level Zero -> Vulkan): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);
    printf("vkshare Level Zero DMA-BUF zero-copy interop demo PASSED\n");
    rc = 0;

cleanup:
    free(host_buf);
    if (buf_fd >= 0) close(buf_fd);
    if (ze_imported && ze_ctx) zeMemFree(ze_ctx, ze_imported);
    if (ze_list) zeCommandListDestroy(ze_list);
    if (ze_queue) zeCommandQueueDestroy(ze_queue);
    if (ze_ctx) zeContextDestroy(ze_ctx);
    if (device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);
    if (fence) vkDestroyFence(device, fence, NULL);
    if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, NULL);
    if (up_map) vkUnmapMemory(device, up_mem);
    if (down_map) vkUnmapMemory(device, down_mem);
    if (up_buf) vkDestroyBuffer(device, up_buf, NULL);
    if (up_mem) vkFreeMemory(device, up_mem, NULL);
    if (down_buf) vkDestroyBuffer(device, down_buf, NULL);
    if (down_mem) vkFreeMemory(device, down_mem, NULL);
    if (share) {
        vkshare_buffer_destroy(share, &shared_buf);
        vkshare_device_destroy(share);
    }
    if (device) vkDestroyDevice(device, NULL);
    if (instance) vkDestroyInstance(instance, NULL);
    return rc;
}

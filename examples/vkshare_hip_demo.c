/*
 * vkshare_hip_demo.c — AMD ROCm / HIP zero-copy Vulkan <-> HIP buffer and
 * external semaphore interop scaffold (mirrors examples/vkshare_cuda_demo.c).
 *
 * Built automatically when /opt/rocm/include/hip/hip_runtime_api.h and
 * libamdhip64 are present. Untested locally without ROCm installed; ready to
 * validate on an AMD ROCm host (same-GPU 16-byte UUID match, OPAQUE_FD).
 *
 * Flow:
 *   1. Vulkan exports a 64 KiB VkBuffer (OPAQUE_FD) via vkshare_export_buffer()
 *      and a timeline VkSemaphore (OPAQUE_FD) via vkshare_export_semaphore().
 *   2. HIP matches the exact GPU by UUID via hipDeviceGetUuid() and imports
 *      both handles via hipImportExternalMemory() / hipImportExternalSemaphore().
 *   3. Pass 1 (Vulkan -> HIP): Vulkan writes pattern A and signals timeline=1;
 *      HIP waits on timeline=1 and verifies every word bit-for-bit.
 *   4. Pass 2 (HIP -> Vulkan): HIP writes pattern B into the same device pointer
 *      and signals timeline=2; Vulkan waits on timeline=2 and verifies bit-for-bit.
 */
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include "vkshare.h"

#include <hip/hip_runtime_api.h>
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEMO_NUM_WORDS 16384u
#define DEMO_BUF_BYTES ((VkDeviceSize)DEMO_NUM_WORDS * sizeof(uint32_t))

static bool check_hip(hipError_t e, const char *what) {
    if (e == hipSuccess) {
        return true;
    }
    fprintf(stderr, "HIP error in %s: %s (%s)\n", what, hipGetErrorName(e), hipGetErrorString(e));
    return false;
}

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
    int hip_count = 0;
    hipStream_t stream = NULL;
    hipExternalMemory_t hip_ext_mem = NULL;
    hipExternalSemaphore_t hip_ext_sem = NULL;
    void *hip_dptr = NULL;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = UINT32_MAX;
    vkshare_device_t *share = NULL;
    vkshare_buffer_t shared_buf = {0};
    vkshare_semaphore_t shared_sem = {0};
    int buf_fd = -1;
    int sem_fd = -1;

    VkBuffer up_buf = VK_NULL_HANDLE, down_buf = VK_NULL_HANDLE;
    VkDeviceMemory up_mem = VK_NULL_HANDLE, down_mem = VK_NULL_HANDLE;
    void *up_map = NULL, *down_map = NULL;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fence = VK_NULL_HANDLE;
    uint32_t *host_buf = NULL;

    if (hipGetDeviceCount(&hip_count) != hipSuccess || hip_count < 1) {
        printf("[skip] no ROCm/HIP devices available\n");
        return 0;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare_hip_demo",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        goto cleanup;
    }

    uint32_t phys_count = 0;
    vkEnumeratePhysicalDevices(instance, &phys_count, NULL);
    VkPhysicalDevice *phys_list = (VkPhysicalDevice *)calloc(phys_count, sizeof(*phys_list));
    vkEnumeratePhysicalDevices(instance, &phys_count, phys_list);
    int matched_hip = -1;
    for (uint32_t i = 0; i < phys_count && matched_hip < 0; ++i) {
        if (!vk_has_ext(phys_list[i], VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) ||
            !vk_has_ext(phys_list[i], VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
            continue;
        }
        VkPhysicalDeviceIDProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idp};
        vkGetPhysicalDeviceProperties2(phys_list[i], &p2);
        for (int h = 0; h < hip_count; ++h) {
            hipUUID uuid;
            memset(&uuid, 0, sizeof(uuid));
            if (hipDeviceGetUuid(&uuid, h) == hipSuccess &&
                memcmp(idp.deviceUUID, uuid.bytes, 16) == 0) {
                phys = phys_list[i];
                matched_hip = h;
                printf("[info] matched Vulkan '%s' <-> HIP device %d by 16-byte deviceUUID\n",
                       p2.properties.deviceName, h);
                break;
            }
        }
    }
    free(phys_list);
    if (phys == VK_NULL_HANDLE || matched_hip < 0) {
        printf("[skip] no Vulkan device matches a HIP device UUID with OPAQUE_FD interop\n");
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
        fprintf(stderr, "no usable Vulkan queue family\n");
        goto cleanup;
    }

    VkPhysicalDeviceTimelineSemaphoreFeatures tl_supported = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &tl_supported,
    };
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!tl_supported.timelineSemaphore) {
        printf("[skip] timeline semaphores not supported on matched GPU\n");
        rc = 0;
        goto cleanup;
    }

    const char *exts[2] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    VkPhysicalDeviceTimelineSemaphoreFeatures tl_enable = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .timelineSemaphore = VK_TRUE,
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
        .pNext = &tl_enable,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = exts,
    };
    if (vkCreateDevice(phys, &dci, NULL, &device) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed\n");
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
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
    };
    if (vkshare_export_buffer(share, &binfo, &shared_buf, &buf_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_buffer failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    vkshare_semaphore_info_t sinfo = {
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .timeline = VK_TRUE,
        .initial_value = 0,
    };
    if (vkshare_export_semaphore(share, &sinfo, &shared_sem, &sem_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_semaphore failed: %s\n", vkshare_last_error());
        goto cleanup;
    }

    if (!check_hip(hipSetDevice(matched_hip), "hipSetDevice") ||
        !check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags")) {
        goto cleanup;
    }

    hipExternalMemoryHandleDesc mem_desc;
    memset(&mem_desc, 0, sizeof(mem_desc));
    mem_desc.type = hipExternalMemoryHandleTypeOpaqueFd;
    mem_desc.handle.fd = buf_fd;
    mem_desc.size = (size_t)shared_buf.allocation_size;
    mem_desc.flags = shared_buf.dedicated_allocation ? hipExternalMemoryDedicated : 0;
    if (!check_hip(hipImportExternalMemory(&hip_ext_mem, &mem_desc), "hipImportExternalMemory")) {
        goto cleanup;
    }
    buf_fd = -1; /* HIP takes ownership on success. */

    hipExternalMemoryBufferDesc map_desc;
    memset(&map_desc, 0, sizeof(map_desc));
    map_desc.offset = 0;
    map_desc.size = (size_t)shared_buf.size;
    if (!check_hip(hipExternalMemoryGetMappedBuffer(&hip_dptr, hip_ext_mem, &map_desc),
                   "hipExternalMemoryGetMappedBuffer")) {
        goto cleanup;
    }

    hipExternalSemaphoreHandleDesc sem_desc;
    memset(&sem_desc, 0, sizeof(sem_desc));
    sem_desc.type = hipExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    sem_desc.handle.fd = sem_fd;
    if (!check_hip(hipImportExternalSemaphore(&hip_ext_sem, &sem_desc), "hipImportExternalSemaphore")) {
        goto cleanup;
    }
    sem_fd = -1; /* HIP takes ownership on success. */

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

    /* Pass 1 (Vulkan -> HIP): timeline = 1 */
    uint32_t *up_words = (uint32_t *)up_map;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        up_words[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
    }
    VkMappedMemoryRange flush_r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up_mem,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(device, 1, &flush_r);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkBufferCopy region = {.size = DEMO_BUF_BYTES};
    vkBeginCommandBuffer(cmds[0], &bi);
    vkCmdCopyBuffer(cmds[0], up_buf, shared_buf.buffer, 1, &region);
    vkEndCommandBuffer(cmds[0]);

    uint64_t val1 = 1;
    VkTimelineSemaphoreSubmitInfo tl_sig = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &val1,
    };
    VkSubmitInfo sub1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tl_sig,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[0],
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &shared_sem.semaphore,
    };
    if (vkQueueSubmit(queue, 1, &sub1, VK_NULL_HANDLE) != VK_SUCCESS) {
        goto cleanup;
    }

    host_buf = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    hipExternalSemaphoreWaitParams hip_wait;
    memset(&hip_wait, 0, sizeof(hip_wait));
    hip_wait.params.fence.value = 1;
    if (!check_hip(hipWaitExternalSemaphoresAsync(&hip_ext_sem, &hip_wait, 1, stream),
                   "hipWaitExternalSemaphoresAsync(1)") ||
        !check_hip(hipMemcpyAsync(host_buf, hip_dptr, (size_t)DEMO_BUF_BYTES, hipMemcpyDeviceToHost, stream),
                   "hipMemcpyAsync(D2H)") ||
        !check_hip(hipStreamSynchronize(stream), "hipStreamSynchronize(Pass 1)")) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (host_buf[i] != up_words[i]) {
            fprintf(stderr, "Pass 1 (Vulkan -> HIP) mismatch at word %u\n", i);
            goto cleanup;
        }
    }
    printf("[ok] Pass 1 (Vulkan -> HIP): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);

    /* Pass 2 (HIP -> Vulkan): timeline = 2 */
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        host_buf[i] = (i * 40503u) ^ 0x5A3C96E1u;
    }
    hipExternalSemaphoreSignalParams hip_sig;
    memset(&hip_sig, 0, sizeof(hip_sig));
    hip_sig.params.fence.value = 2;
    if (!check_hip(hipMemcpyAsync(hip_dptr, host_buf, (size_t)DEMO_BUF_BYTES, hipMemcpyHostToDevice, stream),
                   "hipMemcpyAsync(H2D)") ||
        !check_hip(hipSignalExternalSemaphoresAsync(&hip_ext_sem, &hip_sig, 1, stream),
                   "hipSignalExternalSemaphoresAsync(2)")) {
        goto cleanup;
    }

    vkBeginCommandBuffer(cmds[1], &bi);
    vkCmdCopyBuffer(cmds[1], shared_buf.buffer, down_buf, 1, &region);
    vkEndCommandBuffer(cmds[1]);

    uint64_t val2 = 2;
    VkTimelineSemaphoreSubmitInfo tl_wait = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &val2,
    };
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo sub2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tl_wait,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &shared_sem.semaphore,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[1],
    };
    if (vkQueueSubmit(queue, 1, &sub2, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        goto cleanup;
    }
    check_hip(hipStreamSynchronize(stream), "hipStreamSynchronize(Pass 2)");

    VkMappedMemoryRange inv_r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down_mem,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(device, 1, &inv_r);
    const uint32_t *down_words = (const uint32_t *)down_map;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (down_words[i] != host_buf[i]) {
            fprintf(stderr, "Pass 2 (HIP -> Vulkan) mismatch at word %u\n", i);
            goto cleanup;
        }
    }
    printf("[ok] Pass 2 (HIP -> Vulkan): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);
    printf("vkshare ROCm/HIP zero-copy interop demo PASSED\n");
    rc = 0;

cleanup:
    free(host_buf);
    if (buf_fd >= 0) close(buf_fd);
    if (sem_fd >= 0) close(sem_fd);
    if (hip_dptr) (void)hipFree(hip_dptr);
    if (hip_ext_sem) (void)hipDestroyExternalSemaphore(hip_ext_sem);
    if (hip_ext_mem) (void)hipDestroyExternalMemory(hip_ext_mem);
    if (stream) (void)hipStreamDestroy(stream);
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
        vkshare_semaphore_destroy(share, &shared_sem);
        vkshare_buffer_destroy(share, &shared_buf);
        vkshare_device_destroy(share);
    }
    if (device) vkDestroyDevice(device, NULL);
    if (instance) vkDestroyInstance(instance, NULL);
    return rc;
}

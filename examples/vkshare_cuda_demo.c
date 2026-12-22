/*
 * vkshare_cuda_demo.c — Bidirectional zero-copy Vulkan <-> CUDA buffer and
 * timeline semaphore interop using vkshare + CUDA Driver API.
 *
 * Flow (zero CPU bounce of shared memory):
 *   1. Vulkan exports a 64 KiB VkBuffer (OPAQUE_FD) via vkshare_export_buffer()
 *      and a timeline VkSemaphore (OPAQUE_FD) via vkshare_export_semaphore().
 *   2. CUDA Driver API matches the exact GPU by UUID and imports both handles
 *      via cuImportExternalMemory() and cuImportExternalSemaphore().
 *   3. Pass 1 (Vulkan -> CUDA): Vulkan writes a pattern into the shared buffer
 *      and signals timeline=1; CUDA waits on timeline=1 on the GPU and verifies
 *      every word matches bit-for-bit.
 *   4. Pass 2 (CUDA -> Vulkan): CUDA writes a second pattern directly into the
 *      same shared GPU buffer and signals timeline=2; Vulkan waits on timeline=2
 *      on the GPU and verifies every word matches bit-for-bit.
 */
#include "vkshare.h"

#include <cuda.h>
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEMO_NUM_WORDS 16384u
#define DEMO_BUF_BYTES ((VkDeviceSize)DEMO_NUM_WORDS * sizeof(uint32_t))

static bool check_cu(CUresult r, const char *what) {
    if (r == CUDA_SUCCESS) {
        return true;
    }
    const char *name = NULL;
    const char *desc = NULL;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &desc);
    fprintf(stderr, "CUDA error in %s: %s (%s)\n", what, name ? name : "?", desc ? desc : "?");
    return false;
}

static bool device_has_ext(VkPhysicalDevice phys, const char *name) {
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

    CUdevice cu_dev = 0;
    CUcontext cu_ctx = NULL;
    CUstream cu_stream = NULL;
    CUexternalMemory cu_ext_mem = NULL;
    CUexternalSemaphore cu_ext_sem = NULL;
    CUdeviceptr cu_dptr = 0;

    uint32_t *host_check = NULL;
    uint32_t *cuda_pattern = NULL;

    if (!check_cu(cuInit(0), "cuInit")) {
        return 1;
    }
    int cu_count = 0;
    if (!check_cu(cuDeviceGetCount(&cu_count), "cuDeviceGetCount") || cu_count == 0) {
        printf("[skip] no CUDA devices available\n");
        return 0;
    }

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare-cuda-demo",
        .pEngineName = "vkshare",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        goto cleanup;
    }

    /* Match Vulkan physical device to CUDA device by 16-byte device UUID. */
    uint32_t vk_count = 0;
    vkEnumeratePhysicalDevices(instance, &vk_count, NULL);
    VkPhysicalDevice *vk_devs = (VkPhysicalDevice *)calloc(vk_count, sizeof(*vk_devs));
    if (!vk_devs || vkEnumeratePhysicalDevices(instance, &vk_count, vk_devs) != VK_SUCCESS) {
        free(vk_devs);
        fprintf(stderr, "vkEnumeratePhysicalDevices failed\n");
        goto cleanup;
    }

    bool matched = false;
    for (uint32_t i = 0; i < vk_count && !matched; ++i) {
        VkPhysicalDeviceIDProperties id_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &id_props,
        };
        vkGetPhysicalDeviceProperties2(vk_devs[i], &props2);

        for (int c = 0; c < cu_count; ++c) {
            CUdevice cand;
            CUuuid cu_uuid;
            if (cuDeviceGet(&cand, c) != CUDA_SUCCESS ||
                cuDeviceGetUuid(&cu_uuid, cand) != CUDA_SUCCESS) {
                continue;
            }
            if (memcmp(id_props.deviceUUID, cu_uuid.bytes, 16) == 0) {
                uint32_t qcount = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(vk_devs[i], &qcount, NULL);
                VkQueueFamilyProperties *qprops = (VkQueueFamilyProperties *)calloc(qcount, sizeof(*qprops));
                vkGetPhysicalDeviceQueueFamilyProperties(vk_devs[i], &qcount, qprops);
                for (uint32_t q = 0; q < qcount; ++q) {
                    if ((qprops[q].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT)) != 0) {
                        phys = vk_devs[i];
                        queue_family = q;
                        cu_dev = cand;
                        matched = true;
                        printf("[info] matched GPU by UUID: %s (Vulkan API %u.%u.%u, CUDA dev %d)\n",
                               props2.properties.deviceName,
                               VK_VERSION_MAJOR(props2.properties.apiVersion),
                               VK_VERSION_MINOR(props2.properties.apiVersion),
                               VK_VERSION_PATCH(props2.properties.apiVersion),
                               c);
                        break;
                    }
                }
                free(qprops);
                if (matched) break;
            }
        }
    }
    free(vk_devs);
    if (!matched) {
        printf("[skip] no Vulkan device matched any CUDA device UUID\n");
        rc = 0;
        goto cleanup;
    }

    if (!device_has_ext(phys, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) ||
        !device_has_ext(phys, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
        fprintf(stderr, "GPU lacks VK_KHR_external_memory_fd or VK_KHR_external_semaphore_fd\n");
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
        fprintf(stderr, "timeline semaphores not supported on this GPU\n");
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

    /* Export VkBuffer + timeline VkSemaphore via vkshare (OPAQUE_FD). */
    vkshare_buffer_info_t binfo = {
        .size = DEMO_BUF_BYTES,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
        .flags = 0,
    };
    if (vkshare_export_buffer(share, &binfo, &shared_buf, &buf_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_buffer failed: %s\n", vkshare_last_error());
        goto cleanup;
    }
    printf("[info] vkshare exported VkBuffer: size=%llu alloc=%llu dedicated=%u fd=%d\n",
           (unsigned long long)shared_buf.size,
           (unsigned long long)shared_buf.allocation_size,
           shared_buf.dedicated_allocation,
           buf_fd);

    vkshare_semaphore_info_t sinfo = {
        .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
        .timeline = VK_TRUE,
        .initial_value = 0,
    };
    if (vkshare_export_semaphore(share, &sinfo, &shared_sem, &sem_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_semaphore failed: %s\n", vkshare_last_error());
        goto cleanup;
    }

    /* Attach CUDA primary context and import both fds zero-copy. */
    if (!check_cu(cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev), "cuDevicePrimaryCtxRetain") ||
        !check_cu(cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent") ||
        !check_cu(cuStreamCreate(&cu_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")) {
        goto cleanup;
    }

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC mem_desc;
    memset(&mem_desc, 0, sizeof(mem_desc));
    mem_desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    mem_desc.handle.fd = buf_fd;
    mem_desc.size = shared_buf.allocation_size;
    mem_desc.flags = shared_buf.dedicated_allocation ? CUDA_EXTERNAL_MEMORY_DEDICATED : 0;
    if (!check_cu(cuImportExternalMemory(&cu_ext_mem, &mem_desc), "cuImportExternalMemory")) {
        goto cleanup;
    }
    buf_fd = -1; /* CUDA owns the fd on success. */

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC map_desc;
    memset(&map_desc, 0, sizeof(map_desc));
    map_desc.offset = 0;
    map_desc.size = shared_buf.size;
    if (!check_cu(cuExternalMemoryGetMappedBuffer(&cu_dptr, cu_ext_mem, &map_desc),
                  "cuExternalMemoryGetMappedBuffer")) {
        goto cleanup;
    }

    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sem_desc;
    memset(&sem_desc, 0, sizeof(sem_desc));
    sem_desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD;
    sem_desc.handle.fd = sem_fd;
    if (!check_cu(cuImportExternalSemaphore(&cu_ext_sem, &sem_desc), "cuImportExternalSemaphore")) {
        goto cleanup;
    }
    sem_fd = -1; /* CUDA owns the fd on success. */
    printf("[ok] CUDA imported VkBuffer (CUdeviceptr=0x%llx) + timeline semaphore zero-copy\n",
           (unsigned long long)cu_dptr);

    /* Create Vulkan staging buffers & command buffers. */
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    if (create_staging(device, &mp, DEMO_BUF_BYTES, &up_buf, &up_mem, &up_map) != 0 ||
        create_staging(device, &mp, DEMO_BUF_BYTES, &down_buf, &down_mem, &down_map) != 0) {
        fprintf(stderr, "failed creating staging buffers\n");
        goto cleanup;
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = queue_family,
    };
    if (vkCreateCommandPool(device, &cpci, NULL, &cmd_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    if (vkAllocateCommandBuffers(device, &cbai, cmds) != VK_SUCCESS) {
        goto cleanup;
    }
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(device, &fci, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }

    /* --- PASS 1: Vulkan writes pattern A -> signals timeline=1 -> CUDA waits on GPU & verifies --- */
    uint32_t *up_words = (uint32_t *)up_map;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        up_words[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
    }
    VkMappedMemoryRange flush_r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = up_mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(device, 1, &flush_r);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = DEMO_BUF_BYTES};
    vkBeginCommandBuffer(cmds[0], &bi);
    vkCmdCopyBuffer(cmds[0], up_buf, shared_buf.buffer, 1, &region);
    vkEndCommandBuffer(cmds[0]);

    uint64_t val1 = 1;
    VkTimelineSemaphoreSubmitInfo tl_sig = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &val1,
    };
    VkSubmitInfo sub_vk_to_cu = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tl_sig,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[0],
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &shared_sem.semaphore,
    };
    if (vkQueueSubmit(queue, 1, &sub_vk_to_cu, VK_NULL_HANDLE) != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit(Pass 1) failed\n");
        goto cleanup;
    }

    host_check = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS cu_wait;
    memset(&cu_wait, 0, sizeof(cu_wait));
    cu_wait.params.fence.value = 1;
    if (!check_cu(cuWaitExternalSemaphoresAsync(&cu_ext_sem, &cu_wait, 1, cu_stream),
                  "cuWaitExternalSemaphoresAsync(1)") ||
        !check_cu(cuMemcpyDtoHAsync(host_check, cu_dptr, (size_t)DEMO_BUF_BYTES, cu_stream),
                  "cuMemcpyDtoHAsync") ||
        !check_cu(cuStreamSynchronize(cu_stream), "cuStreamSynchronize(Pass 1)")) {
        goto cleanup;
    }

    size_t mismatches = 0;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (host_check[i] != up_words[i]) {
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "Pass 1 (Vulkan -> CUDA) mismatch: %zu words\n", mismatches);
        goto cleanup;
    }
    printf("[ok] Pass 1 (Vulkan -> CUDA): %u words verified bit-for-bit via timeline=1\n", DEMO_NUM_WORDS);

    /* --- PASS 2: CUDA writes pattern B -> signals timeline=2 -> Vulkan waits on GPU & verifies --- */
    cuda_pattern = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        cuda_pattern[i] = (i * 2246822519u) ^ 0xCAFEBABEu;
    }
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS cu_sig;
    memset(&cu_sig, 0, sizeof(cu_sig));
    cu_sig.params.fence.value = 2;
    if (!check_cu(cuMemcpyHtoDAsync(cu_dptr, cuda_pattern, (size_t)DEMO_BUF_BYTES, cu_stream),
                  "cuMemcpyHtoDAsync") ||
        !check_cu(cuSignalExternalSemaphoresAsync(&cu_ext_sem, &cu_sig, 1, cu_stream),
                  "cuSignalExternalSemaphoresAsync(2)")) {
        goto cleanup;
    }

    memset(down_map, 0, (size_t)DEMO_BUF_BYTES);
    vkBeginCommandBuffer(cmds[1], &bi);
    vkCmdCopyBuffer(cmds[1], shared_buf.buffer, down_buf, 1, &region);
    vkEndCommandBuffer(cmds[1]);

    uint64_t val2 = 2;
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkTimelineSemaphoreSubmitInfo tl_wait = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &val2,
    };
    VkSubmitInfo sub_cu_to_vk = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tl_wait,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &shared_sem.semaphore,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[1],
    };
    if (vkQueueSubmit(queue, 1, &sub_cu_to_vk, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
        fprintf(stderr, "Pass 2 (CUDA -> Vulkan) submit/wait failed\n");
        goto cleanup;
    }
    if (!check_cu(cuStreamSynchronize(cu_stream), "cuStreamSynchronize(Pass 2)")) {
        goto cleanup;
    }

    VkMappedMemoryRange inv_r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = down_mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(device, 1, &inv_r);
    const uint32_t *down_words = (const uint32_t *)down_map;
    mismatches = 0;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (down_words[i] != cuda_pattern[i]) {
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "Pass 2 (CUDA -> Vulkan) mismatch: %zu words\n", mismatches);
        goto cleanup;
    }
    printf("[ok] Pass 2 (CUDA -> Vulkan): %u words verified bit-for-bit via timeline=2\n", DEMO_NUM_WORDS);
    printf("vkshare CUDA zero-copy interop PASSED\n");
    rc = 0;

cleanup:
    free(host_check);
    free(cuda_pattern);
    if (cu_ctx) {
        if (cu_stream) cuStreamDestroy(cu_stream);
        if (cu_ext_sem) cuDestroyExternalSemaphore(cu_ext_sem);
        if (cu_dptr) cuMemFree(cu_dptr);
        if (cu_ext_mem) cuDestroyExternalMemory(cu_ext_mem);
        cuDevicePrimaryCtxRelease(cu_dev);
    }
    if (buf_fd >= 0) close(buf_fd);
    if (sem_fd >= 0) close(sem_fd);
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, NULL);
        if (cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, cmd_pool, NULL);
        if (up_map) vkUnmapMemory(device, up_mem);
        if (down_map) vkUnmapMemory(device, down_mem);
        if (up_buf != VK_NULL_HANDLE) vkDestroyBuffer(device, up_buf, NULL);
        if (up_mem != VK_NULL_HANDLE) vkFreeMemory(device, up_mem, NULL);
        if (down_buf != VK_NULL_HANDLE) vkDestroyBuffer(device, down_buf, NULL);
        if (down_mem != VK_NULL_HANDLE) vkFreeMemory(device, down_mem, NULL);
    }
    if (share) {
        if (shared_sem.semaphore != VK_NULL_HANDLE) vkshare_semaphore_destroy(share, &shared_sem);
        if (shared_buf.buffer != VK_NULL_HANDLE || shared_buf.memory != VK_NULL_HANDLE) {
            vkshare_buffer_destroy(share, &shared_buf);
        }
        vkshare_device_destroy(share);
    }
    if (device != VK_NULL_HANDLE) vkDestroyDevice(device, NULL);
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, NULL);
    return rc;
}

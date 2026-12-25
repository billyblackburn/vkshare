/*
 * vkshare_gl_demo.c — Bidirectional zero-copy Vulkan <-> OpenGL/EGL buffer and
 * binary semaphore interop using vkshare + GL_EXT_memory_object_fd / GL_EXT_semaphore_fd.
 *
 * Uses headless EGL_PLATFORM_SURFACELESS_MESA when available and matches the
 * exact 16-byte GPU deviceUUID. Skips cleanly (exit 0) if headless EGL, the GL
 * external-memory extensions, or a matching GPU UUID are unavailable; set
 * VKSHARE_REQUIRE_GL=1 to turn a skip into a failure.
 *
 * Flow:
 *   1. Vulkan exports a 64 KiB VkBuffer (OPAQUE_FD) and two binary VkSemaphores
 *      (sem_vk_to_gl, sem_gl_to_vk — GL_EXT_semaphore_fd uses binary semaphores).
 *   2. OpenGL imports the buffer via glImportMemoryFdEXT + glBufferStorageMemEXT
 *      and imports both semaphores via glImportSemaphoreFdEXT.
 *   3. Pass 1 (Vulkan -> OpenGL): Vulkan writes pattern A and signals sem_vk_to_gl;
 *      OpenGL waits on sem_vk_to_gl and reads back via glGetBufferSubData.
 *   4. Pass 2 (OpenGL -> Vulkan): OpenGL writes pattern B via glBufferSubData and
 *      signals sem_gl_to_vk; Vulkan waits on sem_gl_to_vk and verifies bit-for-bit.
 */
#include "egl_gl_abi.h"
#include "vkshare.h"

#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DEMO_NUM_WORDS 16384u
#define DEMO_BUF_BYTES ((VkDeviceSize)DEMO_NUM_WORDS * sizeof(uint32_t))

static int env_true(const char *name) {
    const char *v = getenv(name);
    return v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "TRUE") == 0);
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

static bool gl_has_ext(PFNGLGETSTRINGIPROC get_stringi, GLint num_exts, const char *target) {
    for (GLint i = 0; i < num_exts; ++i) {
        const char *ext = (const char *)get_stringi(GL_EXTENSIONS, (GLuint)i);
        if (ext && strcmp(ext, target) == 0) {
            return true;
        }
    }
    return false;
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
    int require_gl = env_true("VKSHARE_REQUIRE_GL");
    int rc = require_gl ? 1 : 0;

    EGLDisplay egl_dpy = EGL_NO_DISPLAY;
    EGLContext egl_ctx = EGL_NO_CONTEXT;
    bool egl_inited = false;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = UINT32_MAX;
    vkshare_device_t *share = NULL;
    vkshare_buffer_t shared_buf = {0};
    vkshare_semaphore_t sem_vk_to_gl = {0};
    vkshare_semaphore_t sem_gl_to_vk = {0};
    int buf_fd = -1;
    int sem_v2g_fd = -1;
    int sem_g2v_fd = -1;

    VkBuffer up_buf = VK_NULL_HANDLE, down_buf = VK_NULL_HANDLE;
    VkDeviceMemory up_mem = VK_NULL_HANDLE, down_mem = VK_NULL_HANDLE;
    void *up_map = NULL, *down_map = NULL;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence fence = VK_NULL_HANDLE;

    GLuint gl_mem_obj = 0;
    GLuint gl_buf = 0;
    GLuint gl_sem_wait = 0;
    GLuint gl_sem_sig = 0;
    uint32_t *gl_readback = NULL;
    uint32_t *gl_write = NULL;
    PFNGLDELETEMEMORYOBJECTSEXTPROC p_glDeleteMemoryObjectsEXT = NULL;
    PFNGLDELETESEMAPHORESEXTPROC p_glDeleteSemaphoresEXT = NULL;

    /* 1. Initialize headless EGL surfaceless OpenGL context. */
    PFNEGLGETPLATFORMDISPLAYEXTPROC get_platform_display =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)(void (*)(void))eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (get_platform_display) {
        egl_dpy = get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    }
    if (egl_dpy == EGL_NO_DISPLAY) {
        egl_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    }
    if (egl_dpy == EGL_NO_DISPLAY) {
        printf("[skip] no EGL display available for OpenGL interop demo\n");
        goto cleanup;
    }
    EGLint egl_maj = 0, egl_min = 0;
    if (!eglInitialize(egl_dpy, &egl_maj, &egl_min)) {
        printf("[skip] eglInitialize failed\n");
        goto cleanup;
    }
    egl_inited = true;
    if (!eglBindAPI(EGL_OPENGL_API)) {
        printf("[skip] eglBindAPI(EGL_OPENGL_API) unsupported\n");
        goto cleanup;
    }
    const EGLint cfg_attrs[] = {
        EGL_SURFACE_TYPE, 0,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE,
    };
    EGLConfig cfg = NULL;
    EGLint num_cfg = 0;
    if (!eglChooseConfig(egl_dpy, cfg_attrs, &cfg, 1, &num_cfg) || num_cfg < 1) {
        printf("[skip] no surfaceless OpenGL EGLConfig available\n");
        goto cleanup;
    }
    const EGLint ctx_attrs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 5,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE,
    };
    egl_ctx = eglCreateContext(egl_dpy, cfg, EGL_NO_CONTEXT, ctx_attrs);
    if (egl_ctx == EGL_NO_CONTEXT) {
        printf("[skip] OpenGL 4.5 core surfaceless context unavailable\n");
        goto cleanup;
    }
    if (!eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx)) {
        printf("[skip] eglMakeCurrent(surfaceless) failed\n");
        goto cleanup;
    }

    const char *renderer = (const char *)glGetString(GL_RENDERER);
    PFNGLGETSTRINGIPROC p_glGetStringi =
        (PFNGLGETSTRINGIPROC)(void (*)(void))eglGetProcAddress("glGetStringi");
    PFNGLGETUNSIGNEDBYTEI_VEXTPROC p_glGetUnsignedBytei_vEXT =
        (PFNGLGETUNSIGNEDBYTEI_VEXTPROC)(void (*)(void))eglGetProcAddress("glGetUnsignedBytei_vEXT");
    PFNGLCREATEMEMORYOBJECTSEXTPROC p_glCreateMemoryObjectsEXT =
        (PFNGLCREATEMEMORYOBJECTSEXTPROC)(void (*)(void))eglGetProcAddress("glCreateMemoryObjectsEXT");
    p_glDeleteMemoryObjectsEXT =
        (PFNGLDELETEMEMORYOBJECTSEXTPROC)(void (*)(void))eglGetProcAddress("glDeleteMemoryObjectsEXT");
    PFNGLMEMORYOBJECTPARAMETERIVEXTPROC p_glMemoryObjectParameterivEXT =
        (PFNGLMEMORYOBJECTPARAMETERIVEXTPROC)(void (*)(void))eglGetProcAddress("glMemoryObjectParameterivEXT");
    PFNGLIMPORTMEMORYFDEXTPROC p_glImportMemoryFdEXT =
        (PFNGLIMPORTMEMORYFDEXTPROC)(void (*)(void))eglGetProcAddress("glImportMemoryFdEXT");
    PFNGLBUFFERSTORAGEMEMEXTPROC p_glBufferStorageMemEXT =
        (PFNGLBUFFERSTORAGEMEMEXTPROC)(void (*)(void))eglGetProcAddress("glBufferStorageMemEXT");
    PFNGLGENSEMAPHORESEXTPROC p_glGenSemaphoresEXT =
        (PFNGLGENSEMAPHORESEXTPROC)(void (*)(void))eglGetProcAddress("glGenSemaphoresEXT");
    p_glDeleteSemaphoresEXT =
        (PFNGLDELETESEMAPHORESEXTPROC)(void (*)(void))eglGetProcAddress("glDeleteSemaphoresEXT");
    PFNGLIMPORTSEMAPHOREFDEXTPROC p_glImportSemaphoreFdEXT =
        (PFNGLIMPORTSEMAPHOREFDEXTPROC)(void (*)(void))eglGetProcAddress("glImportSemaphoreFdEXT");
    PFNGLWAITSEMAPHOREEXTPROC p_glWaitSemaphoreEXT =
        (PFNGLWAITSEMAPHOREEXTPROC)(void (*)(void))eglGetProcAddress("glWaitSemaphoreEXT");
    PFNGLSIGNALSEMAPHOREEXTPROC p_glSignalSemaphoreEXT =
        (PFNGLSIGNALSEMAPHOREEXTPROC)(void (*)(void))eglGetProcAddress("glSignalSemaphoreEXT");

    GLint num_exts = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &num_exts);
    if (!p_glGetStringi || !p_glGetUnsignedBytei_vEXT || !p_glCreateMemoryObjectsEXT ||
        !p_glDeleteMemoryObjectsEXT || !p_glMemoryObjectParameterivEXT || !p_glImportMemoryFdEXT ||
        !p_glBufferStorageMemEXT || !p_glGenSemaphoresEXT || !p_glDeleteSemaphoresEXT ||
        !p_glImportSemaphoreFdEXT || !p_glWaitSemaphoreEXT || !p_glSignalSemaphoreEXT ||
        !gl_has_ext(p_glGetStringi, num_exts, "GL_EXT_memory_object") ||
        !gl_has_ext(p_glGetStringi, num_exts, "GL_EXT_memory_object_fd") ||
        !gl_has_ext(p_glGetStringi, num_exts, "GL_EXT_semaphore") ||
        !gl_has_ext(p_glGetStringi, num_exts, "GL_EXT_semaphore_fd")) {
        printf("[skip] OpenGL renderer '%s' lacks GL_EXT_memory_object_fd / GL_EXT_semaphore_fd\n",
               renderer ? renderer : "?");
        goto cleanup;
    }

    GLint num_uuids = 0;
    glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, &num_uuids);
    if (num_uuids < 1) {
        printf("[skip] OpenGL renderer '%s' reports no GL_DEVICE_UUID_EXT\n", renderer ? renderer : "?");
        goto cleanup;
    }
    uint8_t gl_uuids[16][GL_UUID_SIZE_EXT];
    if (num_uuids > 16) {
        num_uuids = 16;
    }
    for (GLint i = 0; i < num_uuids; ++i) {
        memset(gl_uuids[i], 0, GL_UUID_SIZE_EXT);
        p_glGetUnsignedBytei_vEXT(GL_DEVICE_UUID_EXT, (GLuint)i, gl_uuids[i]);
    }

    /* 2. Create Vulkan instance & pick physical device matching GL_DEVICE_UUID_EXT. */
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vkshare_gl_demo",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        rc = 1;
        goto cleanup;
    }

    uint32_t phys_count = 0;
    vkEnumeratePhysicalDevices(instance, &phys_count, NULL);
    if (phys_count == 0) {
        printf("[skip] no Vulkan physical devices found\n");
        goto cleanup;
    }
    VkPhysicalDevice *phys_list = (VkPhysicalDevice *)calloc(phys_count, sizeof(*phys_list));
    vkEnumeratePhysicalDevices(instance, &phys_count, phys_list);
    VkPhysicalDeviceProperties chosen_props = {0};
    for (uint32_t i = 0; i < phys_count; ++i) {
        VkPhysicalDeviceIDProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idp};
        vkGetPhysicalDeviceProperties2(phys_list[i], &p2);
        bool match = false;
        for (GLint u = 0; u < num_uuids; ++u) {
            if (memcmp(idp.deviceUUID, gl_uuids[u], GL_UUID_SIZE_EXT) == 0) {
                match = true;
                break;
            }
        }
        if (match &&
            vk_has_ext(phys_list[i], VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
            vk_has_ext(phys_list[i], VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME)) {
            phys = phys_list[i];
            chosen_props = p2.properties;
            break;
        }
    }
    free(phys_list);
    if (phys == VK_NULL_HANDLE) {
        printf("[skip] no Vulkan device matches OpenGL renderer '%s' UUID with OPAQUE_FD interop\n",
               renderer ? renderer : "?");
        goto cleanup;
    }
    printf("[info] matched Vulkan '%s' <-> OpenGL '%s' by 16-byte deviceUUID\n",
           chosen_props.deviceName, renderer ? renderer : "?");

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs);
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
            queue_family = i;
            break;
        }
    }
    free(qfs);
    if (queue_family == UINT32_MAX) {
        fprintf(stderr, "no usable Vulkan queue family\n");
        rc = 1;
        goto cleanup;
    }

    const char *exts[2] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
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
        fprintf(stderr, "vkCreateDevice failed\n");
        rc = 1;
        goto cleanup;
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    if (vkshare_device_create(instance, phys, device, &share) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_device_create failed: %s\n", vkshare_last_error());
        rc = 1;
        goto cleanup;
    }
    vkshare_caps_t caps = {0};
    vkshare_device_caps(share, &caps);
    if (!caps.opaque_fd_buffer_export || !caps.semaphore_opaque_fd_export) {
        printf("[skip] Vulkan device lacks OPAQUE_FD buffer/semaphore export (buf=%u sem=%u)\n",
               caps.opaque_fd_buffer_export, caps.semaphore_opaque_fd_export);
        goto cleanup;
    }

    /* 3. Export 64 KiB VkBuffer + two binary VkSemaphores via vkshare (OPAQUE_FD). */
    rc = 1;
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
        .timeline = VK_FALSE,
    };
    if (vkshare_export_semaphore(share, &sinfo, &sem_vk_to_gl, &sem_v2g_fd) != VK_SUCCESS ||
        vkshare_export_semaphore(share, &sinfo, &sem_gl_to_vk, &sem_g2v_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkshare_export_semaphore (binary) failed: %s\n", vkshare_last_error());
        goto cleanup;
    }

    /* 4. Import buffer + both binary semaphores into OpenGL (GL consumes fds on success). */
    while (glGetError() != GL_NO_ERROR) {}
    p_glCreateMemoryObjectsEXT(1, &gl_mem_obj);
    GLint ded = shared_buf.dedicated_allocation ? (GLint)GL_TRUE : (GLint)GL_FALSE;
    p_glMemoryObjectParameterivEXT(gl_mem_obj, GL_DEDICATED_MEMORY_OBJECT_EXT, &ded);
    p_glImportMemoryFdEXT(gl_mem_obj, (GLuint64)shared_buf.allocation_size, GL_HANDLE_TYPE_OPAQUE_FD_EXT, buf_fd);
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "glImportMemoryFdEXT failed (GL error=0x%x)\n", err);
        goto cleanup;
    }
    buf_fd = -1;

    glGenBuffers(1, &gl_buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gl_buf);
    p_glBufferStorageMemEXT(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)shared_buf.size, gl_mem_obj, 0);
    err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "glBufferStorageMemEXT failed (GL error=0x%x)\n", err);
        goto cleanup;
    }

    p_glGenSemaphoresEXT(1, &gl_sem_wait);
    p_glImportSemaphoreFdEXT(gl_sem_wait, GL_HANDLE_TYPE_OPAQUE_FD_EXT, sem_v2g_fd);
    err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "glImportSemaphoreFdEXT(wait) failed (GL error=0x%x)\n", err);
        goto cleanup;
    }
    sem_v2g_fd = -1;

    p_glGenSemaphoresEXT(1, &gl_sem_sig);
    p_glImportSemaphoreFdEXT(gl_sem_sig, GL_HANDLE_TYPE_OPAQUE_FD_EXT, sem_g2v_fd);
    err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "glImportSemaphoreFdEXT(signal) failed (GL error=0x%x)\n", err);
        goto cleanup;
    }
    sem_g2v_fd = -1;
    printf("[ok] OpenGL imported VkBuffer (alloc=%llu dedicated=%u) + 2 binary semaphores zero-copy\n",
           (unsigned long long)shared_buf.allocation_size, shared_buf.dedicated_allocation);

    /* 5. Create Vulkan staging buffers & command buffers. */
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    if (create_staging(device, &mp, DEMO_BUF_BYTES, &up_buf, &up_mem, &up_map) != 0 ||
        create_staging(device, &mp, DEMO_BUF_BYTES, &down_buf, &down_mem, &down_map) != 0) {
        fprintf(stderr, "failed creating Vulkan staging buffers\n");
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

    /* --- PASS 1: Vulkan writes pattern A -> signals sem_vk_to_gl -> OpenGL waits & verifies --- */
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

    VkSubmitInfo sub1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[0],
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem_vk_to_gl.semaphore,
    };
    if (vkQueueSubmit(queue, 1, &sub1, VK_NULL_HANDLE) != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit(Pass 1) failed\n");
        goto cleanup;
    }

    gl_readback = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    gl_write = (uint32_t *)calloc(DEMO_NUM_WORDS, sizeof(uint32_t));
    if (!gl_readback || !gl_write) {
        goto cleanup;
    }

    p_glWaitSemaphoreEXT(gl_sem_wait, 1, &gl_buf, 0, NULL, NULL);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)DEMO_BUF_BYTES, gl_readback);
    glFinish();
    size_t mismatches = 0;
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        if (gl_readback[i] != up_words[i]) {
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "Pass 1 (Vulkan -> OpenGL) mismatch: %zu words\n", mismatches);
        goto cleanup;
    }
    printf("[ok] Pass 1 (Vulkan -> OpenGL): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);

    /* --- PASS 2: OpenGL writes pattern B -> signals sem_gl_to_vk -> Vulkan waits & verifies --- */
    for (uint32_t i = 0; i < DEMO_NUM_WORDS; ++i) {
        gl_write[i] = (i * 40503u) ^ 0x5A3C96E1u;
    }
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)DEMO_BUF_BYTES, gl_write);
    p_glSignalSemaphoreEXT(gl_sem_sig, 1, &gl_buf, 0, NULL, NULL);
    glFlush();

    vkBeginCommandBuffer(cmds[1], &bi);
    vkCmdCopyBuffer(cmds[1], shared_buf.buffer, down_buf, 1, &region);
    vkEndCommandBuffer(cmds[1]);

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo sub2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &sem_gl_to_vk.semaphore,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmds[1],
    };
    if (vkQueueSubmit(queue, 1, &sub2, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        fprintf(stderr, "Vulkan Pass 2 wait/submit failed\n");
        goto cleanup;
    }
    glFinish();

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
        if (down_words[i] != gl_write[i]) {
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        fprintf(stderr, "Pass 2 (OpenGL -> Vulkan) mismatch: %zu words\n", mismatches);
        goto cleanup;
    }
    printf("[ok] Pass 2 (OpenGL -> Vulkan): %u words verified bit-for-bit\n", DEMO_NUM_WORDS);
    printf("vkshare OpenGL/EGL zero-copy interop demo PASSED\n");
    rc = 0;

cleanup:
    free(gl_readback);
    free(gl_write);
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
    }
    if (egl_ctx != EGL_NO_CONTEXT && egl_inited) {
        if (gl_buf) glDeleteBuffers(1, &gl_buf);
        if (gl_mem_obj && p_glDeleteMemoryObjectsEXT) p_glDeleteMemoryObjectsEXT(1, &gl_mem_obj);
        if (gl_sem_wait && p_glDeleteSemaphoresEXT) p_glDeleteSemaphoresEXT(1, &gl_sem_wait);
        if (gl_sem_sig && p_glDeleteSemaphoresEXT) p_glDeleteSemaphoresEXT(1, &gl_sem_sig);
        glFinish();
    }
    if (buf_fd >= 0) close(buf_fd);
    if (sem_v2g_fd >= 0) close(sem_v2g_fd);
    if (sem_g2v_fd >= 0) close(sem_g2v_fd);
    if (fence) vkDestroyFence(device, fence, NULL);
    if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, NULL);
    if (up_map) vkUnmapMemory(device, up_mem);
    if (down_map) vkUnmapMemory(device, down_mem);
    if (up_buf) vkDestroyBuffer(device, up_buf, NULL);
    if (up_mem) vkFreeMemory(device, up_mem, NULL);
    if (down_buf) vkDestroyBuffer(device, down_buf, NULL);
    if (down_mem) vkFreeMemory(device, down_mem, NULL);
    if (share) {
        vkshare_semaphore_destroy(share, &sem_vk_to_gl);
        vkshare_semaphore_destroy(share, &sem_gl_to_vk);
        vkshare_buffer_destroy(share, &shared_buf);
        vkshare_device_destroy(share);
    }
    if (device) vkDestroyDevice(device, NULL);
    if (instance) vkDestroyInstance(instance, NULL);
    if (egl_inited) {
        eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(egl_dpy, egl_ctx);
        eglTerminate(egl_dpy);
    }
    return rc;
}

# vkshare

**Standard Vulkan external-memory + external-semaphore interop for Linux apps — no new standard, no new device.**

`vkshare` is a small C11 library for sharing 2D images, buffers, and semaphores between Vulkan
devices or processes. It attaches to the application's existing `VkInstance` /
`VkPhysicalDevice` / `VkDevice` and uses existing Khronos extensions:

| Extension | Used for |
| --- | --- |
| `VK_KHR_external_memory_fd` | Export/import Linux file descriptors for `VkDeviceMemory` |
| `VK_EXT_external_memory_dma_buf` | DMA-BUF handle type for buffers/images |
| `VK_EXT_image_drm_format_modifier` | `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT` images and modifier selection |
| `VK_KHR_external_semaphore_fd` | Export/import `OPAQUE_FD` (binary + timeline) and `SYNC_FD` (binary one-shot) external semaphores |

The app keeps ownership of its Vulkan instance, device, queues, command buffers, layout
transitions, synchronization protocol, UI, and lifetime. `vkshare` never creates a
`VkDevice` or `VkQueue` and never submits work.

## What it provides

- **Attach to an app device** — `vkshare_device_create(instance, physical_device, device, &ctx)`
- **Capability queries** — `vkshare_device_caps`, `vkshare_query_image_support`,
  `vkshare_query_buffer_support`, `vkshare_find_drm_modifier`
- **Shareable buffers** —
  - `vkshare_export_buffer`: create an exportable `VkBuffer` and return its `VkBuffer`,
    `VkDeviceMemory`, `size`, `allocation_size`, `dedicated_allocation`, and fd
  - `vkshare_import_buffer`: import an fd into an app device (duplicates the fd with
    `FD_CLOEXEC`, validates fd size when `fstat` reports a positive size, and uses
    `vkGetMemoryFdPropertiesKHR` for `DMA_BUF` only — never `OPAQUE_FD`)
  - Handles `VKSHARE_HANDLE_DMA_BUF` and `VKSHARE_HANDLE_OPAQUE_FD`
  - Destroy with `vkshare_buffer_destroy`
- **Shareable 2D images** —
  - `vkshare_export_image`: create an exportable image and return its `VkImage`,
    `VkDeviceMemory`, layout metadata (`row_pitch`, `offset`, `size`), and fd
  - `vkshare_import_image`: import an fd into an app device (duplicates the fd with
    `FD_CLOEXEC` internally; when `fstat` reports a positive fd size, it rejects an fd
    that is too small for the requested layout — catching mismatched size/format metadata)
  - Handles `VKSHARE_HANDLE_DMA_BUF` and `VKSHARE_HANDLE_OPAQUE_FD`
  - Tiling: `VK_IMAGE_TILING_LINEAR`, `VK_IMAGE_TILING_OPTIMAL`, and
    `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT` (including automatic modifier selection on
    export)
- **External semaphores** —
  - `OPAQUE_FD`: `vkshare_export_semaphore` / `vkshare_import_semaphore` (binary and timeline;
    permanent import, requires `fd >= 0`).
  - `SYNC_FD` (one-shot Linux `sync_file`): `vkshare_create_semaphore` +
    `vkshare_export_sync_fd` (after `vkQueueSubmit`) and `vkshare_import_semaphore` /
    `vkshare_import_sync_fd` (binary only, `VK_SEMAPHORE_IMPORT_TEMPORARY_BIT`, accepts
    `fd == -1` for already-signaled per Vulkan spec, compatible with `poll()`).
  - `vkshare_create_semaphore` is also valid for `OPAQUE_FD` when you want creation separated
    from fd export.
- **Loud errors** — functions return `VkResult`; `vkshare_last_error()` gives an actionable
  message on the calling thread.

## Handle types: `OPAQUE_FD` vs. `DMA_BUF` (and `SYNC_FD`)

Choosing the right Linux handle type depends on whether you are crossing APIs on the **same
GPU/driver** or crossing **different drivers and kernel subsystems**:

- **`OPAQUE_FD`** (CUDA, ROCm/HIP, `GL_EXT_memory_object_fd`, timeline & binary semaphores)
  is **same-GPU, same-driver cross-API zero-copy** — both sides must match the exact 16-byte
  `deviceUUID` (for example, Vulkan + CUDA on the same NVIDIA GPU, Vulkan + ROCm on the same
  AMD GPU, or Vulkan + OpenGL on the same Mesa/NVIDIA driver).
- **`DMA_BUF`** is what crosses **different drivers / subsystems** (Vulkan → Wayland, GBM,
  PipeWire, Intel Level Zero, or cross-GPU PRIME where supported).
- **`SYNC_FD`** (`VKSHARE_HANDLE_SYNC_FD`) — optional `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT`
  binary one-shot Linux `sync_file` fences for explicit Linux compositor, PipeWire, and Intel
  Level Zero sync (export after `vkQueueSubmit`, `poll()`-compatible, `fd == -1` means already
  signaled, temporary import via `VK_SEMAPHORE_IMPORT_TEMPORARY_BIT`).

### Cross-vendor bridge adapters

`libvkshare` itself stays pure C11 Vulkan (zero vendor SDK dependencies). Optional, CMake-gated
adapters live under [`examples/`](examples/); see [`docs/vendors.md`](docs/vendors.md) for the
full FD-ownership, UUID-matching, and synchronization guide:

| Target runtime | Example / scaffold | Handle & sync | Status |
| --- | --- | --- | --- |
| **Vulkan ↔ Vulkan** | [`tests/test_vkshare.c`](tests/test_vkshare.c) | `OPAQUE_FD` + `DMA_BUF`, binary/timeline `OPAQUE_FD`, binary `SYNC_FD` | Verified (RADV, NVIDIA, Lavapipe) |
| **NVIDIA CUDA** *(+ PyTorch CUDA)* | [`examples/vkshare_cuda_demo.c`](examples/vkshare_cuda_demo.c) | `OPAQUE_FD` buffer + timeline `OPAQUE_FD` | Verified (RTX 4060 / 5090 + VVL) |
| **OpenGL / EGL** | [`examples/vkshare_gl_demo.c`](examples/vkshare_gl_demo.c) | `OPAQUE_FD` buffer + 2 binary `OPAQUE_FD` semaphores | Verified (RADV + RTX 4060 + VVL) |
| **GBM / Wayland** | [`examples/vkshare_gbm_demo.c`](examples/vkshare_gbm_demo.c), [`examples/vkshare_wayland_demo.c`](examples/vkshare_wayland_demo.c) | `DMA_BUF` + DRM format modifier | Verified (RADV GBM+Wayland; NVIDIA GBM) |
| **AMD ROCm / HIP** *(+ PyTorch ROCm)* | [`examples/vkshare_hip_demo.c`](examples/vkshare_hip_demo.c) | `OPAQUE_FD` buffer + timeline `OPAQUE_FD` | Scaffold (SDK-gated; untested without ROCm) |
| **Intel Level Zero / SYCL** | [`examples/vkshare_l0_demo.c`](examples/vkshare_l0_demo.c) | `DMA_BUF` buffer (host fence today; `SYNC_FD` available in `libvkshare`) | Scaffold (SDK-gated; untested without L0) |

## Requirements

- Linux (uses POSIX file descriptors)
- Vulkan 1.2+ loader and headers; C11 compiler; CMake 3.20+ (build only)
- The caller must enable the relevant extensions on its `VkDevice` before creating it:
  - `VK_KHR_external_memory_fd` (required for external-memory images)
  - `VK_KHR_external_semaphore_fd` (required for external semaphores)
  - `VK_EXT_external_memory_dma_buf` (required for `VKSHARE_HANDLE_DMA_BUF`)
  - `VK_EXT_image_drm_format_modifier` (required for DRM format modifier tiling; on
    RADV this is required for DMA-BUF images)
- The caller must enable the `timelineSemaphore` Vulkan 1.2 feature to use timeline
  semaphores.

## Build and test

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

If only `libvulkan.so.1` is installed (no `libvulkan.so` development symlink), point CMake
at the loader explicitly:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1
```

### Test ladder

`ctest` builds and runs the full ladder (each test degrades gracefully when a driver or
host lacks a capability; set `VKSHARE_REQUIRE_INTEROP=1` to make missing interop fail):

1. **Single-process roundtrip** (`vkshare_test`): two logical `VkDevice`s on one physical
   device; exports/imports DMA-BUF DRM-modifier images, copies a pattern, verifies exact
   contents, checks `FD_CLOEXEC` on exported fds and rejects multi-plane modifiers.
2. **Real cross-process IPC** (`vkshare_test --ipc` and `vkshare_test --ipc-buffer`): forks and
   `exec`s a separate consumer process; passes the image/buffer fd (and external semaphore fd
   when supported) over a `SOCK_SEQPACKET` Unix socket with `SCM_RIGHTS` (received with
   `MSG_CMSG_CLOEXEC`); both processes close their received/exported fds right after import/send;
   the consumer verifies the pattern. Exercises metadata/stride transfer and catches hidden
   same-process assumptions.
3. **Semaphore ping-pong + Synchronization Validation**: four GPU passes alternating
   producer/consumer without `vkDeviceWaitIdle` for both images and buffers, verifying every
   intermediate readback. Binary semaphore roundtrips run in `vkshare_test`; timeline semaphores
   run in a separate `vkshare_test --timeline` process (avoiding fd-number-reuse false positives
   in older validation layers when binary and timeline fds share numbers). `SYNC_FD` one-shot
   `sync_file` tests run in a separate `vkshare_test --sync-fd` process (`FD_CLOEXEC`, `poll()`
   readiness, `fd == -1` already-signaled import, reusable semaphore multi-pass, pipelined
   4-pass image/buffer ping-pong, and 100-cycle fd-leak check). Run with
   `VKSHARE_VALIDATION=1` to enable Khronos Synchronization Validation plus a debug
   messenger that fails the test on any validation error.
4. **FD leak & error stress** (`vkshare_test`): 1,000 export/import/destroy cycles each for
   images and buffers with an open-fd count assertion before/after, plus closed image/buffer/semaphore
   fd, mismatched image size/format, oversized buffer import, and invalid-argument rejection (all
   required to fail with a non-empty `vkshare_last_error()`).
5. **Real GBM consumer** (`vkshare_gbm_demo`): when built with `libgbm` and a DRM render
   node is present, allocates a headless GBM BO, imports its DMA-BUF fd through vkshare
   into Vulkan, writes/reads a pattern, and verifies exact contents and stride metadata.
6. **Real Wayland/GBM presentation** (`vkshare_wayland_demo`): connects to the running
   Wayland compositor, negotiates a format/modifier supported by the compositor, GBM, and
   Vulkan via `zwp_linux_dmabuf_v1` v3, allocates a GBM BO, imports it through vkshare,
   renders a pattern with Vulkan, and presents it on an xdg-shell window via `wl_buffer`.
   Skips cleanly when no Wayland display or render node is available
   (`VKSHARE_REQUIRE_WAYLAND=1` fails instead); `VKSHARE_WAYLAND_MS` controls display
   duration (CTest uses 300 ms).
7. **Real Vulkan ↔ CUDA zero-copy interop** (`vkshare_cuda_demo`): built automatically
   when `cuda.h` and `libcuda` are present. Matches the exact GPU by UUID, exports a
   64 KiB `VkBuffer` and timeline `VkSemaphore` (`OPAQUE_FD`) via `vkshare`, imports both
   zero-copy via `cuImportExternalMemory` / `cuImportExternalSemaphore`, and verifies a
   bidirectional GPU-synchronized roundtrip (Vulkan → CUDA via `timeline=1`, then
   CUDA → Vulkan via `timeline=2`) bit-for-bit.
8. **Real Vulkan ↔ OpenGL/EGL zero-copy interop** (`vkshare_gl_demo`): built automatically
   when `libEGL.so.1` and `libGL.so.1` are present (minimal ABI header
   [`examples/egl_gl_abi.h`](examples/egl_gl_abi.h), no GL/EGL dev headers needed). Uses a
   headless `EGL_PLATFORM_SURFACELESS_MESA` OpenGL 4.5 context, matches the 16-byte
   `GL_DEVICE_UUID_EXT`, imports a 64 KiB `OPAQUE_FD` `VkBuffer` plus two binary `OPAQUE_FD`
   semaphores, and verifies bidirectional transfers bit-for-bit. Skips cleanly when headless
   EGL, extensions, or a matching GPU UUID are unavailable (`VKSHARE_REQUIRE_GL=1` fails
   instead).

Optional SDK-gated scaffolds (`vkshare_hip_demo` for AMD ROCm/HIP and `vkshare_l0_demo` for
Intel Level Zero) build automatically when their headers and loader libraries are installed.

Run the ladder with Khronos Validation Layers and/or Mesa Lavapipe:

```bash
# Native GPU + validation layers + synchronization validation
VKSHARE_VALIDATION=1 \
VK_ADD_LAYER_PATH=/usr/share/vulkan/explicit_layer.d \
ctest --test-dir build --output-on-failure

# Direct IPC run
VKSHARE_VALIDATION=1 VK_ADD_LAYER_PATH=/usr/share/vulkan/explicit_layer.d \
./build/vkshare_test --ipc

# Force Mesa Lavapipe and fail if no shareable image path works
LVP=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -n 1)
VK_DRIVER_FILES="$LVP" VK_ICD_FILENAMES="$LVP" \
VKSHARE_REQUIRE_INTEROP=1 \
ctest --test-dir build --output-on-failure
```

### AddressSanitizer / LeakSanitizer

```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DVKSHARE_SANITIZE=ON
cmake --build build-asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=tests/lsan.supp \
./build-asan/vkshare_test
```

`tests/lsan.supp` suppresses only one-time third-party runtime/driver initialization
allocations (for example the libstdc++ emergency exception pool); vkshare allocations are
not suppressed. `VKSHARE_SANITIZE=ON` adds ASan + UBSan to library and test targets.

### GBM and Wayland demos

`vkshare_gbm_demo` is built automatically when `libgbm` (`libgbm.so.1`) is found. It uses
`/dev/dri/renderD128` (or `$VKSHARE_DRM_RENDER_NODE`) and allocates a GBM BO with the
DMA-BUF modifier returned by `vkshare_find_drm_modifier`; on systems without a DRM render
node it prints `[skip]` and exits 0 (set `VKSHARE_REQUIRE_GBM=1` to fail instead).

`vkshare_wayland_demo` is built when libgbm and `wayland-client` headers/library are
available (the generated `xdg-shell` and `linux-dmabuf-unstable-v1` bindings live in
[`examples/wayland_protocols/`](examples/wayland_protocols/)). It is a real Wayland
client: GBM allocates the buffer, vkshare imports it into Vulkan, Vulkan renders into it,
and the same buffer is presented as a `wl_buffer` through `zwp_linux_dmabuf_v1` + xdg-shell.
Run it manually with:

```bash
VKSHARE_WAYLAND_MS=1500 ./build/vkshare_wayland_demo
```

On a headless host or CI runner with no Wayland display it prints `[skip]` and exits 0
(set `VKSHARE_REQUIRE_WAYLAND=1` to fail instead).

### Verified cross-vendor matrix

| Stack | Image + Buffer + IPC + Timeline | GBM | Wayland | CUDA Interop | OpenGL/EGL Interop | OBS (`obs-vkshare`) | VVL + SyncVal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **AMD RADV** (Steam Deck, Mesa 26.2) | Pass (`DMA_BUF` + `OPAQUE_FD`, tiled `0x200000008401b03`) | Pass | Pass | N/A | **Pass** (2 binary `OPAQUE_FD` sems) | Pass (OBS 33.0.3 explicit DRM syncobj) | Pass + ASan/UBSan/LSan |
| **NVIDIA** (RTX 4060 `580.178.04`, RTX 5090 `620.73`) | Pass (`DMA_BUF` + `OPAQUE_FD`, tiled `0x300000000606015`) | Pass | Headless | **Pass** (`CUdeviceptr` + timeline=1/2) | **Pass** (RTX 4060, 2 binary `OPAQUE_FD` sems) | — | Pass |
| **Mesa Lavapipe** (Ubuntu 24.04 CI) | Pass | Skip (no DRM node) | Headless | N/A | Skip (UUID mismatch) | — | Pass + ASan/UBSan/LSan |

### NVIDIA / second-vendor check

On an NVIDIA machine (RTX 5090 or GB10/DGX Spark), configure normally and run:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
VKSHARE_VALIDATION=1 VKSHARE_REQUIRE_INTEROP=1 \
LSAN_OPTIONS=suppressions=tests/lsan.supp \
ctest --test-dir build --output-on-failure
```

NVIDIA often exposes different DRM-format-modifier/`row_pitch`/memory-type behavior than
RADV; the IPC/ping-pong/stress tests print detected caps and fail loudly if a requested
interop path is missing with `VKSHARE_REQUIRE_INTEROP=1`.

## Usage sketch

```c
#include <vkshare.h>

vkshare_device_t *share = NULL;
vkshare_caps_t caps;
if (vkshare_device_create(instance, physical_device, device, &share) != VK_SUCCESS) {
    fprintf(stderr, "vkshare: %s\n", vkshare_last_error());
    return 1;
}
vkshare_device_caps(share, &caps);

vkshare_image_info_t info = {
    .width = 64,
    .height = 64,
    .format = VK_FORMAT_R8G8B8A8_UNORM,
    .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_SAMPLED_BIT,
    /* RADV requires DRM format modifier tiling for DMA-BUF images. */
    .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
    .drm_modifier = VKSHARE_DRM_MODIFIER_AUTO,
    .handle_type = VKSHARE_HANDLE_DMA_BUF,
    .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
};

vkshare_image_t exported;
int fd = -1;
if (vkshare_export_image(share, &info, &exported, &fd) != VK_SUCCESS) {
    fprintf(stderr, "export failed: %s\n", vkshare_last_error());
    return 1;
}

/* Send exported.drm_modifier, exported.row_pitch, fd, width, height, format to peer. */
vkshare_image_info_t peer_info = info;
peer_info.drm_modifier = exported.drm_modifier; /* peer passes exported.drm_modifier */
vkshare_image_t imported;
if (vkshare_import_image(peer_share, &peer_info, fd, &imported) != VK_SUCCESS) {
    fprintf(stderr, "import failed: %s\n", vkshare_last_error());
    return 1;
}
/* close(fd) after import returns; vkshare keeps its own duplicate. */

/* App submits transfers/compute and records layout transitions on its own queues. */

vkshare_image_destroy(peer_share, &imported);
vkshare_image_destroy(share, &exported);
vkshare_device_destroy(share);
```

### Shareable buffers

```c
vkshare_buffer_info_t buf_info = {
    .size = 65536,
    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    .handle_type = VKSHARE_HANDLE_OPAQUE_FD, /* or VKSHARE_HANDLE_DMA_BUF */
    .memory_type_index = VKSHARE_INVALID_MEMORY_TYPE,
};

vkshare_buffer_t exported_buf;
int buf_fd = -1;
if (vkshare_export_buffer(share, &buf_info, &exported_buf, &buf_fd) != VK_SUCCESS) {
    fprintf(stderr, "buffer export failed: %s\n", vkshare_last_error());
    return 1;
}

vkshare_buffer_t imported_buf;
if (vkshare_import_buffer(peer_share, &buf_info, buf_fd, &imported_buf) != VK_SUCCESS) {
    close(buf_fd);
    fprintf(stderr, "buffer import failed: %s\n", vkshare_last_error());
    return 1;
}
close(buf_fd); /* vkshare keeps its own FD_CLOEXEC duplicate. */

vkshare_buffer_destroy(peer_share, &imported_buf);
vkshare_buffer_destroy(share, &exported_buf);
```

### External semaphore handshake

```c
vkshare_semaphore_info_t sem_info = {
    .handle_type = VKSHARE_HANDLE_OPAQUE_FD,
    .timeline = VK_FALSE,
};

vkshare_semaphore_t producer_sem;
int sem_fd = -1;
vkshare_export_semaphore(producer_share, &sem_info, &producer_sem, &sem_fd);

vkshare_semaphore_t consumer_sem;
vkshare_import_semaphore(consumer_share, &sem_info, sem_fd, &consumer_sem);
close(sem_fd); /* or let vkImportSemaphoreFdKHR consume it if using Vulkan directly */

/* Producer submits work with pSignalSemaphores = &producer_sem.semaphore.
 * Consumer submits work with pWaitSemaphores  = &consumer_sem.semaphore. */
```

For timeline semaphores set `.timeline = VK_TRUE` and `.initial_value = 0`. Imported
timeline semaphores observe subsequent signals on the shared timeline; the test signals
value `1` on device A and waits for value `1` on device B.

### One-shot `SYNC_FD` fence handoff

```c
vkshare_semaphore_info_t sync_info = {
    .handle_type = VKSHARE_HANDLE_SYNC_FD,
    .timeline = VK_FALSE,
};

vkshare_semaphore_t producer_sync;
vkshare_create_semaphore(producer_share, &sync_info, &producer_sync);

/* Submit work on producer signaling producer_sync.semaphore, then export sync_file fd. */
int sync_fd = -1;
vkshare_export_sync_fd(producer_share, &producer_sync, &sync_fd);
/* sync_fd == -1 is valid per Vulkan spec (already signaled); otherwise FD_CLOEXEC is set. */

/* Consumer imports temporarily (VK_SEMAPHORE_IMPORT_TEMPORARY_BIT); fd == -1 is allowed. */
vkshare_semaphore_t consumer_sync;
vkshare_import_semaphore(consumer_share, &sync_info, sync_fd, &consumer_sync);
if (sync_fd >= 0) close(sync_fd); /* or poll() it first; vkshare kept a duplicate */

/* To reuse an existing binary semaphore on later passes (after its prior wait completed): */
/* vkshare_import_sync_fd(consumer_share, &consumer_sync, next_sync_fd); */
```

## Driver notes and layout contract

- **RADV / AMD**: `vkGetPhysicalDeviceImageFormatProperties2` reports DMA-BUF images as
  unsupported for plain `LINEAR`/`OPTIMAL` tiling; they work with
  `VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT`. Pass
  `drm_modifier = VKSHARE_DRM_MODIFIER_AUTO` on export (or call
  `vkshare_find_drm_modifier`) and pass the exported `drm_modifier` to the importer.
- **Mesa Lavapipe**: may support DMA-BUF linear images or only `OPAQUE_FD`; the test picks
  whichever is supported and reports capabilities.
- **Single-plane images only (v0.1)**: the API supports single-plane 2D images with
  `mipLevels=1`, `arrayLayers=1`, `samples=1`, exclusive sharing, and
  `initialLayout=VK_IMAGE_LAYOUT_UNDEFINED`. DRM modifiers that require more than one
  memory plane (for example AMD DCC modifiers) are rejected by
  `vkshare_find_drm_modifier` and `vkshare_export_image`/`vkshare_import_image` with a loud
  error rather than silently returning incomplete metadata.
- **Layout and memory visibility are app-owned**: `vkshare` creates/imports resources and
  returns metadata; it does not know which layout your app uses. In the test, producer and
  consumer both use `VK_IMAGE_LAYOUT_GENERAL` and synchronize queue work with a fence or
  an external semaphore. A layout transition from `VK_IMAGE_LAYOUT_UNDEFINED` is allowed
  to discard existing image contents under Vulkan rules; if you need content preserved,
  match the producer's layout/synchronization protocol accordingly.
- **Format mapping is app-owned**: `vkshare` reports `VkFormat` and `drm_modifier`; mapping
  to DRM fourcc/plane metadata for KMS, EGL, or compositors is left to the application.
- **NVIDIA notes**: NVIDIA drivers may return exported fds without `FD_CLOEXEC`; `vkshare`
  sets it explicitly before returning. NVIDIA also pads small DMA-BUF backing sizes (for
  example a 64x64 RGBA8 BO may have a 64 KiB backing fd), so mismatch rejection uses the
  actual fd size rather than assuming `width * height * bytes_per_pixel`.

## Scope and non-goals

`vkshare` deliberately does **not**:

- invent a new interop protocol; it only wraps standard Vulkan extensions
- create or own a `VkDevice`, `VkQueue`, window surface, swapchain, or undo stack
- implement a compositor, Wayland protocol, or app-specific integration (for example, Krita's
  host-buffer plugin lives with its app, not here)
- make a non-Vulkan app Vulkan-capable; it is for apps that already have a Vulkan device
  or add one
- provide DRM syncobj timeline wrappers yet

## License

MIT — see [LICENSE](LICENSE).

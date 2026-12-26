# Cross-vendor bridge guide

`libvkshare` stays pure C11 Vulkan with zero vendor SDK dependencies. Each vendor or
subsystem adapter sits on top as an optional, CMake-gated example under [`examples/`](../examples/).

## Handle types: `OPAQUE_FD` vs. `DMA_BUF` (and `SYNC_FD`)

| Handle type | What it crosses | Requirements & quirks |
| --- | --- | --- |
| **`OPAQUE_FD`** | Same-GPU, same-driver cross-API zero-copy (CUDA, ROCm/HIP, `GL_EXT_memory_object_fd`, binary & timeline semaphores) | Both sides **must** match the exact 16-byte `deviceUUID` (`VkPhysicalDeviceIDProperties.deviceUUID`). Never call `vkGetMemoryFdPropertiesKHR` on `OPAQUE_FD` (forbidden by Vulkan spec). |
| **`DMA_BUF`** | Different drivers and Linux kernel subsystems (Wayland, GBM, PipeWire, Intel Level Zero, cross-GPU PRIME where supported) | Uses `VK_EXT_external_memory_dma_buf`; images on RADV also need `VK_EXT_image_drm_format_modifier`. Always validate plane count (`1` in v0.1) and DRM fourcc/modifier compatibility. |
| **`SYNC_FD`** | Explicit one-shot binary `sync_file` fences across Linux compositors, PipeWire, and Intel Level Zero | Uses `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` via `vkshare_create_semaphore` + `vkshare_export_sync_fd` (after `vkQueueSubmit`) and temporary import (`VK_SEMAPHORE_IMPORT_TEMPORARY_BIT`). Accepts `fd == -1` (already signaled) and supports `poll()`. Binary only; rejected for memory handles. |

## Adapter contract matrix

| Runtime | Example file | Handle type | UUID match | Sync primitive | Import fd ownership |
| --- | --- | --- | --- | --- | --- |
| **Vulkan ↔ Vulkan** | [`tests/test_vkshare.c`](../tests/test_vkshare.c) | `OPAQUE_FD` + `DMA_BUF` | Same physical device | Binary + timeline `OPAQUE_FD`, binary `SYNC_FD` | `vkshare_import_*` duplicates fd (`FD_CLOEXEC`); caller closes original |
| **NVIDIA CUDA** *(+ PyTorch CUDA)* | [`examples/vkshare_cuda_demo.c`](../examples/vkshare_cuda_demo.c) *(verified RTX 4060/5090)* | `OPAQUE_FD` (`allocation_size`, `dedicated_allocation`) | `CUuuid` == `deviceUUID` | Timeline `OPAQUE_FD` (`cuImportExternalSemaphore`) | CUDA takes ownership of fd on success |
| **AMD ROCm / HIP** *(+ PyTorch ROCm)* | [`examples/vkshare_hip_demo.c`](../examples/vkshare_hip_demo.c) *(scaffold)* | `OPAQUE_FD` (`allocation_size`, `dedicated_allocation`) | `hipUUID` == `deviceUUID` | Timeline `OPAQUE_FD` (`hipImportExternalSemaphore`) | HIP takes ownership of fd on success |
| **OpenGL / EGL** | [`examples/vkshare_gl_demo.c`](../examples/vkshare_gl_demo.c) *(verified RADV + RTX 4060)* | `OPAQUE_FD` (`allocation_size`, `dedicated_allocation`) | `GL_DEVICE_UUID_EXT` == `deviceUUID` | Two binary `OPAQUE_FD` semaphores (`GL_EXT_semaphore_fd`) | OpenGL takes ownership of fd on success |
| **Intel Level Zero / SYCL** | [`examples/vkshare_l0_demo.c`](../examples/vkshare_l0_demo.c) *(scaffold)* | `DMA_BUF` (`ze_external_memory_import_fd_t`) | `ze_device_uuid_t` == `deviceUUID` | Host fence in demo (`SYNC_FD` available in `libvkshare`) | Caller closes fd after `zeMemAllocDevice` returns |
| **GBM / Wayland** | [`examples/vkshare_gbm_demo.c`](../examples/vkshare_gbm_demo.c), [`examples/vkshare_wayland_demo.c`](../examples/vkshare_wayland_demo.c) | `DMA_BUF` + DRM modifier | DRM render node | Implicit sync (`SYNC_FD` / DRM syncobj roadmap) | `vkshare_import_image` duplicates fd; caller closes original |

## Key driver pitfalls handled for you

- **`FD_CLOEXEC` enforcement:** NVIDIA drivers may return exported fds without `FD_CLOEXEC`; `vkshare` sets it before returning.
- **Allocation size vs. logical size:** CUDA/HIP/OpenGL import calls expect `shared_buf.allocation_size` (which may be padded, e.g., 64 KiB on NVIDIA), while mapping/buffer storage uses `shared_buf.size`.
- **Dedicated allocations:** Pass `shared_buf.dedicated_allocation` through to `CUDA_EXTERNAL_MEMORY_DEDICATED`, `hipExternalMemoryDedicated`, or `GL_DEDICATED_MEMORY_OBJECT_EXT`.
- **Exact fd ownership:** Keep track of whether the consumer duplicates (`vkshare_import_*`, Level Zero) or consumes (`cuImportExternal*`, `hipImportExternal*`, `glImport*FdEXT`) the fd — never double-close.

## Downstream consumers

- **[`pahoehoe`](https://github.com/billyblackburn/pahoehoe):** Vendors `vkshare` statically into `libpahoe.so` to power `kDLVulkan = 7` DLPack capsules and `export_external_buffer` / `export_semaphore` primitives while keeping `numpy` as the only required Python dependency.
- **`obs-vkshare`:** Zero-copy Vulkan → OBS Studio source plugin using `DMA_BUF` images and explicit sync.

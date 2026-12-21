Generated Wayland protocol bindings used by `examples/vkshare_wayland_demo.c`.

Generated with `wayland-scanner 1.25.0` from the Wayland protocol XML files
(`xdg-shell` and `linux-dmabuf-unstable-v1`, MIT licensed):

```bash
wayland-scanner client-header xdg-shell.xml xdg-shell-client-protocol.h
wayland-scanner private-code  xdg-shell.xml xdg-shell-protocol.c
wayland-scanner client-header linux-dmabuf-unstable-v1.xml \
  linux-dmabuf-unstable-v1-client-protocol.h
wayland-scanner private-code  linux-dmabuf-unstable-v1.xml \
  linux-dmabuf-unstable-v1-protocol.c
```

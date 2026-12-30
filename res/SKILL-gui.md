# GUI skill: display and sound
The devcontainer exposes the host's Wayland and PulseAudio sockets, so the app runs from inside it on the user's screen. Setting up such a project or touching its `.devcontainer/`: merge this in and keep the mounts already there.

`devcontainer.json`:

```json
"containerEnv": {
  "XDG_RUNTIME_DIR": "/run/user/1000",
  "WAYLAND_DISPLAY": "${localEnv:WAYLAND_DISPLAY}",
  "GDK_BACKEND": "wayland"
},
"mounts": [
  "source=${localEnv:XDG_RUNTIME_DIR}/${localEnv:WAYLAND_DISPLAY},target=/run/user/1000/${localEnv:WAYLAND_DISPLAY},type=bind",
  "source=${localEnv:XDG_RUNTIME_DIR}/pulse,target=/run/user/1000/pulse,type=bind"
]
```

`.devcontainer/Dockerfile`, as root, after the `dev` user (UID 1000) exists: `RUN install -d -m 700 -o 1000 -g 1000 /run/user/1000`

- A Qt app needs `QT_QPA_PLATFORM=wayland` instead of `GDK_BACKEND`.
- These apply after a rebuild; say so. A missing host socket stops the container from starting.
- Tests and the `snapshot` recipe stay headless, or windows open on the user's screen: `env -u WAYLAND_DISPLAY GDK_BACKEND=x11 GSK_RENDERER=cairo xvfb-run -a <cmd>` in the recipe (Qt: `QT_QPA_PLATFORM=xcb`). No GPU is exposed, so GTK 4 also needs `GSK_RENDERER=cairo` when the app runs.


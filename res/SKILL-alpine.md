# Alpine
{{cmd:. /etc/os-release && echo "$PRETTY_NAME, VERSION_ID=$VERSION_ID"}}, apk. You are `dev`; `sudo` needs no password.
- Install: `sudo apk update && sudo apk add <pkg>`. Is it packaged: `apk search -e <pkg>`. Never grep for `<pkg> `: names come as `<name>-<version>`.
- libc is musl, with gcompat: most prebuilt glibc binaries run. One that does not: the Alpine package, or a static or musl build.
- `grep` is BusyBox: short options only, no `--include` or `--exclude-dir`.
- Vendor repo, only in `.devcontainer/Dockerfile`, for the next rebuild: key into `/etc/apk/keys/`, URL as a line in `/etc/apk/repositories`.
- Edge, last choice, only when `apk search -e` shows that stable is too old: `sudo apk add --repository=https://dl-cdn.alpinelinux.org/alpine/edge/community/ <pkg>`.

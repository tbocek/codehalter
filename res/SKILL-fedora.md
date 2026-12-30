# Fedora
{{cmd:. /etc/os-release && echo "$PRETTY_NAME, VERSION_ID=$VERSION_ID"}}, dnf. You are `dev`; `sudo` needs no password.
- Install: `sudo dnf install -y <pkg>`. A missing header is in `<pkg>-devel`; `dnf provides '*/gopls'` names the package that owns a file.
- Vendor repo: `sudo dnf config-manager --add-repo <url>`, or in the Dockerfile its `.repo` file into `/etc/yum.repos.d/`.
- Community repo, last choice: `sudo dnf copr enable -y <owner>/<repo>`; its packages do not show up: `sudo dnf clean all`.

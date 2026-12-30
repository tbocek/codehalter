# Ubuntu
{{cmd:. /etc/os-release && echo "$PRETTY_NAME, VERSION_ID=$VERSION_ID, codename=$UBUNTU_CODENAME"}}, apt. You are `dev`; `sudo` needs no password.
- Install: `sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y <pkg>`; the variable goes after `sudo`, which strips it otherwise. `apt-cache policy <pkg>` shows the version you would get.
- Vendor repo, only in `.devcontainer/Dockerfile`, for the next rebuild: key into `/etc/apt/keyrings/<name>.asc`, then `deb [signed-by=/etc/apt/keyrings/<name>.asc] <url> <suite> main` into `/etc/apt/sources.list.d/<name>.list`.
- Community repo, last choice: a PPA: `sudo add-apt-repository -y ppa:<owner>/<name>`, then update and install.

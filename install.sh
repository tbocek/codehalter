#!/usr/bin/env bash
set -euo pipefail

REPO="tbocek/codehalter"
BINARY="codehalter"

# Detect OS
OS="$(uname -s)"
case "$OS" in
    Linux*)   OS="linux" ;;
    Darwin*)  OS="darwin" ;;
    *)        echo "Unsupported OS: $OS" >&2; exit 1 ;;
esac

# Detect arch
ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64)    ARCH="amd64" ;;
    aarch64|arm64)   ARCH="arm64" ;;
    *)               echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

# Build asset name
ASSET="${BINARY}-${OS}-${ARCH}"

# Resolve latest release tag
# Capture the API response and HTTP status (no curl -f, which would swallow the
# error body) so a non-200 such as a rate limit shows GitHub's own message to
# the user instead of failing with an empty tag.
api_url="https://api.github.com/repos/${REPO}/releases/latest"
response="$(curl -sSL -w $'\n%{http_code}' "$api_url")" || {
    echo "error: could not reach the GitHub API at ${api_url}" >&2
    exit 1
}
http_code="${response##*$'\n'}"
body="${response%$'\n'*}"
LATEST_TAG="$(printf '%s' "$body" | grep '"tag_name":' | sed -E 's/.*"tag_name": *"?([^"]+)".*/\1/')" || true
if [ "$http_code" != "200" ] || [ -z "$LATEST_TAG" ]; then
    echo "error: could not resolve the latest ${REPO} release (HTTP ${http_code}). GitHub returned:" >&2
    echo "$body" >&2
    exit 1
fi
echo "Latest release: ${LATEST_TAG}"

# Download URL
URL="https://github.com/${REPO}/releases/download/${LATEST_TAG}/${ASSET}"
echo "Downloading ${ASSET} from ${URL} ..."

TMPFILE="$(mktemp)"
trap 'rm -f "$TMPFILE"' EXIT

# -f: without it a 404 page would be installed as the program.
if ! curl -fsSL -o "$TMPFILE" "$URL"; then
    echo "Failed to download ${ASSET}" >&2
    exit 1
fi

chmod +x "$TMPFILE"

# Determine install directory
if [ "$(id -u)" -eq 0 ] || [ -w /usr/local/bin ]; then
    INSTALL_DIR="/usr/local/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
    mkdir -p "$INSTALL_DIR"
fi

cp "$TMPFILE" "${INSTALL_DIR}/${BINARY}"
echo "Installed ${BINARY} to ${INSTALL_DIR}/${BINARY}"

# Ensure the global settings.toml exists: the devcontainer bind-mounts
# ${localEnv:HOME}/.config/codehalter/settings.toml, and a missing bind source
# makes the container fail to start (docker --mount type=bind is strict about its
# source). codehalter treats the empty file as absent. An existing file or symlink,
# even a broken one, is left alone; 0600 because an api_key may be written into it.
GLOBAL_SETTINGS="${HOME}/.config/codehalter/settings.toml"
mkdir -p "${HOME}/.config/codehalter"
if [ ! -e "$GLOBAL_SETTINGS" ] && [ ! -L "$GLOBAL_SETTINGS" ]; then
    (umask 077 && : > "$GLOBAL_SETTINGS")
fi
echo "Ensured ${GLOBAL_SETTINGS} exists"

# Register codehalter as a Zed agent server. Zed keeps its settings at
# ~/.config/zed/settings.json on both Linux and macOS; an existing directory is
# the "Zed is installed" signal. The file is JSONC (// comments, trailing commas),
# which jq cannot read, so the entry goes in as text, right after the brace that
# opens "agent_servers" or else the file, and every other byte stays. It ends in a
# comma, which Zed accepts before a closing brace too. A file laid out in a way
# this does not find its place in is left alone.
ZED_DIR="${HOME}/.config/zed"
ZED_SETTINGS="${ZED_DIR}/settings.json"
ZED_ENTRY='    "Codehalter": {
      "type": "custom",
      "command": "codehalter"
    },'
ZED_BLOCK="  \"agent_servers\": {
${ZED_ENTRY}
  },"
if [ -d "$ZED_DIR" ]; then
    if ! grep -q '[^[:space:]]' "$ZED_SETTINGS" 2>/dev/null; then
        printf '{\n%s\n}\n' "$ZED_BLOCK" > "$ZED_SETTINGS"
        echo "Created ${ZED_SETTINGS} with the Codehalter agent server"
    elif grep -q '"Codehalter"' "$ZED_SETTINGS"; then
        echo "Zed already has the Codehalter agent server configured"
    else
        export ZED_AFTER='^[ \t]*[{]' ZED_TEXT="$ZED_BLOCK"
        if grep -q '"agent_servers"' "$ZED_SETTINGS"; then
            ZED_AFTER='^[ \t]*"agent_servers"[ \t]*:[ \t]*[{]' ZED_TEXT="$ZED_ENTRY"
        fi
        if ZED_NEW="$(awk '
            !done && match($0, ENVIRON["ZED_AFTER"]) {
                print substr($0, 1, RLENGTH) "\n" ENVIRON["ZED_TEXT"]
                $0 = substr($0, RLENGTH + 1)
                done = 1
                if ($0 == "") next
            }
            { print }
            END { exit !done }' "$ZED_SETTINGS")"; then
            # Written over, not moved: the file keeps its inode, permissions and owner.
            printf '%s\n' "$ZED_NEW" > "$ZED_SETTINGS"
            echo "Added the Codehalter agent server to ${ZED_SETTINGS}"
        else
            echo "Could not find the place for it in ${ZED_SETTINGS}. Add this to it yourself:"
            echo "$ZED_BLOCK"
        fi
    fi
fi

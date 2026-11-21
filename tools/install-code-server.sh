#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Install, after `git clone`, a VS Code in the browser (code-server) with the
# Claude Code and canoP studio extensions, on a cluster login node or on a
# Linux or macOS computer:
#
#   tools/install-code-server.sh [--user] [--port PORT] [--no-studio-env] [--no-start]
#
# By default everything goes in the clone, in .local/ (ignored by git):
#   .local/code-server/   code-server, its config.yaml (random password,
#                         readable by you only), data and extensions
#   .local/canop-studio/  Python environment, settings and secrets of the studio
# Deleting .local/ uninstalls it. --user installs for your account instead,
# shared by all clones: code-server in $WORKDIR/.code-server (or
# ~/.local/share/code-server-install), ~/.config/code-server/config.yaml.
#
# Then: Claude Code (Open VSX) and canoP studio (tools/vscode) extensions, the
# Python environment of the studio (a few minutes; --no-studio-env to skip
# it), and code-server is started in the background (tools/start-code-server.sh;
# --no-start to skip it). Running it again is safe: what is there is kept.
set -euo pipefail

CODE_SERVER_VERSION="${CODE_SERVER_VERSION:-4.145.0}"
port=""
studio_env=1
start=1
mode=local
while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) mode=user; shift ;;
    --port) port="$2"; shift 2 ;;
    --port=*) port="${1#--port=}"; shift ;;
    --no-studio-env) studio_env=0; shift ;;
    --no-start) start=0; shift ;;
    -h|--help) sed -n '6,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install-code-server: unknown option $1" >&2; exit 2 ;;
  esac
done

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$mode" == local ]]; then
  base="$repo/.local/code-server"
  config="$base/config.yaml"
  bin_dir="$base/bin"
  # its presence switches canoP studio of this clone to .local/canop-studio
  mkdir -p "$repo/.local/canop-studio"
else
  if [[ -n "${WORKDIR:-}" && -d "$WORKDIR" ]]; then
    base="$WORKDIR/.code-server"
  else
    base="$HOME/.local/share/code-server-install"
  fi
  config="${XDG_CONFIG_HOME:-$HOME/.config}/code-server/config.yaml"
  bin_dir="$HOME/.local/bin"
fi
mkdir -p "$base" "$bin_dir" "$(dirname "$config")"
chmod 700 "$(dirname "$config")"
say() { echo "install-code-server: $*"; }
# the code-server installed here with its configuration, also from a terminal
# of another code-server (whose variables would make it act as its child)
CS=(env -u CODE_SERVER_PARENT_PID -u CODE_SERVER_SESSION_SOCKET -u VSCODE_IPC_HOOK_CLI -u VSCODE_PROXY_URI
    "$bin_dir/code-server" --config "$config")
cs() { "${CS[@]}" "$@"; }

port_is_free() {
  python3 - "$1" <<'EOF'
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
EOF
}

# ---------------------------------------------------------------- code-server
if [[ -x "$bin_dir/code-server" ]]; then
  say "code-server already installed: $bin_dir/code-server"
else
  case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=macos ;;
    *) echo "install-code-server: unsupported system $(uname -s)" >&2; exit 1 ;;
  esac
  case "$(uname -m)" in
    x86_64) arch=amd64 ;;
    aarch64|arm64) arch=arm64 ;;
    *) echo "install-code-server: unsupported architecture $(uname -m)" >&2; exit 1 ;;
  esac
  name="code-server-$CODE_SERVER_VERSION-$os-$arch"
  url="https://github.com/coder/code-server/releases/download/v$CODE_SERVER_VERSION/$name.tar.gz"
  say "downloading code-server $CODE_SERVER_VERSION into $base"
  mkdir -p "$base/lib"
  curl -fsSL "$url" | tar -xz -C "$base/lib"
  ln -sfn "$base/lib/$name/bin/code-server" "$bin_dir/code-server"
fi

# --------------------------------------------------------------- configuration
if [[ -f "$config" ]]; then
  say "keeping the existing configuration $config"
else
  if [[ -z "$port" ]]; then
    port=8080
    while ! port_is_free "$port"; do port=$((port + 1)); done
  fi
  password="$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
  (umask 077; cat > "$config" <<EOF
bind-addr: 127.0.0.1:$port
auth: password
password: $password
cert: false
user-data-dir: $base/data
extensions-dir: $base/extensions
EOF
  )
  say "configuration written in $config"
fi
chmod 600 "$config"

# ----------------------------------------------------------------- extensions
if cs --list-extensions 2>/dev/null | grep -qi '^anthropic\.claude-code$'; then
  say "Claude Code extension already installed"
else
  say "installing the Claude Code extension (Open VSX)"
  cs --install-extension anthropic.claude-code
fi
if [[ "$studio_env" == 1 ]]; then
  say "preparing the Python environment of canoP studio (a few minutes, once)"
  "$repo/tools/trame/canop-studio" --setup
fi
vsix="$("$repo/tools/trame/canop-studio" --build-vsix)"
cs --install-extension "$vsix" --force

# ---------------------------------------------------------------------- start
if [[ "$start" == 1 ]]; then
  exec "$repo/tools/start-code-server.sh" $([[ "$mode" == user ]] && echo --user)
fi
say "done; start it with tools/start-code-server.sh$([[ "$mode" == user ]] && echo " --user")"

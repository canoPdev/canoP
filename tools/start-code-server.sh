#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Start in the background the code-server installed by
# tools/install-code-server.sh (in .local/ of this clone, or with --user the
# one of your account), and print its address. It keeps running after the
# terminal or the ssh connection is closed.
#
#   tools/start-code-server.sh [--user]
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != "--user" && -x "$repo/.local/code-server/bin/code-server" ]]; then
  bin="$repo/.local/code-server/bin/code-server"
  config="$repo/.local/code-server/config.yaml"
elif [[ -x "$HOME/.local/bin/code-server" ]]; then
  bin="$HOME/.local/bin/code-server"
  config="${XDG_CONFIG_HOME:-$HOME/.config}/code-server/config.yaml"
else
  echo "start-code-server: code-server not installed, run tools/install-code-server.sh" >&2
  exit 1
fi
port="$(sed -n 's/^bind-addr: *//p' "$config")"
port="${port##*:}"
log="$(dirname "$config")/code-server-$(hostname).log"

listening() {
  python3 - "$1" <<'EOF'
import socket, sys
s = socket.socket()
s.settimeout(1)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
EOF
}

if listening "$port"; then
  echo "start-code-server: port $port already in use (code-server already runs?)"
else
  # own session (setsid, Linux) or immune to hangups (nohup, macOS); without
  # the variables of a code-server this may be started from
  detach=nohup
  command -v setsid >/dev/null 2>&1 && detach=setsid
  (cd "$repo" && exec "$detach" env -u CODE_SERVER_PARENT_PID -u CODE_SERVER_SESSION_SOCKET \
     -u VSCODE_IPC_HOOK_CLI -u VSCODE_PROXY_URI "$bin" --config "$config" "$repo" \
     </dev/null >"$log" 2>&1 &)
  for _ in $(seq 20); do
    listening "$port" && break
    sleep 0.5
  done
  listening "$port" || { echo "start-code-server: code-server did not start, see $log" >&2; exit 1; }
  echo "start-code-server: code-server started (log $log)"
fi

cat <<EOF

  code-server : http://localhost:$port/   (password in $config)
EOF
if [[ -n "${SSH_CONNECTION:-}" ]]; then
  cat <<EOF
  From your computer, open a tunnel to this machine, then the address above:

    ssh -L $port:localhost:$port $(hostname)
EOF
fi
cat <<EOF

  In VS Code: the canoP icon of the left bar starts canoP studio; the Claude
  panel asks you to log in once.
EOF

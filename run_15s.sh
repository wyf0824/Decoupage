#!/usr/bin/env bash
set -Eeuo pipefail
release_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$release_root/run_multishot.sh" 15 "$@"

#!/bin/sh
# Compile the stall-wait model to WebAssembly for a web page.
#
# Usage: examples/stall_wait/build-web.sh OUT_DIR
#
# Writes stall-wait.wasm to OUT_DIR, replacing an earlier copy. Changes nothing
# else. Needs the wasm32-unknown-unknown Rust target.
set -u

TARGET=wasm32-unknown-unknown

say() { printf '%s: %s\n' "${0##*/}" "$1" >&2; }
err() { say "error: $1"; exit 1; }
check_cmd() { command -v "$1" >/dev/null 2>&1; }
need_cmd() { check_cmd "$1" || err "need '$1' (command not found)"; }
ensure() { "$@" || err "command failed: $*"; }

usage() { ensure sed -n '2,/^set -u/s/^# \{0,1\}//p' "$0"; }

main() {
    case "${1:-}" in
        -h | --help) usage; exit 0 ;;
        '') usage >&2; exit 1 ;;
    esac
    need_cmd cargo
    ensure mkdir -p "$1"
    out=$(CDPATH='' cd -- "$1" && pwd) || err "cannot open $1"
    repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd) || err "cannot find the repository"
    ensure cd "$repo"

    # .cargo/config.toml tunes for this machine's CPU, which WebAssembly lacks.
    RUSTFLAGS="-C target-cpu=generic" \
        cargo build --release --target "$TARGET" --example stall_wait_web ||
        err "build failed; is the target installed? rustup target add $TARGET"
    ensure cp "target/$TARGET/release/examples/stall_wait_web.wasm" "$out/stall-wait.wasm"
    say "wrote $out/stall-wait.wasm"
}

main "$@" || exit 1

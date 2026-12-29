#!/bin/sh
# Draw charts of stall times and waits for men and women in Japan and the USA.
#
# Usage: examples/stall_wait/plot.sh OUT_DIR
#
# Runs the stall_wait example, keeps its tables in target/stall_wait_plots, and
# writes stall-stays.svg, stall-mean.svg, and stall-wait.svg to OUT_DIR,
# replacing earlier copies. Changes nothing else.
#
# Environment:
#   VENUE    venue passed to the example (default: mall)
#   STALLS   stalls behind the line (default: 3)
set -u

VENUE="${VENUE:-mall}"
STALLS="${STALLS:-3}"

say() { printf '%s: %s\n' "${0##*/}" "$1" >&2; }
err() { say "error: $1"; exit 1; }
check_cmd() { command -v "$1" >/dev/null 2>&1; }
need_cmd() { check_cmd "$1" || err "need '$1' (command not found)"; }
ensure() { "$@" || err "command failed: $*"; }

usage() { ensure sed -n '2,/^set -u/s/^# \{0,1\}//p' "$0"; }

# Write one table for one group: write_table SEX REGION TABLE
write_table() {
    "$repo/target/release/examples/stall_wait" --sex "$1" --region "$2" \
        --venue "$VENUE" --stalls "$STALLS" --tsv "$3" \
        >"$data/$1-$2-$3.tsv" || err "no $3 table for $1 in $2"
}

main() {
    case "${1:-}" in
        -h | --help) usage; exit 0 ;;
        '') usage >&2; exit 1 ;;
    esac
    need_cmd cargo
    need_cmd gnuplot
    ensure mkdir -p "$1"
    out=$(CDPATH='' cd -- "$1" && pwd) || err "cannot open $1"
    repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd) || err "cannot find the repository"
    data="$repo/target/stall_wait_plots"
    ensure mkdir -p "$data"
    ensure cd "$repo"
    ensure cargo build --release --features parallel --example stall_wait

    for sex in women men; do
        for region in japan north-america; do
            for table in stays mean wait; do
                write_table "$sex" "$region" "$table"
            done
        done
    done

    ensure gnuplot \
        -e "DATA='$data'; OUT='$out'; VENUE='$VENUE'; STALLS='$STALLS'" \
        examples/stall_wait/plot.gp
    say "wrote stall-stays.svg, stall-mean.svg, and stall-wait.svg to $out"
}

main "$@" || exit 1

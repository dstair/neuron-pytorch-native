#!/bin/bash
# boxsg.sh run '<cmd>'        run a command on the SGLang trn2.48xl (ap-south-2, i-0f2fead61957b77b3)
# boxsg.sh put LOCAL REMOTE   copy a file over stdin
HOST=ubuntu@98.130.36.67
SSH=(ssh -F "$HOME/.ssh/config" -i "$HOME/.ssh/trn2-ap-south-2-20261104" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=30)
case "${1:-}" in
  run) shift; "${SSH[@]}" "$HOST" "$@" ;;
  put) shift; cat "$1" | "${SSH[@]}" "$HOST" "cat > $2" ;;
  *) echo "usage: boxsg.sh run '<cmd>' | boxsg.sh put LOCAL REMOTE" >&2; exit 64 ;;
esac

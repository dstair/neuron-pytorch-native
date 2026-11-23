#!/bin/bash
# box3xl.sh run '<cmd>'        run a command on the trn2.3xlarge (ap-southeast-4, i-02661eae21b4e32cb)
# box3xl.sh put LOCAL REMOTE   copy a file over stdin
# No public SSH and no EC2 key pair: SSH goes through the EC2 Instance Connect Endpoint, with an
# agent key appended to ubuntu's authorized_keys (comment "pika3xl-agent").
REGION=ap-southeast-4
IID=i-02661eae21b4e32cb
EICE=eice-0e8d3df8433054783
KEY="${PIKA3XL_KEY:-$HOME/dev/pika-h3-box-backup/keys/pika3xl_ed25519}"
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30
     -o ServerAliveInterval=30
     -o "ProxyCommand=aws ec2-instance-connect open-tunnel --region $REGION --instance-id $IID --instance-connect-endpoint-id $EICE")
HOST=ubuntu@$IID
case "${1:-}" in
  run) shift; "${SSH[@]}" "$HOST" "$@" ;;
  put) shift; cat "$1" | "${SSH[@]}" "$HOST" "cat > $2" ;;
  *) echo "usage: box3xl.sh run '<cmd>' | box3xl.sh put LOCAL REMOTE" >&2; exit 64 ;;
esac

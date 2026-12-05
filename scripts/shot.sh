#!/bin/sh
# usage: scripts/shot.sh name frame [cam "px,py,pz,tx,ty,tz"]
name=$1; frame=$2; cam=$3
if [ -n "$frame" ]; then
curl -s -m 10 -X POST --data-binary "const e=document.getElementById('frame'); e.value=$frame; e.dispatchEvent(new Event('input')); return e.value" http://127.0.0.1:8770/api/debug/eval >/dev/null
sleep 1
fi
curl -s -m 20 "http://127.0.0.1:8770/api/debug/shot?name=$name&cam=$cam"

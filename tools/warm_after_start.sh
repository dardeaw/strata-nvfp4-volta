#!/bin/bash
# Runs as ExecStartPost of strata-qwen4.service: waits until the server answers, then sends two tiny chat requests so the
# first real prompt does not pay the one-time cold-start costs (measured: the first prompt after start read 2K tokens at
# 1,530 tok/s, the same prompt after two warm requests at 2,150 tok/s).  Never fails the unit (ExecStartPost=-...).
PORT=${1:-18200}
MODEL=qwen4-35b-a3b-nvfp4-v100
i=0
while [ $i -lt 170 ]; do
  curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  i=$((i + 1)); sleep 5
done
[ $i -ge 170 ] && exit 0
for w in 1 2; do
  curl -s -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"warm-up $w: say hi\"}],\"max_tokens\":8}" > /dev/null
done
echo "strata warm-up done"
exit 0

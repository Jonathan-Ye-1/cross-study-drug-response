#!/bin/bash
# Download the Xia et al. 2022 processed data from the ANL CANDLE FTP (Pilot1/combo).
cd "$(dirname "$0")/../raw/candle"
fsize() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1" 2>/dev/null || echo 0; }   # macOS / Linux
B=https://ftp.mcs.anl.gov/pub/candle/public/benchmarks/Pilot1/combo
for f in "$@"; do
  want=$(curl -sI "$B/$f" | grep -i content-length | awk '{print $2}' | tr -d '\r')
  [ "$(fsize "$f")" = "$want" ] || curl -sL --retry 3 -o "$f" "$B/$f"
  echo "$f size=$(fsize "$f") expected=$want"
done

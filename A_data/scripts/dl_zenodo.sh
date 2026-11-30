#!/bin/bash
# Download selected files from Zenodo record 21990477 and verify MD5.
cd "$(dirname "$0")/../raw/zenodo"
fsize() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1" 2>/dev/null || echo 0; }   # macOS / Linux
for f in "$@"; do
  size=$(grep "^$f " ../../logs/zenodo_manifest.tsv | awk '{print $2}')
  # resume (-C -) until the file reaches the size listed by Zenodo; large files are often cut off mid-transfer
  for try in 1 2 3 4 5 6 7 8; do
    [ "$(fsize "$f")" = "$size" ] && break
    curl -sL --retry 3 -C - -o "$f" "https://zenodo.org/api/records/21990477/files/$f/content"
  done
  want=$(grep "^$f " ../../logs/zenodo_manifest.tsv | awk '{print $3}' | sed 's/md5://')
  got=$(md5 -q "$f" 2>/dev/null || md5sum "$f" | cut -d" " -f1)   # macOS md5 / Linux md5sum
  echo "$f $( [ "$want" = "$got" ] && echo OK || echo MISMATCH want=$want got=$got )"
done

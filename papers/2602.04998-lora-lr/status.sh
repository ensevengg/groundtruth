#!/bin/bash
# One line per launched cell: last progress / score / error from the Modal logs.
while read -r app m lr s rest; do
  id=${rest##* }
  line=$(timeout 15 .venv/bin/modal app logs -f "$app" --function-call "$id" 2>&1 | grep -oaE '[A-Za-z]*Error.*|[0-9]+/1563 \[[^]]*\]|"accuracy": [0-9.]+' | tail -1 | cut -c1-160)
  echo "$m $lr s$s: $line"
done < <(grep '^repro' logs/modal_spawn.log)

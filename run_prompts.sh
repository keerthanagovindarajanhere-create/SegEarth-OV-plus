#!/bin/bash
mkdir -p work_dirs
for v in v0 v1 v2; do for t in openai rs both; do
  out=work_dirs/tune_${v}_${t}
  [ -f $out/results.txt ] && { echo "skip $v $t"; continue; }
  echo "=== $v $t"; python eval.py --config configs/prompts/cfg_tune_${v}_${t}.py --work-dir $out 2>&1 | tail -40 > $out.log
done; done

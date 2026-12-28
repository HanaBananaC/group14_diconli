#!/usr/bin/env bash
# 第三輪：用最終設定重跑並存機率 → analyze_probs.py 做集成 / NEG 偏移 / 語言拆分
set -e
OUT=${OUT:-runs/round3}
C='--lr 2e-5 --batch_size 32 --max_length 64 --wd 0.01 --warmup 0.1 --sym_infer'
for s in 42 43 44; do
  python dico_train.py --track 1 --model microsoft/deberta-v3-base  $C --epochs 3 --cons_weight 0.3 --seed $s --out_root $OUT
done
for t in 2 3; do for s in 42 43 44; do
  python dico_train.py --track $t --model microsoft/mdeberta-v3-base $C --epochs 5 --seed $s --out_root $OUT
done; done
for s in 42 43 44; do
  python dico_train.py --track 4 --model microsoft/mdeberta-v3-base $C --epochs 4 --seed $s --out_root $OUT
done
for t in 1 2 3 4; do
  python analyze_probs.py --track $t --runs $OUT/t${t}_*_s4[234] --mode sym --out $OUT/analysis/t$t
done

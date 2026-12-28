#!/usr/bin/env python3
"""DiCo-NLI (SemEval-2027 Task 2) fine-tuning script — 組員 D

自足版本：官方 starter_kit 的 src/trainer/ 目前未放上 GitHub，main.py 無法直接執行，
因此這支程式直接讀官方 CSV、訓練、輸出 instance_id,label 預測檔，並呼叫官方 scorer。

兩個改善方向一致性的開關：
  --cons_weight λ  訓練時加入一致性損失：KL( p(A,B) || Rev(p(B,A)) )，雙向對稱
  --sym_infer      推論時把 p(A,B) 與 Rev(p(B,A)) 平均，再取 argmax
                   （只保證三個可反轉標籤之間互為反轉；若預測成 NEGATIVE_OTHER，
                    該對仍算不一致，所以 SoftCons 不一定是 1）
                   不論是否開啟，每個 epoch 都會同時記錄單向（無前綴）與雙向（sym_ 前綴）分數，
                   開關只決定挑最佳 epoch 與輸出 test 預測時用哪一種。
Rev 的定義：EQUIVALENCE↔EQUIVALENCE、FORWARD↔BACKWARD、NEGATIVE_OTHER↔NEGATIVE_OTHER
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoConfig, AutoModelForSequenceClassification,
                          AutoTokenizer, get_linear_schedule_with_warmup)

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
L2I = {l: i for i, l in enumerate(LABELS)}
REV_PERM = [0, 2, 1, 3]  # 反轉後的機率向量 = p[:, REV_PERM]


# ---------------------------------------------------------------- utils
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def track_files(data_dir: Path, split: str, track: int):
    base = data_dir / split / f"dico_nli_{split}_track{track}"
    return Path(f"{base}_participant_labeled.csv"), Path(f"{base}_reference.csv")


class PairDS(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.ids = df["instance_id"].tolist()
        self.a = df["text1"].astype(str).tolist()
        self.b = df["text2"].astype(str).tolist()
        self.y = [L2I[l] for l in df["label"]] if "label" in df else [-1] * len(df)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.a[i], self.b[i], self.y[i]


def make_collate(tok, max_len):
    def enc(a, b):
        return tok(list(a), list(b), truncation=True, max_length=max_len,
                   padding=True, return_tensors="pt")

    def collate(batch):
        ids, a, b, y = zip(*batch)
        return {"ids": list(ids), "fwd": enc(a, b), "rev": enc(b, a),
                "y": torch.tensor(y, dtype=torch.long)}
    return collate


def logits_of(model, enc, device):
    enc = {k: v.to(device) for k, v in enc.items()}
    return model(**enc).logits.float()


def consistency_kl(lf, lr):
    """對稱 KL：p(A,B) 應等於 Rev(p(B,A))。只在模型自身預測上計算，不需要金標。"""
    lp_f = F.log_softmax(lf, -1)
    lp_r = F.log_softmax(lr, -1)[:, REV_PERM]
    return 0.5 * (F.kl_div(lp_f, lp_r, log_target=True, reduction="batchmean")
                  + F.kl_div(lp_r, lp_f, log_target=True, reduction="batchmean"))


@torch.no_grad()
def predict(model, loader, device):
    """回傳 (ids, 單向機率, 雙向平均機率)。一次推論同時得到 baseline 與 sym_infer 結果。"""
    model.eval()
    ids, pf_all, ps_all = [], [], []
    for bt in loader:
        pf = F.softmax(logits_of(model, bt["fwd"], device), -1)
        pr = F.softmax(logits_of(model, bt["rev"], device), -1)[:, REV_PERM]
        ids += bt["ids"]; pf_all.append(pf.cpu()); ps_all.append((0.5 * (pf + pr)).cpu())
    return ids, torch.cat(pf_all).numpy(), torch.cat(ps_all).numpy()


def write_preds(path: Path, ids, probs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["instance_id", "label"])
        for i, p in zip(ids, probs):
            w.writerow([i, LABELS[int(p.argmax())]])


def official_score(repo: Path, gold: Path, pred: Path, out_dir: Path):
    """呼叫官方 evaluation_functions；回傳 weighted_f1 / soft_cons / hard_cons。"""
    r = subprocess.run([sys.executable, "-m", "evaluation_functions", "--gold", str(gold),
                        "--predictions", str(pred), "--output-dir", str(out_dir)],
                       cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        print("[scorer error]", r.stderr.strip()); return {}
    rep = json.loads(r.stdout)
    flat = {}
    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict): walk(v, f"{pre}{k}.")
            elif isinstance(v, (int, float)) and not isinstance(v, bool): flat[f"{pre}{k}"] = v
    walk(rep)
    pick = {}
    for key in ["weighted_f1", "soft_cons", "hard_cons", "macro_f1", "accuracy"]:
        hits = [v for k, v in flat.items() if k.split(".")[-1] == key]
        if hits: pick[key] = round(float(hits[0]), 4)
    return pick


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--model", required=True, help="HF model id 或本機路徑")
    ap.add_argument("--data_dir", default="data/final_data")
    ap.add_argument("--repo_dir", default="SemEval-2027-Task-2-DiCo-NLI", help="官方 repo（scorer 用）")
    ap.add_argument("--test_path", default=None, help="評測期釋出的 participant_unlabeled.csv")
    ap.add_argument("--out_root", default="runs")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=None, help="不給則用模型預設")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cons_weight", type=float, default=0.0, help="一致性損失權重 λ（0 = 關閉）")
    ap.add_argument("--sym_infer", action="store_true", help="推論時雙向平均")
    ap.add_argument("--select_by", default="weighted_f1",
                    choices=["weighted_f1", "hard_cons", "soft_cons"], help="挑最佳 epoch 的指標")
    ap.add_argument("--bf16", action="store_true", help="Ampere 以上 GPU 建議開（mDeBERTa 勿用 fp16）")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--max_train", type=int, default=None, help="除錯用：只取前 N 筆")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir, repo = Path(args.data_dir), Path(args.repo_dir).resolve()
    name = args.run_name or (f"t{args.track}_{Path(args.model).name}_lr{args.lr}_bs{args.batch_size}"
                             f"_ep{args.epochs}_cons{args.cons_weight}{'_sym' if args.sym_infer else ''}"
                             f"_s{args.seed}")
    out = Path(args.out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args) | {"device": device}, open(out / "config.json", "w"), indent=2)

    if args.test_path:
        cols = pd.read_csv(args.test_path, nrows=1).columns
        assert {"instance_id", "text1", "text2"} <= set(cols), \
            "--test_path 需為含 text1/text2 的 participant_unlabeled.csv（不是 submission_template）"
    tr_csv, _ = track_files(data_dir, "train", args.track)
    dv_csv, dv_ref = track_files(data_dir, "dev", args.track)
    tr_df, dv_df = pd.read_csv(tr_csv), pd.read_csv(dv_csv)
    if args.max_train:
        tr_df = tr_df.head(args.max_train); dv_df = dv_df.head(args.max_train)
    print(f"[data] train={len(tr_df)} dev={len(dv_df)} device={device}")

    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model, num_labels=4,
                                     id2label=dict(enumerate(LABELS)), label2id=L2I)
    if args.dropout is not None:
        for k in ["hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout",
                  "dropout", "attention_dropout", "mlp_dropout", "embedding_dropout"]:
            if hasattr(cfg, k): setattr(cfg, k, args.dropout)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, config=cfg, ignore_mismatched_sizes=True).to(device)

    col = make_collate(tok, args.max_length)
    tr_dl = DataLoader(PairDS(tr_df), batch_size=args.batch_size, shuffle=True, collate_fn=col)
    dv_dl = DataLoader(PairDS(dv_df), batch_size=args.batch_size * 2, collate_fn=col)

    no_decay = ["bias", "LayerNorm.weight", "layernorm", "norm.weight"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
         "weight_decay": args.wd},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
         "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = math.ceil(len(tr_dl) / args.grad_accum) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.bf16 and device == "cuda")

    history, best, best_ep = [], -1.0, -1
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = ce_sum = kl_sum = 0.0
        for step, bt in enumerate(tr_dl, 1):
            y = bt["y"].to(device)
            with amp:
                lf = logits_of(model, bt["fwd"], device)
                ce = F.cross_entropy(lf, y)
                loss = ce
                if args.cons_weight > 0:
                    lr_ = logits_of(model, bt["rev"], device)
                    # 反向輸入也用反轉後的金標監督，等於即時資料擴增
                    ce = 0.5 * (ce + F.cross_entropy(lr_, torch.tensor(REV_PERM, device=device)[y]))
                    kl = consistency_kl(lf, lr_)
                    loss = ce + args.cons_weight * kl
                    kl_sum += kl.item()
            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item(); ce_sum += ce.item()
        n = len(tr_dl)

        ids, p_plain, p_sym = predict(model, dv_dl, device)
        # 存機率：給 analyze_probs.py 做 seed 集成、NEG 偏移調整、語言組合拆分
        np.savez_compressed(out / f"dev_probs_ep{ep}.npz", ids=np.array([str(i) for i in ids], dtype=str), plain=p_plain, sym=p_sym)
        y_true = [L2I[l] for l in dv_df["label"]]
        rec = {"epoch": ep, "loss": round(tot / n, 4), "ce": round(ce_sum / n, 4),
               "kl": round(kl_sum / n, 4), "sec": round(time.time() - t0, 1)}
        # 同時評估「單向」與「雙向平均」兩種推論；--sym_infer 決定哪一個是主要結果
        for tag, probs in (("", p_plain), ("sym_", p_sym)):
            pred_path = out / f"dev_pred_{tag}ep{ep}.csv"
            write_preds(pred_path, ids, probs)
            y_hat = probs.argmax(1)
            rec[f"{tag}sk_weighted_f1"] = round(f1_score(y_true, y_hat, average="weighted"), 4)
            if not args.max_train:  # 官方 scorer 需要完整 id 集合
                for k, v in official_score(repo, dv_ref.resolve(), pred_path.resolve(),
                                           out / f"scores_{tag}ep{ep}").items():
                    rec[f"{tag}{k}"] = v
        main_tag = "sym_" if args.sym_infer else ""
        pred_path = out / f"dev_pred_{main_tag}ep{ep}.csv"
        history.append(rec); print("[epoch]", json.dumps(rec, ensure_ascii=False))

        score = rec.get(main_tag + args.select_by, rec[main_tag + "sk_weighted_f1"])
        if score > best:
            best, best_ep = score, ep
            (out / "dev_pred_best.csv").write_bytes(pred_path.read_bytes())
            if args.save_model:
                model.save_pretrained(out / "model"); tok.save_pretrained(out / "model")
            if args.test_path:
                t_df = pd.read_csv(args.test_path)
                t_dl = DataLoader(PairDS(t_df), batch_size=args.batch_size * 2, collate_fn=col)
                tid, tp, ts = predict(model, t_dl, device)
                write_preds(out / "test_predictions.csv", tid, ts if args.sym_infer else tp)
                np.savez_compressed(out / "test_probs_best.npz", ids=np.array([str(i) for i in tid], dtype=str), plain=tp, sym=ts)

    summary = {"run": name, "best_epoch": best_ep, **history[best_ep - 1]}
    json.dump({"history": history, "best": summary}, open(out / "metrics.json", "w"), indent=2)
    print("[best]", json.dumps(summary, ensure_ascii=False))

    # 追加到總表：模型參數紀錄
    log = Path(args.out_root) / "experiments.csv"
    row = vars(args) | summary
    fields = ["run", "track", "model", "lr", "batch_size", "grad_accum", "epochs", "max_length", "wd",
              "warmup", "dropout", "seed", "cons_weight", "sym_infer", "select_by", "best_epoch",
              "weighted_f1", "soft_cons", "hard_cons", "macro_f1", "accuracy",
              "sym_weighted_f1", "sym_soft_cons", "sym_hard_cons", "sym_macro_f1", "sym_accuracy"]
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new: w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()

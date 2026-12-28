#!/usr/bin/env python3
"""Smoke test 用：不連網，從訓練資料建一個極小的隨機初始化 BERT，只用來驗證流程能跑通。
分數沒有意義。用法：python make_tiny_model.py data/final_data tiny_bert"""
import sys
from pathlib import Path

import pandas as pd
from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

data_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(data_dir / "train" / "dico_nli_train_track4_participant_labeled.csv")
txt = out / "corpus.txt"
txt.write_text("\n".join(pd.concat([df.text1, df.text2]).astype(str)))
wp = BertWordPieceTokenizer(lowercase=False)
wp.train([str(txt)], vocab_size=4000, min_frequency=1)
wp.save_model(str(out))
BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=False).save_pretrained(out)
cfg = BertConfig(vocab_size=wp.get_vocab_size(), hidden_size=64, num_hidden_layers=2,
                 num_attention_heads=2, intermediate_size=128, max_position_embeddings=128, num_labels=4)
BertForSequenceClassification(cfg).save_pretrained(out)
txt.unlink()
print("tiny model saved to", out)

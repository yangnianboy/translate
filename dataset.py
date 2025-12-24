"""数据集处理模块 - OPUS-100 en-zh"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple, Optional
from datasets import load_dataset

from config import ModelConfig, TokenizerConfig, TrainConfig


class TranslationDataset(Dataset):
    """翻译数据集"""
    
    def __init__(self, split: str = "train", tokenizer=None, 
                 max_len: int = ModelConfig.max_seq_len, max_samples: Optional[int] = None):
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        print(f"加载 OPUS-100 en-zh ({split})...")
        # 使用 20% 数据
        if split == "validation":
            dataset = load_dataset("opus100", "en-zh", split="test[:10%]")
        elif split == "test":
            dataset = load_dataset("opus100", "en-zh", split="test[10%:20%]")
        else:
            dataset = load_dataset("opus100", "en-zh", split="train[:20%]")
        
        self.src_sentences = []
        self.tgt_sentences = []
        
        for item in dataset:
            en_text = item["translation"]["en"].strip()
            zh_text = item["translation"]["zh"].strip()
            if en_text and zh_text:
                self.src_sentences.append(en_text)
                self.tgt_sentences.append(zh_text)
        
        if max_samples:
            self.src_sentences = self.src_sentences[:max_samples]
            self.tgt_sentences = self.tgt_sentences[:max_samples]
        
        print(f"加载 {len(self.src_sentences)} 条数据")
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx) -> Tuple[List[int], List[int]]:
        src_ids = self.tokenizer.encode_src(self.src_sentences[idx], add_bos=True, add_eos=True)
        tgt_ids = self.tokenizer.encode_tgt(self.tgt_sentences[idx], add_bos=True, add_eos=True)
        return src_ids[:self.max_len], tgt_ids[:self.max_len]


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_batch = [torch.tensor(s, dtype=torch.long) for s in src_batch]
    tgt_batch = [torch.tensor(t, dtype=torch.long) for t in tgt_batch]
    
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=TokenizerConfig.PAD_ID)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=TokenizerConfig.PAD_ID)
    return src_padded, tgt_padded


def create_dataloaders(tokenizer, batch_size: int = TrainConfig.batch_size,
                       max_len: int = ModelConfig.max_seq_len, max_samples: Optional[int] = None):
    """创建数据加载器"""
    train_dataset = TranslationDataset("train", tokenizer, max_len, max_samples)
    val_dataset = TranslationDataset("validation", tokenizer, max_len, max_samples // 10 if max_samples else None)
    test_dataset = TranslationDataset("test", tokenizer, max_len, max_samples // 10 if max_samples else None)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, test_loader


def prepare_tokenizer_data():
    """准备分词器训练数据"""
    os.makedirs("data", exist_ok=True)
    
    print("加载 OPUS-100 en-zh 训练数据 (20%)...")
    dataset = load_dataset("opus100", "en-zh", split="train[:20%]")
    
    en_sentences, zh_sentences = [], []
    for item in dataset:
        en_text = item["translation"]["en"].strip()
        zh_text = item["translation"]["zh"].strip()
        if en_text and zh_text:
            en_sentences.append(en_text)
            zh_sentences.append(zh_text)
    
    with open("data/train.en", "w", encoding="utf-8") as f:
        f.write("\n".join(en_sentences))
    with open("data/train.zh", "w", encoding="utf-8") as f:
        f.write("\n".join(zh_sentences))
    print(f"保存 {len(en_sentences)} 条训练数据")
    
    # 验证集
    val_dataset = load_dataset("opus100", "en-zh", split="test[:10%]")
    val_en, val_zh = [], []
    for item in val_dataset:
        en_text = item["translation"]["en"].strip()
        zh_text = item["translation"]["zh"].strip()
        if en_text and zh_text:
            val_en.append(en_text)
            val_zh.append(zh_text)
    
    with open("data/val.en", "w", encoding="utf-8") as f:
        f.write("\n".join(val_en))
    with open("data/val.zh", "w", encoding="utf-8") as f:
        f.write("\n".join(val_zh))
    print(f"保存 {len(val_en)} 条验证数据")
    
    # 测试集
    test_dataset = load_dataset("opus100", "en-zh", split="test[10%:20%]")
    test_en, test_zh = [], []
    for item in test_dataset:
        en_text = item["translation"]["en"].strip()
        zh_text = item["translation"]["zh"].strip()
        if en_text and zh_text:
            test_en.append(en_text)
            test_zh.append(zh_text)
    
    with open("data/test.en", "w", encoding="utf-8") as f:
        f.write("\n".join(test_en))
    with open("data/test.zh", "w", encoding="utf-8") as f:
        f.write("\n".join(test_zh))
    print(f"保存 {len(test_en)} 条测试数据")


if __name__ == "__main__":
    prepare_tokenizer_data()
    print("\n数据准备完成！下一步: python tokenizer.py")

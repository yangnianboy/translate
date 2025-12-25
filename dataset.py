import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from config import ModelConfig, TokenizerConfig, TrainConfig


class TranslationDataset(Dataset):
    def __init__(self, split="train", tokenizer=None, max_len=ModelConfig.max_seq_len):
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        print(f"Loading OPUS-100 en-zh ({split})...")
        if split == "validation":
            data = load_dataset("opus100", "en-zh", split="test[:50%]")
        elif split == "test":
            data = load_dataset("opus100", "en-zh", split="test[50%:]")
        else:
            data = load_dataset("opus100", "en-zh", split="train[:50%]")
        
        self.pairs = [(d["translation"]["en"].strip(), d["translation"]["zh"].strip()) 
                      for d in data if d["translation"]["en"].strip() and d["translation"]["zh"].strip()]
        print(f"Loaded {len(self.pairs)} samples")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        src_ids = self.tokenizer.encode_src(src, add_bos=True, add_eos=True)[:self.max_len]
        tgt_ids = self.tokenizer.encode_tgt(tgt, add_bos=True, add_eos=True)[:self.max_len]
        return src_ids, tgt_ids


def collate_fn(batch):
    src, tgt = zip(*batch)
    src = pad_sequence([torch.tensor(s) for s in src], batch_first=True, padding_value=TokenizerConfig.PAD_ID)
    tgt = pad_sequence([torch.tensor(t) for t in tgt], batch_first=True, padding_value=TokenizerConfig.PAD_ID)
    return src, tgt


def create_dataloaders(tokenizer, batch_size=TrainConfig.batch_size):
    train = DataLoader(TranslationDataset("train", tokenizer), batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=True)
    val = DataLoader(TranslationDataset("validation", tokenizer), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=True)
    test = DataLoader(TranslationDataset("test", tokenizer), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=True)
    return train, val, test


def prepare_tokenizer_data():
    os.makedirs("data", exist_ok=True)
    print("Loading OPUS-100 for tokenizer training...")
    data = load_dataset("opus100", "en-zh", split="train[:50%]")
    
    en, zh = [], []
    for d in data:
        e, z = d["translation"]["en"].strip(), d["translation"]["zh"].strip()
        if e and z:
            en.append(e)
            zh.append(z)
    
    with open("data/train.en", "w", encoding="utf-8") as f:
        f.write("\n".join(en))
    with open("data/train.zh", "w", encoding="utf-8") as f:
        f.write("\n".join(zh))
    print(f"Saved {len(en)} training pairs")


if __name__ == "__main__":
    prepare_tokenizer_data()

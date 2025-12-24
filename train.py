"""Transformer 训练脚本"""

import os
import sys
import json
import time
import math
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import DEVICE, ModelConfig, TrainConfig, TokenizerConfig, PathConfig
from model import Transformer, count_parameters
from tokenizer import TranslationTokenizer
from dataset import create_dataloaders, prepare_tokenizer_data


class LabelSmoothingLoss(nn.Module):
    """标签平滑损失"""
    
    def __init__(self, vocab_size: int, padding_idx: int, smoothing: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.criterion = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, logits, target):
        batch_size, seq_len, vocab_size = logits.size()
        
        log_probs = torch.log_softmax(logits, dim=-1).reshape(-1, vocab_size)
        target = target.reshape(-1)
        
        smooth_labels = torch.full_like(log_probs, self.smoothing / (vocab_size - 2))
        smooth_labels.scatter_(1, target.unsqueeze(1), self.confidence)
        smooth_labels[target == self.padding_idx] = 0
        
        return self.criterion(log_probs, smooth_labels)


class WarmupScheduler:
    """学习率预热调度"""
    
    def __init__(self, optimizer, d_model: int = ModelConfig.d_model, 
                 warmup_steps: int = TrainConfig.warmup_steps):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step = 0
    
    def step(self):
        self._step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def _get_lr(self):
        step = max(self._step, 1)
        return self.d_model ** (-0.5) * min(step ** (-0.5), step * self.warmup_steps ** (-1.5))
    
    @property
    def current_lr(self):
        return self._get_lr()


class TrainingLogger:
    """训练日志记录与可视化"""
    
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_ppl": [], "val_ppl": [],
            "lr": [], "time": []
        }
    
    def log(self, epoch, train_loss, val_loss, lr, elapsed):
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["train_ppl"].append(math.exp(min(train_loss, 100)))
        self.history["val_ppl"].append(math.exp(min(val_loss, 100)))
        self.history["lr"].append(lr)
        self.history["time"].append(elapsed)
        self.save()
    
    def save(self):
        with open(f"{self.log_dir}/training_log.json", "w") as f:
            json.dump(self.history, f, indent=2)
    
    def plot(self):
        epochs = range(1, len(self.history["train_loss"]) + 1)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss 曲线
        axes[0, 0].plot(epochs, self.history["train_loss"], 'b-', label='Train')
        axes[0, 0].plot(epochs, self.history["val_loss"], 'r-', label='Val')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # PPL 曲线
        axes[0, 1].plot(epochs, self.history["train_ppl"], 'b-', label='Train')
        axes[0, 1].plot(epochs, self.history["val_ppl"], 'r-', label='Val')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Perplexity')
        axes[0, 1].set_title('Training & Validation Perplexity')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 学习率曲线
        axes[1, 0].plot(epochs, self.history["lr"], 'g-')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True)
        
        # 训练时间
        axes[1, 1].bar(epochs, self.history["time"], color='orange')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Time (s)')
        axes[1, 1].set_title('Training Time per Epoch')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{self.log_dir}/training_curves.png", dpi=150)
        plt.close()
        print(f"训练曲线已保存: {self.log_dir}/training_curves.png")


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0
    
    for src, tgt in tqdm(dataloader, desc="Training", leave=False):
        src, tgt = src.to(device), tgt.to(device)
        tgt_input, tgt_output = tgt[:, :-1], tgt[:, 1:]
        
        optimizer.zero_grad()
        logits = model(src, tgt_input)
        loss = criterion(logits, tgt_output)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.clip_grad)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc="Evaluating", leave=False):
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = criterion(logits, tgt[:, 1:])
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def save_checkpoint(model, optimizer, epoch, loss, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch, 'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(), 'loss': loss
    }, path)
    print(f"保存模型: {path}")


def train():
    print("=" * 60)
    print("Transformer 机器翻译训练 - OPUS-100 en-zh")
    print("=" * 60)
    
    # 准备数据
    if not os.path.exists(PathConfig.train_src):
        prepare_tokenizer_data()
    
    if not os.path.exists(PathConfig.src_tokenizer):
        print("错误: 未找到分词器！请先运行: python tokenizer.py")
        sys.exit(1)
    
    tokenizer = TranslationTokenizer(PathConfig.src_tokenizer, PathConfig.tgt_tokenizer)
    train_loader, val_loader, _ = create_dataloaders(tokenizer)
    
    print(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader)}")
    
    # 创建模型
    model = Transformer(tokenizer.src_vocab_size, tokenizer.tgt_vocab_size).to(DEVICE)
    print(f"模型参数: {count_parameters(model):,}, 设备: {DEVICE}")
    
    # 训练组件
    criterion = LabelSmoothingLoss(tokenizer.tgt_vocab_size, TokenizerConfig.PAD_ID, TrainConfig.label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=TrainConfig.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer)
    logger = TrainingLogger()
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(1, TrainConfig.epochs + 1):
        start = time.time()
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, DEVICE)
        val_loss = evaluate(model, val_loader, criterion, DEVICE)
        
        elapsed = time.time() - start
        
        # 记录日志
        logger.log(epoch, train_loss, val_loss, scheduler.current_lr, elapsed)
        
        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} PPL: {math.exp(train_loss):.2f} | "
              f"Val Loss: {val_loss:.4f} PPL: {math.exp(val_loss):.2f} | Time: {elapsed:.1f}s")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, PathConfig.best_model)
        
        if epoch % TrainConfig.save_interval == 0:
            save_checkpoint(model, optimizer, epoch, val_loss, f"{PathConfig.model_dir}epoch_{epoch}.pt")
    
    # 绘制训练曲线
    logger.plot()
    
    print(f"\n训练完成！最佳验证损失: {best_val_loss:.4f}")
    print(f"训练日志: logs/training_log.json")
    print(f"训练曲线: logs/training_curves.png")


if __name__ == "__main__":
    train()

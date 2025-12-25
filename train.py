import os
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
from dataset import create_dataloaders


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits, target):
        logits = logits.reshape(-1, self.vocab_size)
        target = target.reshape(-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        smooth = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 2))
        smooth.scatter_(1, target.unsqueeze(1), self.confidence)
        smooth[target == self.pad_idx] = 0
        return -(smooth * log_probs).sum(dim=-1).mean()


class WarmupScheduler:
    def __init__(self, optimizer, d_model=ModelConfig.d_model, warmup=TrainConfig.warmup_steps):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup = warmup
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(self.step_num ** (-0.5), self.step_num * self.warmup ** (-1.5))
        for g in self.optimizer.param_groups:
            g['lr'] = lr
        return lr


class TrainingVisualizer:
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.history = {"train_loss": [], "val_loss": [], "train_ppl": [], "val_ppl": [], "lr": [], "time": []}
        plt.style.use('dark_background')
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(14, 10))
        self.fig.suptitle('Transformer Training Monitor', fontsize=16, fontweight='bold', color='#00d4ff')
        self._setup_axes()

    def _setup_axes(self):
        colors = {'bg': '#1a1a2e', 'grid': '#333355', 'train': '#00d4ff', 'val': '#ff6b6b', 'lr': '#4ade80'}
        for ax in self.axes.flat:
            ax.set_facecolor(colors['bg'])
            ax.grid(True, alpha=0.3, color=colors['grid'])
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color(colors['grid'])
        self.fig.patch.set_facecolor('#0f0f1a')

    def log(self, epoch, train_loss, val_loss, lr, elapsed):
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["train_ppl"].append(math.exp(min(train_loss, 20)))
        self.history["val_ppl"].append(math.exp(min(val_loss, 20)))
        self.history["lr"].append(lr)
        self.history["time"].append(elapsed)
        self._save()
        self._update_plot()

    def _save(self):
        with open(f"{self.log_dir}/training_log.json", "w") as f:
            json.dump(self.history, f, indent=2)

    def _update_plot(self):
        epochs = range(1, len(self.history["train_loss"]) + 1)
        colors = {'train': '#00d4ff', 'val': '#ff6b6b', 'lr': '#4ade80', 'time': '#fbbf24'}
        
        for ax in self.axes.flat:
            ax.clear()
            ax.set_facecolor('#1a1a2e')
            ax.grid(True, alpha=0.3, color='#333355')

        # Loss
        self.axes[0, 0].plot(epochs, self.history["train_loss"], '-o', color=colors['train'], 
                            label='Train', linewidth=2, markersize=4)
        self.axes[0, 0].plot(epochs, self.history["val_loss"], '-s', color=colors['val'], 
                            label='Val', linewidth=2, markersize=4)
        self.axes[0, 0].fill_between(epochs, self.history["train_loss"], alpha=0.2, color=colors['train'])
        self.axes[0, 0].set_xlabel('Epoch', color='white')
        self.axes[0, 0].set_ylabel('Loss', color='white')
        self.axes[0, 0].set_title('Loss Curve', fontsize=12, fontweight='bold', color='white')
        self.axes[0, 0].legend(loc='upper right', framealpha=0.8)

        # PPL
        self.axes[0, 1].plot(epochs, self.history["train_ppl"], '-o', color=colors['train'], 
                            label='Train', linewidth=2, markersize=4)
        self.axes[0, 1].plot(epochs, self.history["val_ppl"], '-s', color=colors['val'], 
                            label='Val', linewidth=2, markersize=4)
        self.axes[0, 1].set_yscale('log')
        self.axes[0, 1].set_xlabel('Epoch', color='white')
        self.axes[0, 1].set_ylabel('Perplexity (log)', color='white')
        self.axes[0, 1].set_title('Perplexity Curve', fontsize=12, fontweight='bold', color='white')
        self.axes[0, 1].legend(loc='upper right', framealpha=0.8)

        # Learning Rate
        self.axes[1, 0].plot(epochs, self.history["lr"], '-', color=colors['lr'], linewidth=2)
        self.axes[1, 0].fill_between(epochs, self.history["lr"], alpha=0.3, color=colors['lr'])
        self.axes[1, 0].set_xlabel('Epoch', color='white')
        self.axes[1, 0].set_ylabel('Learning Rate', color='white')
        self.axes[1, 0].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold', color='white')
        self.axes[1, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

        # Time
        self.axes[1, 1].bar(epochs, self.history["time"], color=colors['time'], alpha=0.8, edgecolor='white')
        self.axes[1, 1].set_xlabel('Epoch', color='white')
        self.axes[1, 1].set_ylabel('Time (s)', color='white')
        self.axes[1, 1].set_title('Time per Epoch', fontsize=12, fontweight='bold', color='white')
        avg_time = sum(self.history["time"]) / len(self.history["time"])
        self.axes[1, 1].axhline(y=avg_time, color='white', linestyle='--', alpha=0.5, label=f'Avg: {avg_time:.1f}s')
        self.axes[1, 1].legend(loc='upper right', framealpha=0.8)

        plt.tight_layout()
        self.fig.savefig(f"{self.log_dir}/training_curves.png", dpi=150, facecolor='#0f0f1a', edgecolor='none')
        plt.pause(0.1)

    def finalize(self):
        plt.ioff()
        plt.savefig(f"{self.log_dir}/training_curves.png", dpi=200, facecolor='#0f0f1a', edgecolor='none')
        plt.close()


def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss, lr = 0, 0
    pbar = tqdm(loader, desc="Train", leave=False, ncols=100)
    for src, tgt in pbar:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()
        loss = criterion(model(src, tgt[:, :-1]), tgt[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.clip_grad)
        optimizer.step()
        lr = scheduler.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
    return total_loss / len(loader), lr


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    for src, tgt in tqdm(loader, desc="Eval", leave=False, ncols=100):
        src, tgt = src.to(device), tgt.to(device)
        total_loss += criterion(model(src, tgt[:, :-1]), tgt[:, 1:]).item()
    return total_loss / len(loader)


def save_checkpoint(model, optimizer, epoch, loss, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'loss': loss}, path)


def train():
    print("=" * 60)
    print("  Transformer-base | OPUS-100 en-zh")
    print("=" * 60)

    tokenizer = TranslationTokenizer(PathConfig.src_tokenizer, PathConfig.tgt_tokenizer)
    train_loader, val_loader, _ = create_dataloaders(tokenizer)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = Transformer(tokenizer.src_vocab_size, tokenizer.tgt_vocab_size).to(DEVICE)
    print(f"Parameters: {count_parameters(model):,} | Device: {DEVICE}")

    criterion = LabelSmoothingLoss(tokenizer.tgt_vocab_size, TokenizerConfig.PAD_ID, TrainConfig.label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=1e-7, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupScheduler(optimizer)
    visualizer = TrainingVisualizer()

    best_loss = float('inf')
    for epoch in range(1, TrainConfig.epochs + 1):
        start = time.time()
        train_loss, lr = train_epoch(model, train_loader, optimizer, scheduler, criterion, DEVICE)
        val_loss = evaluate(model, val_loader, criterion, DEVICE)
        elapsed = time.time() - start

        visualizer.log(epoch, train_loss, val_loss, lr, elapsed)
        print(f"Epoch {epoch:2d} | Train: {train_loss:.4f} (PPL {math.exp(train_loss):.2f}) | "
              f"Val: {val_loss:.4f} (PPL {math.exp(val_loss):.2f}) | {elapsed:.1f}s")

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, PathConfig.best_model)
            print(f"  -> Best model saved!")

    visualizer.finalize()
    print(f"\nTraining complete! Best val loss: {best_loss:.4f}")


if __name__ == "__main__":
    train()

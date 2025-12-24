# Transformer 机器翻译

基于 PyTorch 的 Transformer 机器翻译模型，使用 OPUS-100 en-zh 数据集（英文→中文）。

## 项目结构

```
├── config.py        # 配置文件
├── model.py         # Transformer 模型
├── tokenizer.py     # SentencePiece 分词器
├── dataset.py       # 数据集处理
├── train.py         # 训练脚本
├── translate.py     # 推理脚本
├── requirements.txt # 依赖
├── logs/            # 训练日志与可视化
│   ├── training_log.json    # 训练指标记录
│   └── training_curves.png  # 训练曲线图
└── README.md
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据
python dataset.py

# 3. 训练分词器
python tokenizer.py

# 4. 训练模型
python train.py

# 5. 翻译
python translate.py
```

## 模型参数

| 参数 | 值 |
|------|-----|
| d_model | 256 |
| n_heads | 8 |
| encoder_layers | 3 |
| decoder_layers | 3 |
| d_ff | 512 |
| vocab_size | 8000 |

## 模型结构

```
源序列 → Embedding → Positional Encoding → Encoder → 
目标序列 → Embedding → Positional Encoding → Decoder → Linear → 输出
```

- **Encoder**: Self-Attention + FFN + LayerNorm
- **Decoder**: Masked Self-Attention + Cross-Attention + FFN + LayerNorm

## 训练可视化

训练完成后自动生成：
- `logs/training_log.json` - 训练指标 (Loss, PPL, LR, Time)
- `logs/training_curves.png` - 训练曲线图

包含 4 个子图：
1. Train/Val Loss 曲线
2. Train/Val Perplexity 曲线
3. 学习率调度曲线
4. 每轮训练时间

## 参考

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

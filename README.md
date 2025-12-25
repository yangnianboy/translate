# Transformer-base EN-ZH Translation

基于 Transformer-base 架构的英中机器翻译模型，使用 OPUS-100 数据集训练。

## 模型配置

| 参数 | 值 |
|------|-----|
| d_model | 512 |
| n_heads | 8 |
| n_layers | 6 |
| d_ff | 2048 |
| vocab_size | 32000 |

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备数据 & 训练分词器
python dataset.py
python tokenizer.py

# 3. 训练模型
python train.py

# 4. 翻译
python translate.py
```

## 项目结构

```
├── config.py      # 配置
├── model.py       # Transformer模型
├── dataset.py     # 数据加载
├── tokenizer.py   # SentencePiece分词
├── train.py       # 训练 + 可视化
└── translate.py   # 推理
```

## 训练可视化

训练过程中自动生成实时可视化图表，保存于 `logs/training_curves.png`。

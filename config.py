"""配置文件"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelConfig:
    d_model = 512
    n_heads = 8
    n_encoder_layers = 4
    n_decoder_layers = 4
    d_ff = 2048
    dropout = 0.2
    max_seq_len = 128


class TrainConfig:
    batch_size = 32
    epochs = 15
    learning_rate = 1e-4
    warmup_steps = 1000
    label_smoothing = 0.1
    clip_grad = 1.0
    save_interval = 5
    log_interval = 100


class TokenizerConfig:
    src_vocab_size = 8000
    tgt_vocab_size = 8000
    
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3


class PathConfig:
    data_dir = "data/"
    train_src = "data/train.en"
    train_tgt = "data/train.zh"
    val_src = "data/val.en"
    val_tgt = "data/val.zh"
    test_src = "data/test.en"
    test_tgt = "data/test.zh"
    
    src_tokenizer = "tokenizer/src.model"
    tgt_tokenizer = "tokenizer/tgt.model"
    
    model_dir = "checkpoints/"
    best_model = "checkpoints/best_model.pt"

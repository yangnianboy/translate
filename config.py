import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelConfig:
    # Transformer-base
    d_model = 512
    n_heads = 8
    n_encoder_layers = 6
    n_decoder_layers = 6
    d_ff = 2048
    dropout = 0.1
    max_seq_len = 128


class TrainConfig:
    batch_size = 32
    epochs = 30
    learning_rate = 1e-4
    warmup_steps = 4000
    label_smoothing = 0.1
    clip_grad = 1.0


class TokenizerConfig:
    src_vocab_size = 32000
    tgt_vocab_size = 32000
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3


class PathConfig:
    train_src = "data/train.en"
    train_tgt = "data/train.zh"
    src_tokenizer = "tokenizer/src.model"
    tgt_tokenizer = "tokenizer/tgt.model"
    best_model = "checkpoints/best_model.pt"

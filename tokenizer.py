"""SentencePiece 分词器"""

import os
import sys
import sentencepiece as spm
from typing import List, Optional
from config import TokenizerConfig, PathConfig


class Tokenizer:
    """SentencePiece 分词器"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.sp = spm.SentencePieceProcessor()
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            self.load(model_path)
    
    def train(self, input_file: str, model_prefix: str, vocab_size: int = 8000,
              model_type: str = "bpe", character_coverage: float = 0.9995):
        os.makedirs(os.path.dirname(model_prefix) if os.path.dirname(model_prefix) else ".", exist_ok=True)
        
        train_args = f"""
            --input={input_file} --model_prefix={model_prefix}
            --vocab_size={vocab_size} --model_type={model_type}
            --character_coverage={character_coverage}
            --pad_id={TokenizerConfig.PAD_ID} --unk_id={TokenizerConfig.UNK_ID}
            --bos_id={TokenizerConfig.BOS_ID} --eos_id={TokenizerConfig.EOS_ID}
            --pad_piece={TokenizerConfig.PAD_TOKEN} --unk_piece={TokenizerConfig.UNK_TOKEN}
            --bos_piece={TokenizerConfig.BOS_TOKEN} --eos_piece={TokenizerConfig.EOS_TOKEN}
        """.replace("\n", " ")
        
        spm.SentencePieceTrainer.Train(train_args)
        self.load(f"{model_prefix}.model")
        print(f"模型保存至: {model_prefix}.model")
    
    def load(self, model_path: str):
        self.sp.Load(model_path)
        self.model_path = model_path
    
    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = self.sp.EncodeAsIds(text)
        if add_bos:
            ids = [TokenizerConfig.BOS_ID] + ids
        if add_eos:
            ids = ids + [TokenizerConfig.EOS_ID]
        return ids
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special_ids = {TokenizerConfig.PAD_ID, TokenizerConfig.UNK_ID,
                          TokenizerConfig.BOS_ID, TokenizerConfig.EOS_ID}
            ids = [i for i in ids if i not in special_ids]
        return self.sp.DecodeIds(ids)
    
    def tokenize(self, text: str) -> List[str]:
        return self.sp.EncodeAsPieces(text)
    
    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()


class TranslationTokenizer:
    """翻译分词器（管理源语言和目标语言）"""
    
    def __init__(self, src_model_path: Optional[str] = None, tgt_model_path: Optional[str] = None):
        self.src_tokenizer = Tokenizer(src_model_path)
        self.tgt_tokenizer = Tokenizer(tgt_model_path)
    
    def train_tokenizers(self, src_file: str, tgt_file: str,
                         src_model_prefix: str, tgt_model_prefix: str,
                         src_vocab_size: int = TokenizerConfig.src_vocab_size,
                         tgt_vocab_size: int = TokenizerConfig.tgt_vocab_size):
        print("训练源语言分词器...")
        self.src_tokenizer.train(src_file, src_model_prefix, vocab_size=src_vocab_size)
        print("\n训练目标语言分词器...")
        self.tgt_tokenizer.train(tgt_file, tgt_model_prefix, vocab_size=tgt_vocab_size)
    
    def encode_src(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        return self.src_tokenizer.encode(text, add_bos, add_eos)
    
    def encode_tgt(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        return self.tgt_tokenizer.encode(text, add_bos, add_eos)
    
    def decode_src(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.src_tokenizer.decode(ids, skip_special_tokens)
    
    def decode_tgt(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tgt_tokenizer.decode(ids, skip_special_tokens)
    
    @property
    def src_vocab_size(self) -> int:
        return self.src_tokenizer.vocab_size
    
    @property
    def tgt_vocab_size(self) -> int:
        return self.tgt_tokenizer.vocab_size


if __name__ == "__main__":
    if not os.path.exists("data/train.en") or not os.path.exists("data/train.zh"):
        print("未找到训练数据！请先运行: python dataset.py")
        sys.exit(1)
    
    tokenizer = TranslationTokenizer()
    tokenizer.train_tokenizers(
        src_file="data/train.en", tgt_file="data/train.zh",
        src_model_prefix="tokenizer/src", tgt_model_prefix="tokenizer/tgt",
        src_vocab_size=TokenizerConfig.src_vocab_size,
        tgt_vocab_size=TokenizerConfig.tgt_vocab_size
    )
    
    # 测试
    test_en = "Hello, how are you?"
    test_zh = "你好，你好吗？"
    print(f"\n英文: {test_en} -> {tokenizer.encode_src(test_en)}")
    print(f"中文: {test_zh} -> {tokenizer.encode_tgt(test_zh)}")
    print(f"\n词表大小: src={tokenizer.src_vocab_size}, tgt={tokenizer.tgt_vocab_size}")
    print("\n分词器训练完成！下一步: python train.py")

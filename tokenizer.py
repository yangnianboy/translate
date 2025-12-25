import os
import sentencepiece as spm
from config import TokenizerConfig


class Tokenizer:
    def __init__(self, model_path=None):
        self.sp = spm.SentencePieceProcessor()
        if model_path and os.path.exists(model_path):
            self.sp.Load(model_path)

    def train(self, input_file, model_prefix, vocab_size=32000):
        os.makedirs(os.path.dirname(model_prefix) or ".", exist_ok=True)
        spm.SentencePieceTrainer.Train(
            f"--input={input_file} --model_prefix={model_prefix} --vocab_size={vocab_size} "
            f"--model_type=bpe --character_coverage=0.9995 "
            f"--pad_id={TokenizerConfig.PAD_ID} --unk_id={TokenizerConfig.UNK_ID} "
            f"--bos_id={TokenizerConfig.BOS_ID} --eos_id={TokenizerConfig.EOS_ID}"
        )
        self.sp.Load(f"{model_prefix}.model")

    def encode(self, text, add_bos=True, add_eos=True):
        ids = self.sp.EncodeAsIds(text)
        if add_bos:
            ids = [TokenizerConfig.BOS_ID] + ids
        if add_eos:
            ids = ids + [TokenizerConfig.EOS_ID]
        return ids

    def decode(self, ids, skip_special=True):
        if skip_special:
            ids = [i for i in ids if i not in {0, 1, 2, 3}]
        return self.sp.DecodeIds(ids)

    @property
    def vocab_size(self):
        return self.sp.GetPieceSize()


class TranslationTokenizer:
    def __init__(self, src_path=None, tgt_path=None):
        self.src = Tokenizer(src_path)
        self.tgt = Tokenizer(tgt_path)

    def train_tokenizers(self, src_file, tgt_file, src_prefix, tgt_prefix):
        print("Training source tokenizer...")
        self.src.train(src_file, src_prefix, TokenizerConfig.src_vocab_size)
        print("Training target tokenizer...")
        self.tgt.train(tgt_file, tgt_prefix, TokenizerConfig.tgt_vocab_size)

    def encode_src(self, text, add_bos=True, add_eos=True):
        return self.src.encode(text, add_bos, add_eos)

    def encode_tgt(self, text, add_bos=True, add_eos=True):
        return self.tgt.encode(text, add_bos, add_eos)

    def decode_src(self, ids):
        return self.src.decode(ids)

    def decode_tgt(self, ids):
        return self.tgt.decode(ids)

    @property
    def src_vocab_size(self):
        return self.src.vocab_size

    @property
    def tgt_vocab_size(self):
        return self.tgt.vocab_size


if __name__ == "__main__":
    if not os.path.exists("data/train.en"):
        print("Run dataset.py first!")
        exit(1)
    
    tokenizer = TranslationTokenizer()
    tokenizer.train_tokenizers("data/train.en", "data/train.zh", "tokenizer/src", "tokenizer/tgt")
    print(f"Vocab: src={tokenizer.src_vocab_size}, tgt={tokenizer.tgt_vocab_size}")

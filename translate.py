import os
import torch
import torch.nn.functional as F
from config import DEVICE, ModelConfig, TokenizerConfig, PathConfig
from model import Transformer
from tokenizer import TranslationTokenizer


@torch.no_grad()
def beam_search(model, src, beam_size=4, max_len=ModelConfig.max_seq_len, device=DEVICE):
    model.eval()
    src = src.to(device)
    enc_out = model.encode(src)
    
    beams = [(0.0, [TokenizerConfig.BOS_ID])]
    completed = []
    
    for _ in range(max_len - 1):
        candidates = []
        for score, seq in beams:
            if seq[-1] == TokenizerConfig.EOS_ID:
                completed.append((score, seq))
                continue
            tgt = torch.tensor([seq], device=device)
            logits = model.decode(tgt, enc_out, src)
            log_probs = F.log_softmax(logits[:, -1], dim=-1)
            top_probs, top_ids = log_probs.topk(beam_size)
            for i in range(beam_size):
                candidates.append((score + top_probs[0, i].item(), seq + [top_ids[0, i].item()]))
        if not candidates:
            break
        beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:beam_size]
        if all(b[1][-1] == TokenizerConfig.EOS_ID for b in beams):
            completed.extend(beams)
            break
    
    completed.extend(beams)
    return max(completed, key=lambda x: x[0] / len(x[1]) ** 0.6)[1]


class Translator:
    def __init__(self, model_path=PathConfig.best_model):
        self.tokenizer = TranslationTokenizer(PathConfig.src_tokenizer, PathConfig.tgt_tokenizer)
        self.model = Transformer(self.tokenizer.src_vocab_size, self.tokenizer.tgt_vocab_size).to(DEVICE)
        ckpt = torch.load(model_path, map_location=DEVICE)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()
        print("Translator ready")

    def translate(self, text, beam_size=4):
        src_ids = self.tokenizer.encode_src(text)
        src = torch.tensor([src_ids])
        out_ids = beam_search(self.model, src, beam_size)
        return self.tokenizer.decode_tgt(out_ids)


def main():
    if not os.path.exists(PathConfig.best_model):
        print(f"Model not found: {PathConfig.best_model}")
        return
    
    translator = Translator()
    
    examples = ["Hello, how are you?", "I love machine learning.", "The weather is nice today."]
    print("\nExamples:")
    for s in examples:
        print(f"  EN: {s}")
        print(f"  ZH: {translator.translate(s)}\n")
    
    print("Interactive mode (type 'q' to quit)")
    while True:
        text = input("\nEN: ").strip()
        if text.lower() in ['q', 'quit', 'exit']:
            break
        if text:
            print(f"ZH: {translator.translate(text)}")


if __name__ == "__main__":
    main()

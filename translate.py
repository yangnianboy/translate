"""翻译推理脚本"""

import os
import torch
import torch.nn.functional as F
from typing import List

from config import DEVICE, ModelConfig, TokenizerConfig, PathConfig
from model import Transformer
from tokenizer import TranslationTokenizer


def greedy_decode(model, src, max_len=ModelConfig.max_seq_len, device=DEVICE):
    """贪婪解码"""
    model.eval()
    with torch.no_grad():
        src = src.to(device)
        enc_output = model.encode(src)
        tgt = torch.tensor([[TokenizerConfig.BOS_ID]], device=device)
        
        for _ in range(max_len - 1):
            logits = model.decode(tgt, enc_output, src)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            if next_token.item() == TokenizerConfig.EOS_ID:
                break
    
    return tgt.squeeze(0).tolist()


def beam_search_decode(model, src, beam_size=4, max_len=ModelConfig.max_seq_len, 
                       length_penalty=0.6, device=DEVICE):
    """束搜索解码"""
    model.eval()
    with torch.no_grad():
        src = src.to(device)
        enc_output = model.encode(src)
        
        candidates = [(0.0, [TokenizerConfig.BOS_ID])]
        completed = []
        
        for _ in range(max_len - 1):
            all_candidates = []
            
            for score, seq in candidates:
                if seq[-1] == TokenizerConfig.EOS_ID:
                    completed.append((score, seq))
                    continue
                
                tgt = torch.tensor([seq], device=device)
                logits = model.decode(tgt, enc_output, src)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                topk_log_probs, topk_ids = log_probs.topk(beam_size, dim=-1)
                
                for i in range(beam_size):
                    all_candidates.append((score + topk_log_probs[0, i].item(), 
                                          seq + [topk_ids[0, i].item()]))
            
            if not all_candidates:
                break
            
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            candidates = all_candidates[:beam_size]
            
            if all(c[1][-1] == TokenizerConfig.EOS_ID for c in candidates):
                completed.extend(candidates)
                break
        
        completed.extend(candidates)
        
        best_seq = max(completed, key=lambda x: x[0] / (len(x[1]) ** length_penalty))[1]
    
    return best_seq


class Translator:
    """翻译器"""
    
    def __init__(self, model_path=PathConfig.best_model,
                 src_tokenizer_path=PathConfig.src_tokenizer,
                 tgt_tokenizer_path=PathConfig.tgt_tokenizer, device=DEVICE):
        self.device = device
        
        self.tokenizer = TranslationTokenizer(src_tokenizer_path, tgt_tokenizer_path)
        self.model = Transformer(self.tokenizer.src_vocab_size, self.tokenizer.tgt_vocab_size).to(device)
        
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("翻译器加载完成")
    
    def translate(self, text: str, method: str = "beam", beam_size: int = 4) -> str:
        src_ids = self.tokenizer.encode_src(text, add_bos=True, add_eos=True)
        src = torch.tensor([src_ids], dtype=torch.long)
        
        if method == "greedy":
            output_ids = greedy_decode(self.model, src, device=self.device)
        else:
            output_ids = beam_search_decode(self.model, src, beam_size=beam_size, device=self.device)
        
        return self.tokenizer.decode_tgt(output_ids, skip_special_tokens=True)
    
    def translate_batch(self, texts: List[str], method: str = "beam", beam_size: int = 4) -> List[str]:
        return [self.translate(text, method, beam_size) for text in texts]


def main():
    if not os.path.exists(PathConfig.best_model):
        print(f"错误: 未找到模型 {PathConfig.best_model}")
        print("请先运行 train.py 训练模型")
        return
    
    translator = Translator()
    
    # 示例翻译
    test_sentences = [
        "Hello, how are you?",
        "I love machine learning.",
        "The weather is nice today.",
    ]
    
    print("\n示例翻译:")
    for sent in test_sentences:
        result = translator.translate(sent)
        print(f"  EN: {sent}")
        print(f"  ZH: {result}\n")
    
    # 交互模式
    print("交互翻译 (输入 'quit' 退出)")
    while True:
        try:
            text = input("\n英文: ").strip()
            if text.lower() in ['quit', 'exit', 'q']:
                break
            if text:
                print(f"中文: {translator.translate(text)}")
        except KeyboardInterrupt:
            break
    print("再见！")


if __name__ == "__main__":
    main()

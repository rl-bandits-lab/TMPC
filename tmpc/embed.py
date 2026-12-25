"""Text embeddings used to drop near-duplicate guidelines."""

import torch


class Embedder:
    def __init__(self, model, max_length, batch, dtype="bfloat16", device="cuda:0"):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModel.from_pretrained(model, dtype=getattr(torch, dtype)).to(device).eval()
        self.device, self.max_length, self.batch = device, max_length, batch

    @torch.no_grad()
    def __call__(self, texts):
        out = [torch.zeros(0, self.model.config.hidden_size)]
        for i in range(0, len(texts), self.batch):
            enc = self.tokenizer(
                texts[i : i + self.batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out.append(torch.nn.functional.normalize(self.model(**enc).last_hidden_state[:, -1].float(), dim=-1).cpu())
        torch.cuda.empty_cache()
        return torch.cat(out)

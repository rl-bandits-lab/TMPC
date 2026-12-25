"""Reward models that score a conversation and its response."""

import math

from tmpc.evaluators import Evaluator
from tmpc.registry import register


@register("rewards", "reward_model")
class RewardModel(Evaluator):
    def __init__(self, model, max_length, batch_tokens, dtype="bfloat16", device="cuda:0"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model, dtype=getattr(torch, dtype), num_labels=1)
            .to(device)
            .eval()
        )
        self.max_length, self.batch_tokens = max_length, batch_tokens

    def score(self, conversations, responses):
        texts = [
            self.tokenizer.apply_chat_template(c + [{"role": "assistant", "content": r}], tokenize=False)
            for c, r in zip(conversations, responses, strict=True)
        ]
        ids = [
            self.tokenizer(t, add_special_tokens=False, truncation=True, max_length=self.max_length)["input_ids"]
            for t in texts
        ]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        scores, start = [0.0] * len(ids), 0
        with self.torch.no_grad():
            while start < len(order):
                end = start + 1
                while end < len(order) and (end - start + 1) * len(ids[order[end]]) <= self.batch_tokens:
                    end += 1
                batch = order[start:end]
                width = len(ids[batch[-1]])
                pad = self.model.config.pad_token_id
                input_ids = self.torch.tensor(
                    [ids[i] + [pad] * (width - len(ids[i])) for i in batch], device=self.device
                )
                mask = self.torch.tensor(
                    [[1] * len(ids[i]) + [0] * (width - len(ids[i])) for i in batch], device=self.device
                )
                for i, s in zip(
                    batch, self.model(input_ids=input_ids, attention_mask=mask).logits[:, 0].float().tolist()
                ):
                    scores[i] = s
                start = end
        self.torch.cuda.empty_cache()
        return scores

    def prefer(self, conversations, a, b):
        sa, sb = self.score(conversations, a), self.score(conversations, b)
        return [1 / (1 + math.exp(y - x)) for x, y in zip(sa, sb)]

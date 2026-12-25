"""HelpSteer3-Preference, limited to the configured domains and language."""

import random

from tmpc.data import Dataset, example_id
from tmpc.registry import register


@register("datasets", "helpsteer3")
class HelpSteer3(Dataset):
    def __init__(self, domains, language, max_context_chars, dev_size, seed=0):
        self.domains, self.language = set(domains), language
        self.max_context_chars, self.dev_size, self.seed = max_context_chars, dev_size, seed

    def _rows(self, split):
        from datasets import load_dataset

        hf_split = {"dev": "train", "test": "validation"}[split]
        rows = load_dataset("nvidia/HelpSteer3", "preference", split=hf_split)
        return [
            r
            for r in rows
            if r["domain"] in self.domains
            and r["language"] == self.language
            and sum(len(m["content"]) for m in r["context"]) <= self.max_context_chars
        ]

    def examples(self, split):
        seen = {}
        for r in self._rows(split):
            messages = [{"role": m["role"], "content": m["content"]} for m in r["context"]]
            seen.setdefault(
                example_id(messages),
                {"id": example_id(messages), "messages": messages, "meta": {"domain": r["domain"]}},
            )
        out = sorted(seen.values(), key=lambda e: e["id"])
        if split == "dev":
            test = {e["id"] for e in self.examples("test")}
            out = random.Random(self.seed).sample([e for e in out if e["id"] not in test], self.dev_size)
        return out

    def preference_pairs(self, split):
        ids = {e["id"] for e in self.examples(split)}
        pairs = []
        for r in self._rows(split):
            messages = [{"role": m["role"], "content": m["content"]} for m in r["context"]]
            if r["overall_preference"] and example_id(messages) in ids:
                pairs.append(
                    {
                        "id": example_id(messages),
                        "messages": messages,
                        "a": r["response1"],
                        "b": r["response2"],
                        "label": float(r["overall_preference"] < 0),
                        "meta": {"domain": r["domain"]},
                    }
                )
        return pairs

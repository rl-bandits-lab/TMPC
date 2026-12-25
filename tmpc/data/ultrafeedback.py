"""UltraFeedback, with the fixed prompt lists of data/ultrafeedback_split.json."""

import json
import os

from tmpc.data import Dataset, example_id
from tmpc.registry import ROOT, register


@register("datasets", "ultrafeedback")
class UltraFeedback(Dataset):
    def __init__(self, split_file):
        with open(os.path.join(ROOT, split_file)) as f:
            self.spec = json.load(f)

    def _rows(self, split):
        from datasets import load_dataset

        ids, rows = set(self.spec[split]), {}
        for r in load_dataset(self.spec["source"], split=self.spec["hf_split"]):
            if r[self.spec["key"]] in ids and len(r["chosen"]) == 2:
                rows.setdefault(r[self.spec["key"]], r)
        return [rows[i] for i in self.spec[split] if i in rows]

    def examples(self, split):
        out = []
        for r in self._rows(split):
            messages = [{"role": "user", "content": r["prompt"].strip()}]
            out.append({"id": example_id(messages), "messages": messages, "meta": {"source_id": r[self.spec["key"]]}})
        return out

    def preference_pairs(self, split):
        pairs = []
        for r in self._rows(split):
            if r["score_chosen"] == r["score_rejected"]:
                continue
            messages = [{"role": "user", "content": r["prompt"].strip()}]
            chosen, rejected = r["chosen"][-1]["content"], r["rejected"][-1]["content"]
            flip = int(example_id(messages), 16) % 2
            pairs.append(
                {
                    "id": example_id(messages),
                    "messages": messages,
                    "a": rejected if flip else chosen,
                    "b": chosen if flip else rejected,
                    "label": float(not flip),
                    "meta": {},
                }
            )
        return pairs

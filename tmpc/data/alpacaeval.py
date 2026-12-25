"""AlpacaEval prompts."""

import json

from tmpc.data import Dataset, example_id
from tmpc.registry import register


@register("datasets", "alpacaeval")
class AlpacaEval(Dataset):
    def __init__(self, repo, instructions, references):
        self.repo, self.instructions, self.references = repo, instructions, references

    def _load(self, name):
        from huggingface_hub import hf_hub_download

        with open(hf_hub_download(self.repo, name, repo_type="dataset")) as f:
            return json.load(f)

    def examples(self, split):
        if split != "test":
            raise ValueError("AlpacaEval only has a test split")
        reference = {r["instruction"]: r["output"] for r in self._load(self.references)}
        out = []
        for r in self._load(self.instructions):
            messages = [{"role": "user", "content": r["instruction"]}]
            out.append(
                {
                    "id": example_id(messages),
                    "messages": messages,
                    "meta": {"source": r["dataset"], "reference": reference.get(r["instruction"])},
                }
            )
        return out

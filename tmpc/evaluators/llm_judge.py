"""Pairwise judge over an OpenAI-compatible API, with the pair-v2 prompt of MT-Bench."""

import os
import re
from concurrent.futures import ThreadPoolExecutor

from tmpc.conversation import render
from tmpc.evaluators import Evaluator
from tmpc.registry import ROOT, register

SYSTEM = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the "
    "user question displayed below. You should choose the assistant that follows the user's instructions and answers "
    "the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, "
    "depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses "
    "and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were "
    "presented does not influence your decision. Do not allow the length of the responses to influence your "
    "evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your "
    'explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, '
    '"[[B]]" if assistant B is better, and "[[C]]" for a tie.'
)
VERDICT = {"A": 1.0, "B": 0.0, "C": 0.5}


def user_prompt(conversation, a, b):
    return (
        f"[User Question]\n{render(conversation)}\n\n[The Start of Assistant A's Answer]\n{a}\n"
        f"[The End of Assistant A's Answer]\n\n[The Start of Assistant B's Answer]\n{b}\n"
        f"[The End of Assistant B's Answer]"
    )


def verdict(text):
    found = re.findall(r"\[\[([ABC])\]\]", text or "")
    return VERDICT[found[-1]] if found else None


def api_key(name):
    if name not in os.environ and os.path.exists(os.path.join(ROOT, ".env")):
        for line in open(os.path.join(ROOT, ".env")):
            key, _, value = line.strip().partition("=")
            if key == name:
                os.environ[name] = value.strip().strip("\"'")
    return os.environ[name]


@register("judges", "llm_judge")
class LLMJudge(Evaluator):
    def __init__(self, model, base_url, api_key_env, temperature, max_tokens, workers, timeout, retries):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key(api_key_env), timeout=timeout, max_retries=retries)
        self.model, self.temperature, self.max_tokens, self.workers = model, temperature, max_tokens, workers

    def _ask(self, job):
        conversation, a, b = job
        reply = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_prompt(conversation, a, b)},
            ],
        )
        if reply.model != self.model:
            raise RuntimeError(f"{self.model} was requested but {reply.model} answered")
        return reply.choices[0].message.content

    def judge(self, conversations, a, b):
        jobs = [(c, x, y) for c, x, y in zip(conversations, a, b, strict=True)]
        jobs += [(c, y, x) for c, x, y in zip(conversations, a, b)]
        with ThreadPoolExecutor(self.workers) as pool:
            texts = list(pool.map(self._ask, jobs))
        n = len(conversations)
        return [{"forward": texts[i], "backward": texts[n + i]} for i in range(n)]

    def prefer_from(self, judgments):
        out = []
        for t in judgments:
            forward, backward = verdict(t["forward"]), verdict(t["backward"])
            votes = [v for v in (forward, None if backward is None else 1.0 - backward) if v is not None]
            out.append(sum(votes) / len(votes) if votes else 0.5)
        return out

    def prefer(self, conversations, a, b):
        return self.prefer_from(self.judge(conversations, a, b))

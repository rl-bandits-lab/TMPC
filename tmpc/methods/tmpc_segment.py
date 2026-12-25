"""TMPC with response segments as subgoals, without personas or a reward threshold."""

import random

from tmpc.methods import Method, generate, record, sample, warm_start
from tmpc.registry import register

INSTRUCTION = "Rewrite the following partial responses as a single improved answer."


def hh_conversation(messages):
    turns = [m for m in messages if m["role"] != "system"]
    return (
        "\n\n".join(f"{'Human' if m['role'] == 'user' else 'Assistant'}: {m['content'].strip()}" for m in turns)
        + "\nAssistant:"
    )


@register("methods", "tmpc_segment")
class TMPCSegment(Method):
    def __init__(self, schedule, buffer_size, segmenter, seed):
        self.schedule, self.buffer_size, self.segmenter, self.seed = schedule, buffer_size, segmenter, seed

    def _segments(self, text):
        sentences = [s.text.strip() for s in self.nlp(text).sents if s.text.strip()]
        size, remainder = divmod(len(sentences), self.buffer_size)
        out, start = [], 0
        for j in range(self.buffer_size):
            end = start + size + (1 if j < remainder else 0)
            out.append(sentences[start:end])
            start = end
        return out

    def _context(self, messages, buffer, segments, rng):
        chosen = [[] for _ in range(self.buffer_size)]
        order, used = list(range(len(buffer))), [False] * len(buffer)
        for i in range(self.buffer_size):
            rng.shuffle(order)
            for c in order:
                if not used[c] and segments[c][i]:
                    chosen[i].extend(segments[c][i])
                    used[c] = True
                    break
            else:
                chosen[i].append("<Complete it>")
        snippet = "\n".join("\n".join(seg) for seg in chosen).replace("\n", " ")
        line = f"(mixed, based on {sum(used)}/{len(buffer)} candidates) {snippet}"
        return [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": hh_conversation(messages) + "\n\nPartial responses:\n" + line},
        ]

    def run(self, examples, policy, reward, init=None):
        import spacy

        self.nlp = spacy.load(self.segmenter)
        rng = random.Random(self.seed)
        pools = warm_start(examples, init, self.schedule[0]) or sample(policy, reward, examples, self.schedule[0])
        for rnd, n in enumerate(self.schedule[1:], 1):
            jobs = []
            for e, pool in zip(examples, pools):
                buffer = sorted(pool, key=lambda g: -g["score"])[: self.buffer_size]
                segments = [self._segments(g["text"]) for g in buffer]
                jobs += [(e, self._context(e["messages"], buffer, segments, rng), {"round": rnd}) for _ in range(n)]
            out = generate(policy, reward, jobs)
            for i, pool in enumerate(pools):
                pool.extend(out[i * n : (i + 1) * n])
        return [record(e, pool, {}) for e, pool in zip(examples, pools)]

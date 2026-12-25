"""Evaluators: reward models and LLM judges."""


class Evaluator:
    """prefer returns, per conversation, the preference for a over b in [0, 1]."""

    def prefer(self, conversations, a, b):
        raise NotImplementedError


from tmpc.evaluators import llm_judge, reward  # noqa: E402,F401

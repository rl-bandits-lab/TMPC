"""Best-of-N sampling."""

from tmpc.methods import Method, record, sample
from tmpc.registry import register


@register("methods", "bon")
class BestOfN(Method):
    def __init__(self, n):
        self.n = n

    def run(self, examples, policy, reward, init=None):
        return [record(e, pool, {}) for e, pool in zip(examples, sample(policy, reward, examples, self.n))]

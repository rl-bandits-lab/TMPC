"""Models that generate the responses."""

from tmpc.registry import register


class Policy:
    """generate returns the text and token count of each response, or lists of n of them if n > 1."""

    def __init__(self, system, max_tokens, temperature, top_p):
        self.system = system
        self.sampling = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}

    def generate(self, conversations, n=1, **sampling):
        raise NotImplementedError


@register("policies", "vllm")
class VLLMPolicy(Policy):
    def __init__(
        self,
        model,
        max_model_len,
        gpu_memory_utilization,
        dtype,
        seed,
        system,
        max_tokens,
        temperature,
        top_p,
        template_kwargs=None,
    ):
        from vllm import LLM

        super().__init__(system, max_tokens, temperature, top_p)
        self.llm = LLM(
            model=model,
            dtype=dtype,
            max_model_len=max_model_len,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.template_kwargs = template_kwargs or {}
        self.max_model_len = max_model_len

    def generate(self, conversations, n=1, **sampling):
        from vllm import SamplingParams

        sampling = {**self.sampling, **sampling}
        prompts = [
            self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **self.template_kwargs)
            for c in conversations
        ]
        fits = [
            len(self.tokenizer(p, add_special_tokens=False)["input_ids"]) + sampling["max_tokens"] <= self.max_model_len
            for p in prompts
        ]
        kept = [p for p, ok in zip(prompts, fits) if ok]
        done = iter(self.llm.generate(kept, SamplingParams(n=n, **sampling), use_tqdm=False) if kept else [])
        out = []
        for ok in fits:
            choices = next(done).outputs if ok else [None] * n
            texts = [{"text": c.text, "tokens": len(c.token_ids)} if c else {"text": "", "tokens": 0} for c in choices]
            out.append(texts if n > 1 else texts[0])
        return out

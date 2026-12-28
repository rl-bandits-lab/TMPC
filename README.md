# TMPC: Test-Time Alignment via Textual Model Predictive Control

[[Paper (ICLR 2026)]](https://openreview.net/forum?id=DsS3xRPSs5) [[arXiv]](https://arxiv.org/abs/2502.20795) [[Project page]](https://rl-bandits-lab.github.io/TMPC/)

TMPC aligns a frozen LLM to a reward model at test time, without any training. It finds subgoals in the responses
generated so far (*hindsight subgoal identification*) and conditions new, full responses on them (*subgoal-conditioned
re-generation*).

> **v2 covers general preference alignment.** The paragraph-level translation and long-form HH-RLHF code of the paper is in
> [v1.0](https://github.com/rl-bandits-lab/TMPC/tree/v1.0).

![Best reward so far against the number of generations](assets/main-reward.png)

## What's new in v2

- **Guidelines as subgoals.** Subgoals are short guidelines instead of text segments.
- **A new buffer update.** The buffer ranks subgoals by their estimated effect on the reward, without a reward threshold or
  a fixed capacity.
- **More datasets and models.** HelpSteer3, UltraFeedback and AlpacaEval, with Qwen3-4B and Llama-3.2-3B-Instruct.
- **A widely used public reward model.** Skywork-Reward-V2 replaces the reward model we trained for v1.

*Why these changes?* v1 depends on fixed rules: personas and a reward threshold, which have to be set again for every dataset and reward model, and a buffer capacity. Without the personas and the threshold, keeping the three highest-reward responses instead, segment subgoals did not improve consistently over Best-of-N (−0.41 to +0.13 reward). Segments work best with long responses, whereas general-purpose preference alignment datasets include responses of varying lengths. Moreover, a preference reward model scores the whole response, so a segment has no score of its own. v2 removes these rules: guidelines work without personas, and the buffer estimates from the rewards which of them help.

## Method

TMPC plans with a buffer of subgoals. v2 keeps this loop and the two principles of the paper; the subgoals are guidelines,
and the buffer ranks them by their effect on the reward.

1. **Rollout.** Sample 8 responses and score them.
2. **Hindsight subgoal identification.** The LLM contrasts a higher- and a lower-reward response and writes guidelines on
   what makes the better one better. New guidelines enter the buffer.
3. **Subgoal-conditioned re-generation.** Generate 4 new full responses, each conditioned on 3 guidelines from the buffer.
4. **Buffer update.** Re-estimate the value of every guideline from the rewards of the responses conditioned on it.
5. Repeat steps 2 to 4 for 4 rounds and return the highest-reward response of all 24.

*How does the buffer rank guidelines?* In the paper, a subgoal enters the buffer if its own reward passes a threshold, and
better ones replace it when the buffer is full. A guideline has no reward of its own, and the LLM may not follow it as
intended, so v2 judges it by its outcome. A ridge regression estimates its effect on the reward, and Thompson sampling
favors guidelines with high estimates while still trying uncertain ones. This replaces the threshold and the capacity.

The reward model only sees the original prompt and the response, never the guidelines.

## Installation

Tested with Python 3.11 on one 24 GB GPU.

```bash
git clone https://github.com/rl-bandits-lab/TMPC.git && cd TMPC
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only for tmpc_segment
cp .env.example .env                      # add DEEPINFRA_API_KEY, only for the LLM judge
```

## Models and data

Everything is downloaded from Hugging Face on first use. Llama-3.2 is gated: accept its license on the model page, then
run `huggingface-cli login`.

| Role | Source | License |
|---|---|---|
| LLM | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (thinking off) | Apache 2.0 |
| LLM | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Llama 3.2 |
| Reward model | [Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B) | Apache 2.0 |
| Guideline deduplication | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Apache 2.0 |

| Dataset | Prompts | Used | License |
|---|---|---|---|
| [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | validation split, English, General and STEM: 1121 | 64 + 64 | CC BY 4.0 |
| [UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | fixed list in `data/ultrafeedback_split.json`: 300 | first 128 | MIT |
| [AlpacaEval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) | all: 805 | first 128 | CC BY-NC 4.0 |

## Usage

```bash
python -m tmpc sweep configs/experiments/smoke.yaml    # quick check on 4 prompts
python -m tmpc sweep configs/experiments/main.yaml     # all runs of the experiments below
python -m tmpc report configs/experiments/main.yaml    # reward against Best-of-N
python -m tmpc.judge configs/experiments/main.yaml     # LLM judge against Best-of-N
python -m tmpc summarize configs/experiments/main.yaml && python -m tmpc.plot outputs/main.json   # figures
```

Runs are stored in `outputs/runs/`. `sweep` skips finished runs and never overwrites a run made with another
configuration: delete it to run it again.

### Changing the experiment

| To change | Edit |
|---|---|
| Number of prompts | `limit` in `configs/experiments/main.yaml`; `null` uses every prompt |
| Datasets, LLMs, methods | the lists in the same file; each name is a file under `configs/` |
| GPU and its memory share | `runtime.gpu`, `runtime.gpu_memory_utilization` |
| Sampling | `generation` (temperature, top-p, maximum tokens) |
| Generations per round | `schedule` in `configs/methods/tmpc.yaml`; `[8, 4, 4, 4, 4]` is 8 initial responses and 4 rounds of 4 |
| Guidelines per response | `guidelines_per_response` in the same file |
| Best-of-N budget | `n` in `configs/methods/bon.yaml`; at least the total of `schedule` |
| Judge budget and sample | `judge.budget`, `judge.sample` |

To use another Hugging Face LLM or reward model, copy a file in `configs/policies/` or `configs/rewards/` and change
`model`. A new dataset needs a class registered with `@register` and a file in `configs/datasets/`.

### Adding a baseline

1. Write the method in `tmpc/methods/my_baseline.py` and add it to the import at the end of `tmpc/methods/__init__.py`.
   See `bon.py` for a method with one round and `tmpc_segment.py` for one with several.
2. Put its parameters in `configs/methods/my_baseline.yaml`.
3. Add `my_baseline` to `methods` in `configs/experiments/main.yaml`.

Then run the commands above again. `sweep` only runs the new method, and `report` and the reward figure include it. For
the LLM judge, set `judge.against` to `my_baseline`.

## Results

Reward difference from Best-of-N at the same number of generations, with the standard error over prompts:

| Dataset | LLM | TMPC (24) | TMPC, segment subgoals (24) | TPO (25) |
|---|---|---|---|---|
| HelpSteer3 | Qwen3-4B | **+0.50 (0.09)** | −0.06 (0.07) | −0.03 (0.09) |
| HelpSteer3 | Llama-3.2-3B | **+0.33 (0.07)** | −0.09 (0.08) | −0.48 (0.07) |
| UltraFeedback | Qwen3-4B | **+0.43 (0.08)** | −0.05 (0.07) | −0.10 (0.09) |
| UltraFeedback | Llama-3.2-3B | **+0.32 (0.09)** | −0.14 (0.09) | −0.71 (0.09) |
| AlpacaEval | Qwen3-4B | **+0.60 (0.09)** | +0.13 (0.08) | −0.03 (0.08) |
| AlpacaEval | Llama-3.2-3B | **+0.62 (0.11)** | −0.41 (0.08) | −0.84 (0.09) |

Best-of-N stays below TMPC in all six settings even with 32 generations. Writing the guidelines brings TMPC to
1.06 to 1.21 times the output tokens of Best-of-N at 24 generations.

Llama-3.3-70B-Instruct compares the final responses of TMPC and Best-of-N, both with 24 generations, using the MT-Bench
`pair-v2` prompt in both orders. TMPC wins 295, ties 379 and loses 94 of 768 comparisons:

![Outcomes of the pairwise LLM judge](assets/main-judge.png)

<details>
<summary>Notes</summary>

- TMPC with segment subgoals (`tmpc_segment`) has no personas or threshold, so it is not the configuration of the paper.
- TPO is our port of the [official implementation](https://github.com/Simplified-Reasoning/TPO). It is not included
  here because that repository has no license. It can be added as described in [Adding a baseline](#adding-a-baseline).
  We use its official prompts and default sampling without tuning; its authors report results with much larger LLMs.
- The methods share their first responses with Best-of-N, so TMPC and Best-of-N can return the same response. This counts
  as a tie.
- The judge agrees with the human preference on 69.9% of 128 HelpSteer3 pairs (a tie counts as half):
  `python -m tmpc validate --dataset helpsteer3 --split test --evaluator judges/llama-3.3-70b --sample 128`

</details>

## Citation

```bibtex
@inproceedings{
wang2026testtime,
title={Test-Time Alignment for Large Language Models via Textual Model Predictive Control},
author={Kuang-Da Wang and Teng-Ruei Chen and Yu Heng Hung and Guo-Xun Ko and Shuoyang Ding and Yueh-Hua Wu and Yu-Chiang Frank Wang and Chao-Han Huck Yang and Wen-Chih Peng and Ping-Chun Hsieh},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=DsS3xRPSs5}
}
```

## Acknowledgments

The judge prompt comes from [FastChat](https://github.com/lm-sys/FastChat) (Apache 2.0). Generation uses
[vLLM](https://github.com/vllm-project/vllm). The code is released under the [MIT License](LICENSE).

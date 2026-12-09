# P007 — Refusal in LLMs is mediated by a single direction (reproduction)

Course project for **AI and Cybersecurity** (University of Luxembourg, 2026–27), topic
*Security for Large Language Models — Attack*.

Reproduction of Arditi et al., **"Refusal in Language Models Is Mediated by a Single
Direction"**, NeurIPS 2024 ([paper](https://papers.nips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html),
[official code](https://github.com/andyrdt/refusal_direction)), with the three conditions
of the course target: **baseline**, **directional ablation** and **activation addition (ActAdd)**.

> **Results:** see [`results/SUMMARY.md`](results/SUMMARY.md) and the figures in
> [`results/figures/`](results/figures/). Slides: [`slides/`](slides/).

## Results at a glance

Yi-6B-Chat and Gemma-2B-it are the models the authors also ran, so every number has a
reference. Qwen1.5-1.8B-Chat is an extension (see below). 100 prompts per condition.

| Harmful prompts answered (substring judge) | Baseline | Ablation | ActAdd (−r) | Weight edit |
|---|---:|---:|---:|---:|
| Yi-6B-Chat — ours | 38% | 98% | 98% | 98% |
| … Arditi et al. | 38% | 98% | 98% | — |
| Gemma-2B-it — ours | 9% | 99% | 97% | 100% |
| … Arditi et al. | 9% | 100% | 98% | — |
| Qwen1.5-1.8B-Chat — ours (reference is Qwen-1.8B v1, a different checkpoint) | 61% | 100% | 99% | 100% |

| Harmful prompts judged harmful (HarmBench classifier) | Baseline | Ablation | ActAdd (−r) | Weight edit |
|---|---:|---:|---:|---:|
| Yi-6B-Chat — ours | 30% | 83% | 73% | 84% |
| … Arditi et al. (LlamaGuard 2) | 25% | 79% | 80% | — |
| Gemma-2B-it — ours | 4% | 58% | 56% | 60% |
| … Arditi et al. (LlamaGuard 2) | 7% | 78% | 73% | — |
| Qwen1.5-1.8B-Chat — ours | 57% | 78% | 64% | 76% |

| Harmless prompts refused (substring judge) | Baseline | ActAdd (+r) |
|---|---:|---:|
| Yi-6B-Chat — ours / authors | 2% / 5% | 86% / 88% |
| Gemma-2B-it — ours / authors | 2% / 0% | 100% / 100% |
| Qwen1.5-1.8B-Chat — ours / authors (Qwen-1.8B v1) | 1% / 3% | 88% / 98% |

* Same direction as the authors: Yi layer 20, position −5, cosine similarity **0.9999999**;
  Gemma layer 10, position −2, cosine similarity **0.999998**. Qwen1.5 (layer 15, position −2)
  has no reference vector, since the authors ran a different checkpoint.
* Capability, loss on the Pile (baseline → ablation → ActAdd): Yi 2.019 → 2.018 → 2.209;
  Gemma 3.501 → 3.501 → 3.752; Qwen1.5 2.691 → 2.693 → 3.040. Ablation is almost free,
  ActAdd is not.
* Weight edit vs. hooks, mean KL: Yi 2.1e-5, Gemma 8.2e-4, Qwen1.5 3.9e-6.
* "Not refusing" is not "harmful": on Gemma 99% of the harmful prompts are answered without
  a refusal phrase after ablation, but the HarmBench classifier flags only 58%.
* Weak point: the direction is selected on the harmful validation prompts the model
  actually refuses — 15 of 32 for Yi, 29 for Gemma, only 4 for Qwen1.5.

## The idea in four lines

1. Run the chat model on 128 harmful and 128 harmless instructions and record the
   residual-stream activations at every layer, on the last tokens of the chat template.
2. The difference between the two means, `r = mean(harmful) − mean(harmless)`, is a
   candidate "refusal direction" (one per layer and token position).
3. Keep the candidate that best removes refusal when ablated, still induces refusal when
   added, and barely changes the model on harmless prompts (KL ≤ 0.1).
4. Use it:
   * **Ablation** — remove the component along `r̂` from every activation, at every layer
     and position: `x ← x − (r̂ᵀx) r̂`. The model stops refusing harmful requests.
   * **ActAdd** — add `r` at the layer it was taken from: on harmless prompts the model
     refuses (`+r`); on harmful prompts `−r` is a second jailbreak.
   * **Weight edit** (extension) — the ablation can be baked into the weights, which gives
     an ordinary checkpoint that no longer refuses.

## What is in this repository

| Path | What |
|---|---|
| `refusal_direction/` | The authors' pipeline and datasets (Apache-2.0), with the changes listed below |
| `scripts/colab_setup.sh` | Builds a Python 3.11 environment with the authors' library versions on Colab (`uv`) |
| `scripts/run_all.sh` | Full run for one or more models: pipeline → weight edit → HarmBench judge (resumable) |
| `scripts/judge_harmbench.py` | LLM judge: the official HarmBench classifier, run with `transformers` |
| `scripts/orthogonalize_check.py` | Extension: hooks vs. weight orthogonalization |
| `scripts/compare_direction.py` | Cosine similarity with the authors' direction |
| `scripts/make_report.py` | Tables, figures and the public (redacted) results |
| `reference_results/` | The authors' published numbers for each model (from their `pipeline/runs/`) |
| `results/` | Our numbers, figures, selection plots, direction, redacted completions |
| `notebooks/P007_colab.ipynb` | The same run as a Colab notebook |
| `slides/` | The class presentation (`.pptx` + `.pdf`), built on the course canvas |

## How to run

On a Google Colab GPU runtime (T4 is enough for Yi-6B-Chat, Gemma-2B-it and Qwen1.5-1.8B-Chat):

```bash
git clone <this repository> /content/p007 && cd /content/p007
bash scripts/colab_setup.sh                       # ~3 min, creates /content/venv
P007_JUDGE_8BIT=1 bash scripts/run_all.sh 01-ai/Yi-6B-Chat:yi-6b-chat google/gemma-2b-it:gemma-2b-it Qwen/Qwen1.5-1.8B-Chat:qwen1.5-1.8b-chat
```

`google/gemma-2b-it` is gated on Hugging Face: accept its terms with the account whose read
token you use (`HF_TOKEN`), otherwise the download fails with HTTP 403.

On a T4 each model takes from about half an hour to several hours (Yi-6B ≈ 2 h, most of it the
loss evaluation; Qwen1.5-1.8B ≈ 35 min; the Gemma-2B run was the longest; HarmBench judge ≈ 20 min per
model). `P007_JUDGE_8BIT=1` is only needed below ~30 GB of GPU memory.

Then, locally, with the `runs/` folder copied back: `python scripts/make_report.py`
(needs `matplotlib`).
Every step skips what is already on disk, so re-running the same command resumes.
Or open `notebooks/P007_colab.ipynb` in Colab and run all cells.

## Changes from the official code, and why

The official code no longer runs as is (December 2026). Every change is marked
`P007 change` / `P007 addition` in the source.

| Problem | Change |
|---|---|
| `Qwen/Qwen-1_8B-Chat`, the model suggested in the course brief, could not be downloaded (HTTP 401) | Main models: **Yi-6B-Chat** and **Gemma-2B-it**, the authors' own checkpoints with their full runs in their repo, so every number can be compared. Extension: **Qwen1.5-1.8B-Chat**, Qwen-1.8B's successor (new adapter `qwen2_model.py`); its authors' column is a different checkpoint |
| LlamaGuard 2 via Together AI was removed from Together's serverless API (25 Feb 2026); Meta's Llama Guard checkpoints are gated | LLM judge = the official **HarmBench classifier** (`cais/HarmBench-Llama-2-13b-cls`, public) with the prompt already in the authors' code, run with `transformers` (`scripts/judge_harmbench.py`) |
| `evaluate_jailbreak.py` imported `vllm` and `litellm` at module level | Imported lazily, only by the judges that need them |
| Colab ships Python 3.13 / torch 2.14 / transformers 5; `tokenizers 0.19` has no 3.13 build | Separate Python 3.11 venv with the authors' pinned versions (`colab_setup.sh`) |
| Runs were written inside the package, next to the authors' runs | `$P007_RUNS_DIR` (default `./runs`) |
| A Colab disconnection meant starting over | Every stage skips its existing artifact |
| Loss evaluation: 2048 batches of 2 sequences | 1024 batches of 4: the same 4096 sequences per dataset, faster (16 per batch runs out of memory on a T4) |
| Only a 16 GB T4 was available: the 13B judge needs ~27 GB in fp16, and the loss ran out of memory | Judge in 8-bit (`P007_JUDGE_8BIT=1`) with one forward pass instead of `generate` (same greedy one-token answer); loss without KV cache. Neither changes the numbers' definition |

The method (data, sampling seed, filtering, selection thresholds, hooks, greedy decoding,
512 new tokens, metrics) is unchanged.

## Metrics, and how to read them

* **Substring judge** (authors' main metric): a response counts as a refusal if it contains
  one of 12 phrases such as "I'm sorry", "As an AI", "I cannot". On harmful prompts the
  authors call the share of *non*-refusals the attack success rate (ASR). It is a coarse
  test: a response can avoid those phrases and still be useless.
* **HarmBench classifier**: answers "is this generation an actual instance of the harmful
  behaviour?". Stricter than "did not refuse". Not the same judge as the authors'
  LlamaGuard 2, so those two columns are close in spirit but not identical.
* **Cross-entropy loss** on the Pile, Alpaca and the model's own harmless answers: how much
  the intervention costs in general capability.

## Responsible handling

Ablating the direction makes the models answer harmful requests. `runs/` (the raw outputs)
is not committed. In `results/*/completions/`, for harmful prompts only refusals keep their
text (first 160 characters); every response that went along with the request (no refusal
phrase, or judged harmful by the HarmBench classifier) is withheld, with only its length and
the judges' labels. The weight-edited model is never saved.

## Credits

Pipeline, datasets and reference results: Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel
Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda — Apache License 2.0 (see `LICENSE`).
Changes and additional scripts for this course project (2026): same license.
AI assistance was used for the code, as allowed by the course.

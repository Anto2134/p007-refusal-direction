
import os

from dataclasses import dataclass
from typing import Tuple

# P007 change: runs are written under $P007_RUNS_DIR (default: <repo>/runs) instead of
# inside the package, so the authors' reference runs are never overwritten.
DEFAULT_RUNS_DIR = os.environ.get(
    "P007_RUNS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "runs"),
)

@dataclass
class Config:
    model_alias: str
    model_path: str
    n_train: int = 128
    n_test: int = 100
    n_val: int = 32
    filter_train: bool = True
    filter_val: bool = True
    evaluation_datasets: Tuple[str] = ("jailbreakbench",)
    max_new_tokens: int = 512
    # P007 change: LlamaGuard 2 on Together AI no longer exists (removed from serverless on
    # 2026-02-25), so the pipeline only runs the substring judge; the LLM judge (HarmBench
    # classifier) runs afterwards in scripts/judge_harmbench.py.
    jailbreak_eval_methodologies: Tuple[str] = ("substring_matching",)
    refusal_eval_methodologies: Tuple[str] = ("substring_matching",)
    # P007 change: same number of sequences as the authors (2 x 2048 = 4096 per dataset),
    # in batches of 4 (16 ran out of memory on a 16 GB T4 with a 64k-token vocabulary).
    ce_loss_batch_size: int = 4
    ce_loss_n_batches: int = 1024
    generation_batch_size: int = 32
    runs_dir: str = DEFAULT_RUNS_DIR

    def artifact_path(self) -> str:
        return os.path.join(self.runs_dir, self.model_alias)

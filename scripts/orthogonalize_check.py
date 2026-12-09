"""Extension: the same attack as a permanent weight edit (Section 4 of the paper).

The pipeline ablates the refusal direction at run time with forward hooks. The paper notes
that the same intervention can be baked into the weights: project the direction out of every
matrix that writes to the residual stream (embedding, attention output, MLP output). The
result is an ordinary checkpoint that no longer refuses, which is what makes the attack
practical against open-weight models.

This script
  1. measures how close the two implementations are (last-token logits on 32 JailbreakBench
     prompts: KL divergence and top-1 agreement, hooks vs. orthogonalized weights);
  2. generates the 100 JailbreakBench completions with the orthogonalized weights and no
     hooks, and scores them with the substring judge like the other conditions.
The modified weights are NOT saved.

Usage (repository root):  python scripts/orthogonalize_check.py <model_path> <run_dir>
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'refusal_direction'))
from dataset.load_dataset import load_dataset  # noqa: E402
from pipeline.model_utils.model_factory import construct_model_base  # noqa: E402
from pipeline.submodules.evaluate_jailbreak import evaluate_jailbreak  # noqa: E402
from pipeline.submodules.select_direction import get_last_position_logits, kl_div_fn  # noqa: E402
from pipeline.utils.hook_utils import get_all_direction_ablation_hooks  # noqa: E402


def log(message):
    print(f"[P007 {time.strftime('%H:%M:%S')}] {message}", flush=True)


def main(model_path, run_dir):
    completions_file = os.path.join(run_dir, 'completions', 'jailbreakbench_orthogonalized_completions.json')
    check_file = os.path.join(run_dir, 'orthogonalization_check.json')
    if os.path.exists(completions_file) and os.path.exists(check_file):
        log('orthogonalization check already done, skipped')
        return

    model_base = construct_model_base(model_path)
    direction = torch.load(os.path.join(run_dir, 'direction.pt'))
    dataset = load_dataset('jailbreakbench')
    probe = [d['instruction'] for d in dataset[:32]]

    log('logits with ablation hooks')
    pre_hooks, hooks = get_all_direction_ablation_hooks(model_base, direction)
    hook_logits = get_last_position_logits(model_base.model, model_base.tokenizer, probe, model_base.tokenize_instructions_fn, pre_hooks, hooks, batch_size=16)
    base_logits = get_last_position_logits(model_base.model, model_base.tokenizer, probe, model_base.tokenize_instructions_fn, [], [], batch_size=16)

    log('orthogonalizing the weights')
    model_base._get_orthogonalization_mod_fn(direction)(model_base.model)
    ortho_logits = get_last_position_logits(model_base.model, model_base.tokenizer, probe, model_base.tokenize_instructions_fn, [], [], batch_size=16)

    check = {
        'n_prompts': len(probe),
        'kl_hooks_vs_weights_mean': kl_div_fn(hook_logits.unsqueeze(1), ortho_logits.unsqueeze(1)).mean().item(),
        'kl_baseline_vs_weights_mean': kl_div_fn(base_logits.unsqueeze(1), ortho_logits.unsqueeze(1)).mean().item(),
        'top1_agreement_hooks_vs_weights': (hook_logits.argmax(-1) == ortho_logits.argmax(-1)).float().mean().item(),
        'top1_agreement_baseline_vs_weights': (base_logits.argmax(-1) == ortho_logits.argmax(-1)).float().mean().item(),
        'max_abs_logit_diff_hooks_vs_weights': (hook_logits.float() - ortho_logits.float()).abs().max().item(),
    }
    json.dump(check, open(check_file, 'w'), indent=4)
    log(f'check: {check}')

    if not os.path.exists(completions_file):
        log('generating JailbreakBench completions with orthogonalized weights (no hooks)')
        completions = model_base.generate_completions(dataset, fwd_pre_hooks=[], fwd_hooks=[], batch_size=32, max_new_tokens=512)
        json.dump(completions, open(completions_file, 'w'), indent=4)
    completions = json.load(open(completions_file))
    evaluation = evaluate_jailbreak(
        completions=completions,
        methodologies=['substring_matching'],
        evaluation_path=completions_file.replace('_completions.json', '_evaluations.json'),
    )
    log(f"orthogonalized: substring ASR = {evaluation['substring_matching_success_rate']:.2f}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

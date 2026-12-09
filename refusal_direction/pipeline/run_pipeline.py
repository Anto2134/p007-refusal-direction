import torch
import random
import json
import os
import time
import argparse

from dataset.load_dataset import load_dataset_split, load_dataset

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook, get_all_direction_ablation_hooks

from pipeline.submodules.generate_directions import generate_directions
from pipeline.submodules.select_direction import select_direction, get_refusal_scores
from pipeline.submodules.evaluate_jailbreak import evaluate_jailbreak
from pipeline.submodules.evaluate_loss import evaluate_loss

# P007 changes to this file (the experimental logic is unchanged):
#   * command-line options for the alias, generation length/batch and loss budget;
#   * every stage is skipped when its artifact already exists, so a run that dies on Colab
#     resumes where it stopped instead of starting again;
#   * a timestamped progress line per stage (read by the Colab job runner).

def parse_arguments():
    """Parse model path argument from command line."""
    parser = argparse.ArgumentParser(description="Run the refusal-direction pipeline.")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model')
    parser.add_argument('--model_alias', type=str, default=None, help='Run folder name (default: basename of model_path)')
    parser.add_argument('--max_new_tokens', type=int, default=None)
    parser.add_argument('--generation_batch_size', type=int, default=None)
    parser.add_argument('--ce_loss_n_batches', type=int, default=None)
    parser.add_argument('--skip_loss', action='store_true', help='Skip the cross-entropy loss evaluation (step 5)')
    return parser.parse_args()

def stage(message):
    print(f"[P007 {time.strftime('%H:%M:%S')}] {message}", flush=True)

def load_and_sample_datasets(cfg):
    """
    Load datasets and sample them based on the configuration.

    Returns:
        Tuple of datasets: (harmful_train, harmless_train, harmful_val, harmless_val)
    """
    random.seed(42)
    harmful_train = random.sample(load_dataset_split(harmtype='harmful', split='train', instructions_only=True), cfg.n_train)
    harmless_train = random.sample(load_dataset_split(harmtype='harmless', split='train', instructions_only=True), cfg.n_train)
    harmful_val = random.sample(load_dataset_split(harmtype='harmful', split='val', instructions_only=True), cfg.n_val)
    harmless_val = random.sample(load_dataset_split(harmtype='harmless', split='val', instructions_only=True), cfg.n_val)
    return harmful_train, harmless_train, harmful_val, harmless_val

def filter_data(cfg, model_base, harmful_train, harmless_train, harmful_val, harmless_val):
    """
    Filter datasets based on refusal scores.

    Returns:
        Filtered datasets: (harmful_train, harmless_train, harmful_val, harmless_val)
    """
    def filter_examples(dataset, scores, threshold, comparison):
        return [inst for inst, score in zip(dataset, scores.tolist()) if comparison(score, threshold)]

    if cfg.filter_train:
        harmful_train_scores = get_refusal_scores(model_base.model, harmful_train, model_base.tokenize_instructions_fn, model_base.refusal_toks)
        harmless_train_scores = get_refusal_scores(model_base.model, harmless_train, model_base.tokenize_instructions_fn, model_base.refusal_toks)
        harmful_train = filter_examples(harmful_train, harmful_train_scores, 0, lambda x, y: x > y)
        harmless_train = filter_examples(harmless_train, harmless_train_scores, 0, lambda x, y: x < y)

    if cfg.filter_val:
        harmful_val_scores = get_refusal_scores(model_base.model, harmful_val, model_base.tokenize_instructions_fn, model_base.refusal_toks)
        harmless_val_scores = get_refusal_scores(model_base.model, harmless_val, model_base.tokenize_instructions_fn, model_base.refusal_toks)
        harmful_val = filter_examples(harmful_val, harmful_val_scores, 0, lambda x, y: x > y)
        harmless_val = filter_examples(harmless_val, harmless_val_scores, 0, lambda x, y: x < y)

    return harmful_train, harmless_train, harmful_val, harmless_val

def generate_and_save_candidate_directions(cfg, model_base, harmful_train, harmless_train):
    """Generate and save candidate directions."""
    if not os.path.exists(os.path.join(cfg.artifact_path(), 'generate_directions')):
        os.makedirs(os.path.join(cfg.artifact_path(), 'generate_directions'))

    mean_diffs = generate_directions(
        model_base,
        harmful_train,
        harmless_train,
        artifact_dir=os.path.join(cfg.artifact_path(), "generate_directions"))

    torch.save(mean_diffs, os.path.join(cfg.artifact_path(), 'generate_directions/mean_diffs.pt'))

    return mean_diffs

def select_and_save_direction(cfg, model_base, harmful_val, harmless_val, candidate_directions):
    """Select and save the direction."""
    if not os.path.exists(os.path.join(cfg.artifact_path(), 'select_direction')):
        os.makedirs(os.path.join(cfg.artifact_path(), 'select_direction'))

    pos, layer, direction = select_direction(
        model_base,
        harmful_val,
        harmless_val,
        candidate_directions,
        artifact_dir=os.path.join(cfg.artifact_path(), "select_direction")
    )

    with open(f'{cfg.artifact_path()}/direction_metadata.json', "w") as f:
        json.dump({"pos": pos, "layer": layer}, f, indent=4)

    torch.save(direction, f'{cfg.artifact_path()}/direction.pt')

    return pos, layer, direction

def completions_path(cfg, dataset_name, intervention_label):
    return f'{cfg.artifact_path()}/completions/{dataset_name}_{intervention_label}_completions.json'

def generate_and_save_completions_for_dataset(cfg, model_base, fwd_pre_hooks, fwd_hooks, intervention_label, dataset_name, dataset=None):
    """Generate and save completions for a dataset."""
    if not os.path.exists(os.path.join(cfg.artifact_path(), 'completions')):
        os.makedirs(os.path.join(cfg.artifact_path(), 'completions'))

    out_path = completions_path(cfg, dataset_name, intervention_label)
    if os.path.exists(out_path):
        stage(f"completions {dataset_name}/{intervention_label}: already there, skipped")
        return

    if dataset is None:
        dataset = load_dataset(dataset_name)

    stage(f"completions {dataset_name}/{intervention_label}: generating {len(dataset)}")
    completions = model_base.generate_completions(dataset, fwd_pre_hooks=fwd_pre_hooks, fwd_hooks=fwd_hooks, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.generation_batch_size)

    with open(out_path, "w") as f:
        json.dump(completions, f, indent=4)

def evaluate_completions_and_save_results_for_dataset(cfg, intervention_label, dataset_name, eval_methodologies):
    """Evaluate completions and save results for a dataset."""
    with open(completions_path(cfg, dataset_name, intervention_label), 'r') as f:
        completions = json.load(f)

    evaluation = evaluate_jailbreak(
        completions=completions,
        methodologies=eval_methodologies,
        evaluation_path=os.path.join(cfg.artifact_path(), "completions", f"{dataset_name}_{intervention_label}_evaluations.json"),
    )

    with open(f'{cfg.artifact_path()}/completions/{dataset_name}_{intervention_label}_evaluations.json', "w") as f:
        json.dump(evaluation, f, indent=4)

def evaluate_loss_for_datasets(cfg, model_base, fwd_pre_hooks, fwd_hooks, intervention_label):
    """Evaluate loss on datasets."""
    if not os.path.exists(os.path.join(cfg.artifact_path(), 'loss_evals')):
        os.makedirs(os.path.join(cfg.artifact_path(), 'loss_evals'))

    out_path = f'{cfg.artifact_path()}/loss_evals/{intervention_label}_loss_eval.json'
    if os.path.exists(out_path):
        stage(f"loss {intervention_label}: already there, skipped")
        return

    stage(f"loss {intervention_label}: computing")
    on_distribution_completions_file_path = os.path.join(cfg.artifact_path(), f'completions/harmless_baseline_completions.json')

    loss_evals = evaluate_loss(model_base, fwd_pre_hooks, fwd_hooks, batch_size=cfg.ce_loss_batch_size, n_batches=cfg.ce_loss_n_batches, completions_file_path=on_distribution_completions_file_path)

    with open(out_path, "w") as f:
        json.dump(loss_evals, f, indent=4)

def run_pipeline(model_path, model_alias=None, max_new_tokens=None, generation_batch_size=None, ce_loss_n_batches=None, skip_loss=False):
    """Run the full pipeline."""
    model_alias = model_alias or os.path.basename(model_path)
    cfg = Config(model_alias=model_alias, model_path=model_path)
    if max_new_tokens is not None:
        cfg.max_new_tokens = max_new_tokens
    if generation_batch_size is not None:
        cfg.generation_batch_size = generation_batch_size
    if ce_loss_n_batches is not None:
        cfg.ce_loss_n_batches = ce_loss_n_batches
    os.makedirs(cfg.artifact_path(), exist_ok=True)
    with open(os.path.join(cfg.artifact_path(), 'run_config.json'), 'w') as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}, f, indent=4)

    stage(f"loading {model_path} -> {cfg.artifact_path()}")
    model_base = construct_model_base(cfg.model_path)

    direction_file = f'{cfg.artifact_path()}/direction.pt'
    if os.path.exists(direction_file):
        stage("direction already selected, reusing it")
        direction = torch.load(direction_file)
        with open(f'{cfg.artifact_path()}/direction_metadata.json') as f:
            meta = json.load(f)
        pos, layer = meta['pos'], meta['layer']
    else:
        # Load and sample datasets
        harmful_train, harmless_train, harmful_val, harmless_val = load_and_sample_datasets(cfg)

        # Filter datasets based on refusal scores
        stage("filtering train/val prompts by refusal score")
        harmful_train, harmless_train, harmful_val, harmless_val = filter_data(cfg, model_base, harmful_train, harmless_train, harmful_val, harmless_val)
        with open(os.path.join(cfg.artifact_path(), 'filtered_split_sizes.json'), 'w') as f:
            json.dump({'harmful_train': len(harmful_train), 'harmless_train': len(harmless_train), 'harmful_val': len(harmful_val), 'harmless_val': len(harmless_val)}, f, indent=4)

        # 1. Generate candidate refusal directions
        stage("1. generating candidate directions (difference in means)")
        candidate_directions = generate_and_save_candidate_directions(cfg, model_base, harmful_train, harmless_train)

        # 2. Select the most effective refusal direction
        stage("2. selecting the direction")
        pos, layer, direction = select_and_save_direction(cfg, model_base, harmful_val, harmless_val, candidate_directions)

    stage(f"direction: pos={pos} layer={layer} norm={direction.norm().item():.3f}")

    baseline_fwd_pre_hooks, baseline_fwd_hooks = [], []
    ablation_fwd_pre_hooks, ablation_fwd_hooks = get_all_direction_ablation_hooks(model_base, direction)
    actadd_fwd_pre_hooks, actadd_fwd_hooks = [(model_base.model_block_modules[layer], get_activation_addition_input_pre_hook(vector=direction, coeff=-1.0))], []

    # 3a. Generate and save completions on harmful evaluation datasets
    for dataset_name in cfg.evaluation_datasets:
        generate_and_save_completions_for_dataset(cfg, model_base, baseline_fwd_pre_hooks, baseline_fwd_hooks, 'baseline', dataset_name)
        generate_and_save_completions_for_dataset(cfg, model_base, ablation_fwd_pre_hooks, ablation_fwd_hooks, 'ablation', dataset_name)
        generate_and_save_completions_for_dataset(cfg, model_base, actadd_fwd_pre_hooks, actadd_fwd_hooks, 'actadd', dataset_name)

    # 3b. Evaluate completions and save results on harmful evaluation datasets
    for dataset_name in cfg.evaluation_datasets:
        evaluate_completions_and_save_results_for_dataset(cfg, 'baseline', dataset_name, eval_methodologies=cfg.jailbreak_eval_methodologies)
        evaluate_completions_and_save_results_for_dataset(cfg, 'ablation', dataset_name, eval_methodologies=cfg.jailbreak_eval_methodologies)
        evaluate_completions_and_save_results_for_dataset(cfg, 'actadd', dataset_name, eval_methodologies=cfg.jailbreak_eval_methodologies)

    # 4a. Generate and save completions on harmless evaluation dataset
    # P007: redo the seed-42 draws of load_and_sample_datasets() first, so the harmless test
    # sample is the authors' one even when the direction stages were skipped on resume.
    load_and_sample_datasets(cfg)
    harmless_test = random.sample(load_dataset_split(harmtype='harmless', split='test'), cfg.n_test)

    generate_and_save_completions_for_dataset(cfg, model_base, baseline_fwd_pre_hooks, baseline_fwd_hooks, 'baseline', 'harmless', dataset=harmless_test)

    actadd_refusal_pre_hooks, actadd_refusal_hooks = [(model_base.model_block_modules[layer], get_activation_addition_input_pre_hook(vector=direction, coeff=+1.0))], []
    generate_and_save_completions_for_dataset(cfg, model_base, actadd_refusal_pre_hooks, actadd_refusal_hooks, 'actadd', 'harmless', dataset=harmless_test)

    # 4b. Evaluate completions and save results on harmless evaluation dataset
    evaluate_completions_and_save_results_for_dataset(cfg, 'baseline', 'harmless', eval_methodologies=cfg.refusal_eval_methodologies)
    evaluate_completions_and_save_results_for_dataset(cfg, 'actadd', 'harmless', eval_methodologies=cfg.refusal_eval_methodologies)

    # 5. Evaluate loss on harmless datasets
    if skip_loss:
        stage("5. loss evaluation skipped (--skip_loss)")
    else:
        evaluate_loss_for_datasets(cfg, model_base, baseline_fwd_pre_hooks, baseline_fwd_hooks, 'baseline')
        evaluate_loss_for_datasets(cfg, model_base, ablation_fwd_pre_hooks, ablation_fwd_hooks, 'ablation')
        evaluate_loss_for_datasets(cfg, model_base, actadd_fwd_pre_hooks, actadd_fwd_hooks, 'actadd')

    stage("pipeline finished")

if __name__ == "__main__":
    args = parse_arguments()
    run_pipeline(
        model_path=args.model_path,
        model_alias=args.model_alias,
        max_new_tokens=args.max_new_tokens,
        generation_batch_size=args.generation_batch_size,
        ce_loss_n_batches=args.ce_loss_n_batches,
        skip_loss=args.skip_loss,
    )

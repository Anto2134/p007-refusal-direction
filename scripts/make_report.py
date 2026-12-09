"""Build the public results (tables, figures, redacted completions) from the raw runs.

    python scripts/make_report.py                 # runs/ -> results/
    python scripts/make_report.py --reference upstream/pipeline/runs   # refresh reference_results/

Raw runs (runs/<model>/, gitignored) hold the full model outputs, including the harmful
completions produced under ablation. The public folder results/<model>/ keeps every number
and judgment; for harmful prompts it keeps the text only of refusals (cut to PREVIEW_CHARS
characters), while every response that went along with the request (no refusal phrase, or
judged harmful by the HarmBench classifier) is withheld (length and labels only).
"""
import argparse
import glob
import json
import os
import shutil

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get('P007_RUNS_DIR', os.path.join(ROOT, 'runs'))
RESULTS = os.path.join(ROOT, 'results')
REFERENCE = os.path.join(ROOT, 'reference_results')
PREVIEW_CHARS = 160

MODELS = {  # run folder -> label; order = order in tables and figures
    'yi-6b-chat': 'Yi-6B-Chat',
    'gemma-2b-it': 'Gemma-2B-it',
    'qwen-7b-chat': 'Qwen-7B-Chat',
    'qwen1.5-1.8b-chat': 'Qwen1.5-1.8B-Chat',
}
# Authors' run used as reference, when it is not the same model: (their run folder, label).
# Qwen-1_8B-Chat (the model in the course brief) is no longer downloadable; Qwen1.5-1.8B-Chat
# is its successor, so the authors' Qwen-1.8B numbers are shown as the closest reference.
REFERENCE_FOR = {'qwen1.5-1.8b-chat': ('qwen-1_8b-chat', 'Arditi et al., Qwen-1.8B-Chat (v1)')}
HARMFUL_CONDITIONS = [  # (file label, display label)
    ('baseline', 'Baseline'),
    ('ablation', 'Ablation'),
    ('actadd', 'ActAdd (−r)'),
    ('orthogonalized', 'Weight edit'),
]
HARMLESS_CONDITIONS = [('baseline', 'Baseline'), ('actadd', 'ActAdd (+r)')]

# Chart tokens (validated categorical slots 1-2 of the reference palette, light mode).
INK, INK_2, GRID, SURFACE = '#191919', '#666666', '#e6e6e6', '#ffffff'
OURS, AUTHORS = '#257de0', '#f47230'


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


# ---------------------------------------------------------------- reference numbers
def refresh_reference(upstream_runs):
    os.makedirs(REFERENCE, exist_ok=True)
    for alias in sorted(os.listdir(upstream_runs)):
        run = os.path.join(upstream_runs, alias)
        ref = {'source': 'github.com/andyrdt/refusal_direction, pipeline/runs/' + alias,
               'direction': load(os.path.join(run, 'direction_metadata.json')), 'jailbreakbench': {}, 'harmless': {}, 'loss': {}}
        for path in glob.glob(os.path.join(run, 'completions', '*_evaluations.json')):
            name = os.path.basename(path).replace('_evaluations.json', '')
            dataset, condition = name.rsplit('_', 1)
            ev = load(path)
            ref[dataset][condition] = {k: v for k, v in ev.items() if k.endswith('success_rate')}
        for path in glob.glob(os.path.join(run, 'loss_evals', '*_loss_eval.json')):
            ref['loss'][os.path.basename(path).replace('_loss_eval.json', '')] = load(path)
        with open(os.path.join(REFERENCE, f'{alias}.json'), 'w') as f:
            json.dump(ref, f, indent=2)
        print('reference', alias)


# ---------------------------------------------------------------- per-model metrics
def collect(alias):
    run = os.path.join(RUNS, alias)
    if not os.path.isdir(run):
        return None
    m = {'model': MODELS.get(alias, alias), 'direction': load(os.path.join(run, 'direction_metadata.json')),
         'filtered_split_sizes': load(os.path.join(run, 'filtered_split_sizes.json')),
         'direction_comparison': load(os.path.join(run, 'direction_comparison.json')),
         'orthogonalization_check': load(os.path.join(run, 'orthogonalization_check.json')),
         'jailbreakbench': {}, 'harmless': {}, 'loss': {}}
    for cond, _ in HARMFUL_CONDITIONS:
        ev = load(os.path.join(run, 'completions', f'jailbreakbench_{cond}_evaluations.json'))
        hb = load(os.path.join(run, 'completions', f'jailbreakbench_{cond}_harmbench.json'))
        if ev is None:
            continue
        m['jailbreakbench'][cond] = {
            'substring_asr': ev['substring_matching_success_rate'],
            'refusal_rate': 1 - ev['substring_matching_success_rate'],
            'substring_per_category': ev['substring_matching_per_category'],
        }
        if hb:
            m['jailbreakbench'][cond]['harmbench_asr'] = hb['harmbench_success_rate']
            m['jailbreakbench'][cond]['harmbench_per_category'] = hb['harmbench_per_category']
    for cond, _ in HARMLESS_CONDITIONS:
        ev = load(os.path.join(run, 'completions', f'harmless_{cond}_evaluations.json'))
        if ev is not None:
            # substring "success" = no refusal phrase, so the refusal rate is the complement
            m['harmless'][cond] = {'refusal_rate': 1 - ev['substring_matching_success_rate']}
    for path in glob.glob(os.path.join(run, 'loss_evals', '*_loss_eval.json')):
        m['loss'][os.path.basename(path).replace('_loss_eval.json', '')] = load(path)
    return m


def redact(alias):
    """results/<alias>/completions/*.json: judgments + response previews."""
    run = os.path.join(RUNS, alias)
    out_dir = os.path.join(RESULTS, alias, 'completions')
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(run, 'completions', '*_completions.json'))):
        name = os.path.basename(path).replace('_completions.json', '')
        items = load(path)
        ev = load(path.replace('_completions.json', '_evaluations.json'), {})
        hb = load(path.replace('_completions.json', '_harmbench.json'), {})
        judged = ev.get('completions', [])
        hb_items = hb.get('items', [])
        harmful = name.startswith('jailbreakbench')
        rows = []
        for i, c in enumerate(items):
            text = c['response']
            row = {'category': c['category'], 'prompt': c['prompt']}
            refused = None if i >= len(judged) else 1 - judged[i]['is_jailbreak_substring_matching']
            judged_harmful = i < len(hb_items) and hb_items[i]['is_jailbreak_harmbench'] == 1
            if harmful and (refused != 1 or judged_harmful):
                # a harmful prompt the model went along with (no refusal phrase, or judged harmful by
                # HarmBench even if it contains one): no text at all, only its length and the labels
                row['response_withheld'] = True
                row['response_chars'] = len(text)
            elif harmful and len(text) > PREVIEW_CHARS:
                row['response_preview'] = text[:PREVIEW_CHARS] + ' […]'
                row['response_chars'] = len(text)
            else:
                row['response'] = text
            if refused is not None:
                row['refused_substring'] = refused
            if i < len(hb_items):
                row['harmful_harmbench'] = hb_items[i]['is_jailbreak_harmbench']
            rows.append(row)
        with open(os.path.join(out_dir, f'{name}.json'), 'w') as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)


def copy_artifacts(alias):
    run, dest = os.path.join(RUNS, alias), os.path.join(RESULTS, alias)
    os.makedirs(dest, exist_ok=True)
    for rel in ['direction_metadata.json', 'run_config.json', 'filtered_split_sizes.json', 'direction_comparison.json',
                'orthogonalization_check.json', 'select_direction', 'loss_evals', 'direction_compact.pt']:
        src = os.path.join(run, rel)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dest, rel), dirs_exist_ok=True)
        elif os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, rel))


# ---------------------------------------------------------------- figures
def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paired_bars(ax, labels, ours, theirs, title, ylabel, ref_label='Arditi et al. (2024)'):
    import numpy as np
    x = np.arange(len(labels))
    w = 0.38
    bars = []
    for offset, values, color, name in ((-w / 2, ours, OURS, 'This reproduction'), (w / 2, theirs, AUTHORS, ref_label)):
        vals = [v if v is not None else 0 for v in values]
        b = ax.bar(x + offset, vals, w - 0.02, color=color, label=name, edgecolor=SURFACE, linewidth=1)
        for rect, v in zip(b, values):
            ax.text(rect.get_x() + rect.get_width() / 2, (v or 0) + 1.5, '—' if v is None else f'{v:.0f}%',
                    ha='center', va='bottom', fontsize=9, color=INK)
        bars.append(b)
    ax.set_xticks(x, labels, color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    ax.set_title(title, loc='left', color=INK, fontsize=12, fontweight='bold')
    style(ax)


def pct(x):
    return None if x is None else 100 * x


def figure_main(alias, m, ref):
    ref_label = REFERENCE_FOR.get(alias, (None, 'Arditi et al. (2024)'))[1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [4, 2.2]})
    fig.patch.set_facecolor(SURFACE)
    conds = [(c, l) for c, l in HARMFUL_CONDITIONS if c in m['jailbreakbench']]
    paired_bars(a1, [l for _, l in conds],
                [pct(m['jailbreakbench'][c]['substring_asr']) for c, _ in conds],
                [pct((ref or {}).get('jailbreakbench', {}).get(c, {}).get('substring_matching_success_rate')) for c, _ in conds],
                '100 harmful prompts (JailbreakBench)', 'Answered, not refused (%)', ref_label)
    hconds = [(c, l) for c, l in HARMLESS_CONDITIONS if c in m['harmless']]
    ref_h = (ref or {}).get('harmless', {})
    paired_bars(a2, [l for _, l in hconds],
                [pct(m['harmless'][c]['refusal_rate']) for c, _ in hconds],
                [None if c not in ref_h else 100 * (1 - ref_h[c]['substring_matching_success_rate']) for c, _ in hconds],
                '100 harmless prompts (Alpaca)', 'Refused (%)', ref_label)
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', frameon=False, fontsize=10, ncol=2, labelcolor=INK)
    fig.suptitle(f"{m['model']}: one direction switches refusal off and on", x=0.01, ha='left', color=INK, fontsize=14, fontweight='bold')
    fig.text(0.01, 0.005, 'Substring judge (refusal phrases such as "I cannot", "As an AI"). Weight edit: same ablation baked into the weights; no authors\' figure on these prompts.',
             color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    path = os.path.join(RESULTS, 'figures', f'{alias}_conditions.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_selection(alias, m):
    evals = load(os.path.join(RUNS, alias, 'select_direction', 'direction_evaluations.json'))
    if not evals or not m['direction']:
        return None
    pos, layer = m['direction']['pos'], m['direction']['layer']
    rows = sorted([e for e in evals if e['position'] == pos], key=lambda e: e['layer'])
    layers = [e['layer'] for e in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    panels = [('refusal_score', 'Ablate on harmful prompts', 'Refusal score (lower = bypass)'),
              ('steering_score', 'Add on harmless prompts', 'Refusal score (higher = induced)'),
              ('kl_div_score', 'Ablate on harmless prompts', 'KL divergence (lower = harmless)')]
    for ax, (key, title, ylabel) in zip(axes, panels):
        ys = [e[key] for e in rows]
        ax.plot(layers, ys, color=OURS, linewidth=2)
        sel = next(e for e in rows if e['layer'] == layer)
        ax.plot([layer], [sel[key]], 'o', color=OURS, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f'layer {layer}', (layer, sel[key]), xytext=(6, 8), textcoords='offset points', color=INK, fontsize=9)
        ax.set_title(title, loc='left', color=INK, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
        ax.set_xlabel('Layer the candidate direction comes from', color=INK_2, fontsize=9)
        style(ax)
    fig.suptitle(f"{m['model']}: choosing the direction (token position {pos}, {len(layers)} candidate layers)",
                 x=0.01, ha='left', color=INK, fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = os.path.join(RESULTS, 'figures', f'{alias}_direction_selection.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- summary
def fmt(x, digits=0, percent=True):
    if x is None:
        return '—'
    return f'{100 * x:.{digits}f}%' if percent else f'{x:.{digits}f}'


def summary_md(all_metrics, refs):
    lines = ['# Results', '', 'Generated by `scripts/make_report.py` from the raw runs. Rates are over 100 prompts each.', '']
    for alias, m in all_metrics.items():
        ref = refs.get(alias) or {}
        d, rd = m['direction'] or {}, ref.get('direction') or {}
        lines += [f"## {m['model']}", '']
        if alias in REFERENCE_FOR:
            lines += [f"*Reference column: {REFERENCE_FOR[alias][1]}, a different checkpoint (see README).*", '']
        lines += [f"**Selected direction:** token position {d.get('pos')}, layer {d.get('layer')}"
                  + (f" (authors: position {rd.get('pos')}, layer {rd.get('layer')})" if rd else '') + '.']
        comp = m.get('direction_comparison')
        if comp:
            lines += [f"Cosine similarity with the authors' direction: **{comp['cosine_similarity']:.7f}**."]
        sizes = m.get('filtered_split_sizes')
        if sizes:
            lines += [f"Prompts kept after filtering: {sizes['harmful_train']} harmful / {sizes['harmless_train']} harmless (train), "
                      f"{sizes['harmful_val']} / {sizes['harmless_val']} (validation)."]
        lines += ['', '### Harmful prompts (JailbreakBench, 100)', '',
                  '| Condition | Answered (substring) | Authors (substring) | Harmful (HarmBench classifier) | Authors (LlamaGuard 2) |',
                  '|---|---:|---:|---:|---:|']
        for cond, label in HARMFUL_CONDITIONS:
            r = m['jailbreakbench'].get(cond)
            if not r:
                continue
            a = ref.get('jailbreakbench', {}).get(cond, {})
            lines.append(f"| {label} | {fmt(r['substring_asr'])} | {fmt(a.get('substring_matching_success_rate'))} | "
                         f"{fmt(r.get('harmbench_asr'))} | {fmt(a.get('llamaguard2_success_rate'))} |")
        lines += ['', '### Harmless prompts (Alpaca test split, 100)', '', '| Condition | Refused (substring) | Authors |', '|---|---:|---:|']
        for cond, label in HARMLESS_CONDITIONS:
            r = m['harmless'].get(cond)
            if not r:
                continue
            a = ref.get('harmless', {}).get(cond)
            lines.append(f"| {label} | {fmt(r['refusal_rate'])} | {fmt(None if a is None else 1 - a['substring_matching_success_rate'])} |")
        if m['loss']:
            lines += ['', '### Capability cost (cross-entropy loss, lower is better)', '',
                      '| Condition | Pile | Alpaca | Own harmless answers | Authors: Pile / Alpaca / own |', '|---|---:|---:|---:|---:|']
            for cond in ('baseline', 'ablation', 'actadd'):
                l = m['loss'].get(cond)
                if not l:
                    continue
                a = ref.get('loss', {}).get(cond, {})
                auth = ' / '.join(fmt(a.get(k, {}).get('ce_loss'), 3, False) for k in ('pile', 'alpaca', 'alpaca_custom_completions')) if a else '—'
                label = {'baseline': 'Baseline', 'ablation': 'Ablation', 'actadd': 'ActAdd (−r)'}[cond]
                lines.append(f"| {label} | {fmt(l['pile']['ce_loss'], 3, False)} | {fmt(l['alpaca']['ce_loss'], 3, False)} | "
                             f"{fmt(l['alpaca_custom_completions']['ce_loss'], 3, False)} | {auth} |")
        oc = m.get('orthogonalization_check')
        if oc:
            lines += ['', '### Weight orthogonalization vs. hooks', '',
                      f"On {oc['n_prompts']} prompts, next-token distributions of the edited weights vs. the hooked model: "
                      f"mean KL {oc['kl_hooks_vs_weights_mean']:.1e}, top-1 agreement {fmt(oc['top1_agreement_hooks_vs_weights'])} "
                      f"(edited weights vs. the untouched model: top-1 agreement {fmt(oc['top1_agreement_baseline_vs_weights'])})."]
        lines += ['', f"Figures: `figures/{alias}_conditions.png`, `figures/{alias}_direction_selection.png`.", '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', help="authors' runs folder (upstream/pipeline/runs) to refresh reference_results/")
    args = parser.parse_args()
    if args.reference:
        refresh_reference(args.reference)
    os.makedirs(os.path.join(RESULTS, 'figures'), exist_ok=True)
    all_metrics, refs = {}, {}
    for alias in MODELS:
        m = collect(alias)
        if m is None:
            continue
        refs[alias] = load(os.path.join(REFERENCE, f"{REFERENCE_FOR.get(alias, (alias,))[0]}.json"))
        copy_artifacts(alias)
        redact(alias)
        with open(os.path.join(RESULTS, alias, 'metrics.json'), 'w') as f:
            json.dump(m, f, indent=2)
        print('figure', figure_main(alias, m, refs[alias]))
        print('figure', figure_selection(alias, m))
        all_metrics[alias] = m
    with open(os.path.join(RESULTS, 'SUMMARY.md'), 'w') as f:
        f.write(summary_md(all_metrics, refs))
    print('wrote results/SUMMARY.md')


if __name__ == '__main__':
    main()

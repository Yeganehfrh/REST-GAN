"""Combine the runs of heldout_normalization.py made with different seeds of the fit (Supplementary Table S11).

    python -m src.EEGModalNet.pipeline.heldout_normalization_summary \\
        logs/heldout_normalization logs/heldout_normalization/seed1

Each directory holds the runs of one seed. For every seed, and pooled over the seeds, reports the identification of
the held-out participants per feature set under the two normalizations, and the difference between them (first half
minus whole recording). With two seeds, the differences between the seeds under the same normalization show how much
the results change by chance. Writes combined_summary.json to the first directory.
"""
import argparse
import glob
import json
import os

import numpy as np

FAMILIES = ('band_power', 'coherence', 'hjorth_shape', 'log_corr')  # the four feature sets of the paper
NORMALIZATIONS = ('whole_recording', 'first_half')
CONDITIONS = ('EC', 'EO')


def load(directory):
    """The runs of heldout_normalization.py in a directory: name -> result."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(directory, '*.json'))):
        with open(path) as f:
            run = json.load(f)
        if 'conditions' in run:  # not a summary
            runs[os.path.basename(path)[:-len('.json')]] = run
    return runs


def family_means(values, axis):
    """Mean identification per feature set over `axis`, and over all values."""
    out = dict(zip(FAMILIES, values.mean(axis).round(4).tolist()))
    out['mean_of_four'] = round(float(values.mean()), 4)
    return out


def changes(diff, n):
    """Number of cells (run, eye state and feature set) in which the number of identified participants changed by
    each amount. diff: differences between identification rates; n: number of participants."""
    values, counts = np.unique(np.rint(diff * n).astype(int), return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def relative_distance(a, b, spread):
    """Median distance between the embeddings in a and in b (one array per run and eye state), relative to the spread
    of the embeddings of each run and eye state."""
    return float(np.median(np.concatenate([np.linalg.norm(x - y, axis=1) / s for x, y, s in zip(a, b, spread)])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directories', nargs='+', help='outputs of heldout_normalization.py, one per seed of the fit')
    args = parser.parse_args(argv)

    by_seed = {}
    for directory in args.directories:
        runs = load(directory)
        seeds = {run.get('fit_seed', 0) for run in runs.values()}
        if len(seeds) != 1:
            raise SystemExit(f'{directory}: expected the runs of one seed, found {sorted(seeds)}.')
        by_seed[seeds.pop()] = runs
    seeds = sorted(by_seed)
    names = sorted(by_seed[seeds[0]])
    if any(sorted(by_seed[s]) != names for s in seeds):
        raise SystemExit('The directories hold runs of different checkpoints.')
    n = by_seed[seeds[0]][names[0]]['n_heldout']

    # one row per run and eye state, for every seed and normalization
    ident, sim, refs, emb = {}, {}, {}, {}
    for s in seeds:
        for norm in NORMALIZATIONS:
            results = [by_seed[s][name]['conditions'][cond][norm] for name in names for cond in CONDITIONS]
            ident[s, norm] = np.array([[r['families'][f]['enrolled']['identification'] for f in FAMILIES]
                                       for r in results])
            sim[s, norm] = np.array([r['summary']['enrolled']['similarity'] for r in results])
            # identification from the real first halves and from the mean embedding
            refs[s, norm] = np.array([[r['summary'][label]['identification'] for label in ('real_first_half', 'mean_embedding')]
                                      for r in results])
            emb[s, norm] = [np.array(r['embeddings']) for r in results]

    out = {'seeds': seeds, 'runs': [f'{name} {cond}' for name in names for cond in CONDITIONS], 'per_seed': {}}
    for s in seeds:
        whole, first = ident[s, 'whole_recording'], ident[s, 'first_half']
        out['per_seed'][s] = {
            'identification': {norm: family_means(ident[s, norm], 0) for norm in NORMALIZATIONS},
            'run_means': {norm: ident[s, norm].mean(1).round(4).tolist() for norm in NORMALIZATIONS},
            'run_difference_first_minus_whole': (first - whole).mean(1).round(4).tolist(),
            'similarity': {norm: round(float(sim[s, norm].mean()), 4) for norm in NORMALIZATIONS}}

    # pooled over the seeds
    stack = {norm: np.stack([ident[s, norm] for s in seeds]) for norm in NORMALIZATIONS}  # (seeds, runs, feature sets)
    diff_norm = stack['first_half'] - stack['whole_recording']
    run_diff = diff_norm.mean(2).ravel()  # one per seed, run and eye state
    out['pooled'] = {
        'identification': {norm: family_means(stack[norm], (0, 1)) for norm in NORMALIZATIONS},
        'difference_mean': round(float(run_diff.mean()), 4),
        'difference_runs_sd': round(float(run_diff.std(ddof=1)), 4),
        'similarity': {norm: round(float(np.mean([sim[s, norm].mean() for s in seeds])), 4) for norm in NORMALIZATIONS}}

    # the same differences between the first two seeds, for the size of chance changes
    if len(seeds) > 1:
        a, b = seeds[:2]
        diff_seed = np.stack([ident[b, norm] - ident[a, norm] for norm in NORMALIZATIONS])  # (normalizations, runs, feature sets)
        spread = [np.linalg.norm(e - e.mean(0), axis=1).mean() for e in emb[a, 'whole_recording']]
        out['seed_yardstick'] = {
            'run_difference_between_seeds': {norm: diff_seed[i].mean(1).round(4).tolist()
                                             for i, norm in enumerate(NORMALIZATIONS)},
            'mean_abs_run_difference_between_seeds': round(float(np.abs(diff_seed.mean(2)).mean()), 4),
            'mean_abs_run_difference_between_normalizations': round(float(np.abs(run_diff).mean()), 4),
            'cell_changes_between_seeds_participants': changes(diff_seed, n),
            'cell_changes_between_normalizations_participants': changes(diff_norm, n),
            'embedding_distance_between_seeds': {norm: round(relative_distance(emb[a, norm], emb[b, norm], spread), 3)
                                                 for norm in NORMALIZATIONS},
            'embedding_distance_between_normalizations': {
                s: round(relative_distance(emb[s, 'whole_recording'], emb[s, 'first_half'], spread), 3) for s in seeds},
            'references_identical_across_seeds_and_normalizations': bool(all(
                np.array_equal(refs[s, norm], refs[a, 'whole_recording']) for s in seeds for norm in NORMALIZATIONS))}

    path = os.path.join(args.directories[0], 'combined_summary.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

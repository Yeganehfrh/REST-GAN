"""Fit and identify the held-out participants under two normalizations of their recordings (Supplementary Section S6).

Run from the repository root (a CPU is enough):

    python -m src.EEGModalNet.pipeline.heldout_normalization --out logs/heldout_normalization \\
        logs/main_s1_epoch_100.pt logs/main_s2_epoch_100.pt logs/main_s3_epoch_100.pt

In evaluate.py, each channel is z-scored with the mean and SD of the whole recording before the recording is split
into halves. Here the embeddings of the held-out participants are fitted to the first halves twice: once with this
normalization, and once with each channel z-scored with the mean and SD of the first half alone. The generated
recordings are then compared with the second halves as in evaluate.py.

Writes <run>.json per checkpoint and summary.json (identification averaged over the checkpoints and eye states) to
--out. --fit-seed sets the seed of the fit (evaluate.py uses 0); heldout_normalization_summary.py combines the
outputs of several seeds.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .enrol_external import families
from ...EEGModalNet.data.lemon import load_data
from ...EEGModalNet.evaluation import SECOND_ORDER, identification, mismatched_similarity, frechet_distance
from ...EEGModalNet.evaluation.enrolment import fit_embeddings
from ...EEGModalNet.evaluation.models import (load_checkpoint, checkpoint_name, run_config, preprocessing_of,
                                              line_noise_of, generate_with_embeddings)
from ...EEGModalNet.preprocessing.preprocessing import zscore_recordings

CONDITIONS = ('EC', 'EO')
NORMALIZATIONS = ('whole_recording', 'first_half')
SOURCES = ('enrolled', 'mean_embedding', 'real_first_half')
SEG_LEN = 512  # 4 s at 128 Hz
CLIP = 20.0  # SD, as in the preprocessing


def load_recordings(path, checkpoint):
    """The recordings as evaluate.py loads them (filtered, z-scored over the whole recording and clipped), and the same
    recordings only filtered. Both (recordings, channels, time), eyes closed then eyes open."""
    filter_first, block_len = preprocessing_of(checkpoint)
    options = dict(channels='all', n_subjects=202, condition='both', exclude_sub_ids=None, highpass=True,
                   remove_line_noise=line_noise_of(checkpoint), filter_first=filter_first, block_len=block_len)
    data = load_data(path, preprocess=True, **options)
    normalized = data['x'].numpy()
    filtered = load_data(path, preprocess=False, **options)['x'].numpy().astype(np.float64)
    # z-scoring the filtered recordings must give the data of evaluate.py
    error = float(np.abs(zscore_recordings(filtered, clip=CLIP) - normalized).max())
    print(f'z-scored filtered recordings vs evaluate.py: largest difference {error:.2e}', flush=True)
    if error > 1e-3:
        raise SystemExit('The filtered recordings do not reproduce the preprocessing of evaluate.py.')
    return data['subjects'], normalized, filtered


def zscore_first_half(x, n, clip=CLIP):
    """Z-score each recording and channel with the mean and SD of its first n samples, then clip at `clip` SD.
    x: (recordings, channels, time). Returns the data and the share of clipped samples."""
    mean, sd = x[..., :n].mean(-1, keepdims=True), x[..., :n].std(-1, keepdims=True)
    z = (x - mean) / np.where(sd == 0, 1.0, sd)
    return np.clip(z, -clip, clip), float((np.abs(z) >= clip).mean())


def enrol(model, checkpoint, reference, first_halves, state, n_seg, seed, fit_seed, steps, batch):
    """As ModelSource.enrol in evaluate.py, with the seed of the fit as an argument. Returns the recordings generated
    from the fitted embeddings and from the mean embedding, the embeddings and the final losses."""
    emb, loss = fit_embeddings(checkpoint, first_halves, state, steps=steps, batch=batch, seed=fit_seed, model=model,
                               reference=reference)
    mean_emb = model.generator.sub_emb.weight.detach().mean(0).numpy()
    return (generate_with_embeddings(model, emb, state, n_seg, seed),
            generate_with_embeddings(model, np.tile(mean_emb, (len(emb), 1)), state, n_seg, seed + 2), emb, loss)


def compare(second_halves, sources):
    """Identification and similarity of every source against the second halves, per feature set and as the mean over
    the four feature sets of the paper. second_halves and the sources: feature sets as returned by `families`."""
    res = {}
    for fam, target in second_halves.items():
        res[fam] = {}
        for label, feats in sources.items():
            top1, sim = identification(target, feats[fam])
            res[fam][label] = {'identification': top1, 'similarity': sim,
                               'mismatched_similarity': mismatched_similarity(target, feats[fam]),
                               'fd': frechet_distance(target, feats[fam])}
    summary = {label: {m: float(np.mean([res[f][label][m] for f in SECOND_ORDER])) for m in ('identification', 'similarity')}
               for label in sources}
    return res, summary


def run_checkpoint(checkpoint, recordings, args):
    """Fit and identify the held-out participants with one checkpoint, under both normalizations."""
    start = time.time()
    subjects, normalized, filtered = recordings
    n = len(subjects)
    n_seg = filtered.shape[-1] // SEG_LEN
    half = n_seg // 2
    cfg = run_config(checkpoint, subjects, args.heldout_split)
    index = {s: i for i, s in enumerate(subjects)}
    held_rows = [index[s] for s in cfg['heldout']]
    if args.max_participants:
        held_rows = held_rows[:args.max_participants]
    model = load_checkpoint(checkpoint)
    if model.subject_cond == 'encoder':
        raise SystemExit(f'{checkpoint}: the embeddings of this model are not fitted (see evaluate.py).')
    reference = torch.load(checkpoint, map_location='cpu', weights_only=True).get('spectral_reference')
    if reference is None:
        raise SystemExit(f'{checkpoint} has no reference level of the spectral loss.')

    run = {'checkpoint': checkpoint, 'n_heldout': len(held_rows), 'enrol_steps': args.enrol_steps,
           'enrol_batch': args.enrol_batch, 'fit_seed': args.fit_seed, 'clip_sd': CLIP, 'conditions': {}}
    for state, cond in enumerate(CONDITIONS):
        gen_state = 0 if cfg['no_state_cond'] else state
        rows = slice(state * n, (state + 1) * n)
        whole = normalized[rows][held_rows][:, :, :n_seg * SEG_LEN]
        block = filtered[rows][held_rows][:, :, :n_seg * SEG_LEN]
        # SD of the first half relative to that of the whole recording, per recording and channel
        ratio = block[..., :half * SEG_LEN].std(-1) / block.std(-1)
        out = {'sd_ratio_first_over_whole': {'median': float(np.median(ratio)), 'p5': float(np.percentile(ratio, 5)),
                                             'p95': float(np.percentile(ratio, 95))}}
        for norm in NORMALIZATIONS:
            if norm == 'whole_recording':  # the data of evaluate.py
                z, clipped = whole, float((np.abs(whole) >= CLIP - 1e-6).mean())
            else:
                z, clipped = zscore_first_half(block, half * SEG_LEN)
            # cut into segments: (segments, time, channels) per recording
            recs = [r.reshape(r.shape[0], n_seg, SEG_LEN).transpose(1, 2, 0).astype(np.float32) for r in z]
            first, second = [r[:half] for r in recs], [r[half:] for r in recs]
            enrolled, from_mean, emb, loss = enrol(model, checkpoint, reference, first, gen_state, half, 7 + state,
                                                   args.fit_seed, args.enrol_steps, args.enrol_batch)
            res, summary = compare(families(second), {'enrolled': families(enrolled),
                                                      'mean_embedding': families(from_mean),
                                                      'real_first_half': families(first)})
            out[norm] = {'families': res, 'summary': summary, 'fit_loss_median': float(np.median(loss)),
                         'clipped_share': clipped, 'embeddings': emb.tolist()}
            print(f'{checkpoint_name(checkpoint)} {cond} {norm}: identification '
                  + ', '.join(f"{f} {res[f]['enrolled']['identification']:.3f}" for f in SECOND_ORDER)
                  + f" (real first halves {summary['real_first_half']['identification']:.3f})"
                  + f' | {time.time() - start:.0f} s', flush=True)
        # distance between the embeddings fitted after the two normalizations, relative to their spread
        e_whole, e_first = (np.array(out[norm]['embeddings']) for norm in NORMALIZATIONS)
        spread = np.linalg.norm(e_whole - e_whole.mean(0), axis=1).mean()
        out['embedding_change'] = {
            'median_relative_distance': float(np.median(np.linalg.norm(e_first - e_whole, axis=1) / spread))}
        run['conditions'][cond] = out
    return run


def summarise(runs):
    """Identification per feature set and its mean over the four, averaged over the checkpoints and eye states."""
    summary = {}
    for norm in NORMALIZATIONS:
        summary[norm] = {}
        for fam in SECOND_ORDER + ('mean_of_four',):
            values = {label: [] for label in SOURCES}
            for run in runs:
                for cond in CONDITIONS:
                    result = run['conditions'][cond][norm]
                    for label in SOURCES:
                        values[label].append(result['summary'][label]['identification'] if fam == 'mean_of_four'
                                             else result['families'][fam][label]['identification'])
            summary[norm][fam] = {label: float(np.mean(v)) for label, v in values.items()}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoints', nargs='+', help='checkpoints (.pt) of the training seeds of one model')
    parser.add_argument('--data-path', default='data/LEMON_DATA/EC_ch-8_sf-128.nc5')
    parser.add_argument('--heldout-split', default='splits/lemon_heldout40.json',
                        help='used only when the checkpoint has no .config.json next to it')
    parser.add_argument('--enrol-steps', type=int, default=150)
    parser.add_argument('--enrol-batch', type=int, default=32, help='generated segments per participant and step')
    parser.add_argument('--fit-seed', type=int, default=0, help='seed of the fit (evaluate.py uses 0)')
    parser.add_argument('--max-participants', type=int, default=None, help='smoke tests: use a subset')
    parser.add_argument('--out', default='logs/heldout_normalization')
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    recordings, runs = {}, []
    for checkpoint in args.checkpoints:
        # the recordings are loaded once per preprocessing
        key = preprocessing_of(checkpoint), line_noise_of(checkpoint)
        if key not in recordings:
            recordings[key] = load_recordings(args.data_path, checkpoint)
        run = run_checkpoint(checkpoint, recordings[key], args)
        with open(os.path.join(args.out, checkpoint_name(checkpoint) + '.json'), 'w') as f:
            json.dump(run, f, indent=1)
        runs.append(run)

    summary = summarise(runs)
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

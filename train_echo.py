#!/usr/bin/env python3
"""ECHO five-label multilabel Random Forest, WAV-level evaluation.

Install: python -m pip install -r requirements.txt
Run beside manifest.csv: python train_echo.py
Or: python train_echo.py --data '/path/to/ECHO vibration library' --out models

CAVEAT: Original-source relatives may cross WAV splits. Metrics show performance
on held-out WAVs, NOT generalisation to independent physical sources.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_recall_fscore_support

LABELS = ['machine', 'machine_fault', 'ground_movement', 'impact', 'person']
EVENT_MAP = {
    'footsteps': ['person'], 'knock': ['impact'], 'glass': ['impact'],
    'washing': ['machine'], 'vacuum': ['machine'], 'normal': ['machine'],
    'fault': ['machine_fault'], 'tremor': ['ground_movement'],
    'fault-footsteps': ['machine_fault', 'person'],
    'normal-impact': ['machine', 'impact'],
    'fault-tremor': ['machine_fault', 'ground_movement'],
}
SR = 8000
WINDOW = SR
HOP = SR // 2
N_FFT = 512
STFT_HOP = 128
N_MELS = 40
N_MFCC = 20
SEED = 42
MIN_VALIDATION_POSITIVE_WAVS = 3
OBJECTIVE_WEIGHTS = (0.60, 0.25, 0.15)
FREQ_BANDS = [(0, 20), (20, 40), (40, 80), (80, 120), (120, 200),
              (200, 350), (350, 600), (600, 1000), (1000, 1600),
              (1600, 2400), (2400, 3200), (3200, 4000)]
PAIR_LABELS = list(itertools.combinations(LABELS, 2))
RF_CONFIGS = [
    {'n_estimators': 600, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'max_depth': None},
    {'n_estimators': 650, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': None},
    {'n_estimators': 700, 'min_samples_leaf': 2, 'max_features': 0.5, 'max_depth': 24},
    {'n_estimators': 800, 'min_samples_leaf': 3, 'max_features': 0.7, 'max_depth': 32},
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'models')
    p.add_argument('--train-mixtures', type=int, default=4000)
    p.add_argument('--validation-mixtures', type=int, default=1000)
    p.add_argument('--test-mixtures', type=int, default=1200)
    p.add_argument('--train-windows-per-class', type=int, default=350)
    p.add_argument('--seed', type=int, default=SEED)
    return p.parse_args()


def vector(labels):
    return np.array([int(k in labels) for k in LABELS], dtype=np.int8)


def source_group(row):
    lib, src = row['library'].lower(), row['source_file'].strip()
    if 'mimii' in lib:
        m = re.search(r'(fan/id_\d+)', src, flags=re.I)
        return 'mimii:' + m.group(1).lower() if m else 'mimii:' + src
    if 'insight' in lib or 'seis' in lib:
        m = re.search(r'(S\d+[a-z]?)', row['note'], flags=re.I)
        return 'seismic:' + m.group(1).lower() if m else 'seismic:' + src
    if 'esc-50' in lib:
        m = re.match(r'(\d+-\d+)-', Path(src).name)
        return 'esc50:' + m.group(1) if m else 'esc50:' + src
    return lib + ':' + src


def read_audio(path):
    x, fs = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) < 1e-8:
        raise ValueError(f'Silent or invalid WAV: {path}')
    if fs != SR:
        g = np.gcd(fs, SR)
        x = resample_poly(x, SR // g, fs // g).astype(np.float32)
    return x


def load_records(root):
    manifest = root / 'manifest.csv'
    if not manifest.is_file():
        raise FileNotFoundError(f'Manifest not found: {manifest}')
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    required = {'file', 'tier', 'event_class', 'library', 'source_file', 'note'}
    if not required.issubset(df):
        raise ValueError(f'Manifest missing columns: {sorted(required - set(df))}')
    seen, records, skipped = set(), [], []
    for _, r in df.iterrows():
        row = r.to_dict()
        rel = row['file'].strip()
        if not rel:
            skipped.append(f'Placeholder: {row["event_class"]}')
            continue
        if row['event_class'] not in EVENT_MAP:
            raise ValueError(f'Unrecognised event_class {row["event_class"]}: {rel}')
        if row['tier'].strip().lower() == 'mixed':
            skipped.append(f'Excluded pre-existing mix: {rel} (parents may leak)')
            continue
        path = root / rel
        if not path.is_file():
            skipped.append(f'Missing WAV: {rel}')
            continue
        with path.open('rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest in seen:
            raise ValueError(f'Exact duplicate WAV detected: {rel}')
        seen.add(digest)
        x = read_audio(path)
        if len(x) < WINDOW:
            skipped.append(f'Too short after resampling: {rel}')
            continue
        records.append({'file': rel, 'path': path, 'source_group': source_group(row),
                        'labels': EVENT_MAP[row['event_class']],
                        'event': row['event_class'], 'audio': x})
    if not records:
        raise RuntimeError('No valid recordings')
    print(f'Usable single-event WAV files: {len(records)}')
    for s in skipped:
        print('  NOTE:', s)
    return records, skipped


def allocate_counts(n):
    if n < 3:
        raise ValueError(f'Need at least 3 WAV files per raw type; found {n}.')
    val = max(1, round(n * 0.2))
    test = max(1, round(n * 0.2))
    while val + test >= n:
        if val >= test and val > 1:
            val -= 1
        else:
            test -= 1
    return n - val - test, val, test


def split_by_raw_type(records, seed):
    """WAV-level 60/20/20 within each raw event type, before any windowing.

    Related original sources may span splits; audited, never called independent.
    """
    rng = np.random.default_rng(seed)
    by_event = defaultdict(list)
    for rec in records:
        by_event[rec['event']].append(rec)
    result = {'train': [], 'validation': [], 'test': []}
    counts = {}
    for event in sorted(by_event):
        rs = sorted(by_event[event], key=lambda x: x['file'])
        indices = rng.permutation(len(rs))
        nt, nv, ne = allocate_counts(len(rs))
        for split, chosen in zip(result, (indices[:nt], indices[nt:nt+nv], indices[nt+nv:])):
            result[split].extend(rs[int(i)] for i in chosen)
        counts[event] = {'train': nt, 'validation': nv, 'test': ne}
    assert len(set(r['file'] for s in result.values() for r in s)) == len(records)
    return result, counts


def audit_splits(splits):
    source_map = defaultdict(lambda: defaultdict(list))
    for s, recs in splits.items():
        for r in recs:
            source_map[r['source_group']][s].append(r['file'])
    leakage = {group: dict(parts) for group, parts in source_map.items() if len(parts) > 1}
    by_class = {}
    for label in LABELS:
        by_class[label] = {
            split: {'wavs': sum(label in r['labels'] for r in recs),
                    'unique_original_groups': len({r['source_group'] for r in recs
                                                    if label in r['labels']})}
            for split, recs in splits.items()
        }
    print('\nWAV-level split coverage:')
    for label, row in by_class.items():
        print(' ', label, {k: v['wavs'] for k, v in row.items()})
    print(f'WARNING: {len(leakage)} original source groups appear across different WAV splits.')
    print('Results measure held-out WAV recognition, NOT held-out original-source generalisation.')
    return {'by_class': by_class, 'cross_split_original_sources': leakage,
            'warning': 'WAV-independent only; related physical/original sources may cross splits.'}


def windows(x):
    return [x[i:i+WINDOW] for i in range(0, len(x) - WINDOW + 1, HOP)]


def feature_dict(x):
    x = np.asarray(x, dtype=np.float32)
    eps = 1e-12
    magnitude = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=STFT_HOP))
    power = magnitude ** 2
    spectrum = power.mean(axis=1)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    total = spectrum.sum() + eps
    mel_power = librosa.feature.melspectrogram(S=power, sr=SR, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel_power + eps, ref=1.0)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc, width=9, mode='nearest')
    spectral_centroid = librosa.feature.spectral_centroid(S=magnitude, sr=SR)
    bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=SR)
    rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=SR)
    contrast = librosa.feature.spectral_contrast(S=magnitude, sr=SR, fmin=60.0)
    flatness = librosa.feature.spectral_flatness(S=power)
    frame_energy = librosa.feature.rms(y=x, frame_length=N_FFT, hop_length=STFT_HOP)[0]
    absx = np.abs(x)
    rms = np.sqrt(np.mean(x*x) + eps)
    out = {
        'mean': x.mean(), 'std': x.std(), 'variance': x.var(),
        'min': x.min(), 'max': x.max(), 'median': np.median(x),
        'abs_mean': absx.mean(), 'abs_median': np.median(absx),
        'abs_p90': np.percentile(absx, 90), 'abs_p99': np.percentile(absx, 99),
        'rms': rms, 'peak': absx.max(), 'crest_factor': absx.max() / (rms + eps),
        'zcr': np.mean(np.diff(np.signbit(x)) != 0),
        'impulse_fraction': np.mean(absx > 3 * rms),
        'skewness': np.mean(((x-x.mean())/(x.std()+eps))**3),
        'kurtosis': np.mean(((x-x.mean())/(x.std()+eps))**4),
        'frame_rms_std': frame_energy.std(),
        'frame_rms_max': frame_energy.max(),
        'frame_rms_delta_mean': np.mean(np.abs(np.diff(frame_energy))),
        'spectral_entropy': -np.sum((spectrum/total)*np.log(spectrum/total+eps)) / np.log(len(spectrum)),
        'dominant_frequency': freqs[np.argmax(spectrum)],
    }
    for lo, hi in FREQ_BANDS:
        mask = (freqs >= lo) & (freqs < hi if hi < SR / 2 else freqs <= hi)
        out[f'band_{lo}_{hi}_relative'] = spectrum[mask].sum() / total
        out[f'band_{lo}_{hi}_logenergy'] = np.log10(spectrum[mask].sum() + eps)
    for key, arr in [('mfcc', mfcc), ('mfcc_delta', delta), ('mel_db', mel_db),
                     ('contrast', contrast)]:
        for j in range(arr.shape[0]):
            out[f'{key}_{j:02d}_mean'] = arr[j].mean()
            out[f'{key}_{j:02d}_std'] = arr[j].std()
    for key, arr in [('centroid', spectral_centroid), ('bandwidth', bandwidth),
                     ('rolloff', rolloff), ('flatness', flatness)]:
        out[f'{key}_mean'] = arr.mean()
        out[f'{key}_std'] = arr.std()
    ans = {k: float(v) for k, v in out.items()}
    if not np.all(np.isfinite(list(ans.values()))):
        raise ValueError('Nonfinite signal features')
    return ans


def augment(x, rng):
    """Train-only augmentation; no gain/noise applied to val/test originals."""
    z = x.copy()
    shift = int(rng.integers(-int(0.08*SR), int(0.08*SR)+1))
    z = np.roll(z, shift)
    z *= float(10 ** (rng.uniform(-5, 5) / 20))
    z += rng.normal(0, float(rng.uniform(0.0001, 0.003) * (np.sqrt(np.mean(z*z))+1e-8)), z.shape)
    return z.astype(np.float32)


def make_singles(records, split, per_class, rng):
    """Train balances window counts by label; val/test retain all real WAV windows."""
    feats, targets, ids, kinds = [], [], [], []
    by_label = defaultdict(list)
    for r in records:
        for idx, w in enumerate(windows(r['audio'])):
            if split == 'train':
                for lab in r['labels']:
                    by_label[lab].append((r, idx, w))
            else:
                feats.append(feature_dict(w))
                targets.append(vector(r['labels']))
                ids.append('real:' + r['file'])
                kinds.append('real')
    if split == 'train':
        for lab in LABELS:
            pool = by_label[lab]
            if not pool:
                raise RuntimeError(f'No training windows for {lab}')
            chosen = rng.choice(len(pool), size=per_class, replace=len(pool)<per_class)
            for i in chosen:
                r, idx, w = pool[int(i)]
                feats.append(feature_dict(augment(w, rng)))
                targets.append(vector(r['labels']))
                ids.append(f'train_single:{lab}:{r["file"]}:{idx}:{len(ids)}')
                kinds.append('real_augmented')
    return feats, targets, ids, kinds


def rms_normalize(x):
    return x / max(float(np.sqrt(np.mean(x*x))), 1e-7)


def make_mixtures(records, amount, split, rng):
    """Equal number per unordered semantic pair, with unique WAV pairs where feasible.

    One 1-second synthetic scene = one evaluation unit. Reuse of parent WAVs is
    inevitable at these mixture counts and must not be mistaken for new source data.
    """
    groups = {lab: [r for r in records if lab in r['labels']] for lab in LABELS}
    if amount < len(PAIR_LABELS):
        raise ValueError('Need at least 10 mixtures to cover all pairs')
    counts = [amount // len(PAIR_LABELS)] * len(PAIR_LABELS)
    for i in range(amount % len(PAIR_LABELS)):
        counts[i] += 1
    features, targets, ids, kinds, reuse = [], [], [], [], {}
    for pair_idx, ((lab_a, lab_b), count) in enumerate(zip(PAIR_LABELS, counts)):
        choices = [(a,b) for a in groups[lab_a] for b in groups[lab_b]
                   if a['file'] != b['file']]
        if not choices:
            raise RuntimeError(f'Cannot mix {lab_a}+{lab_b} in {split}: no distinct parents')
        rng.shuffle(choices)
        reuse[f'{lab_a}+{lab_b}'] = {'unique_file_pairs': len(choices), 'requested_mixes': count}
        for j in range(count):
            a, b = choices[j % len(choices)]
            wa = windows(a['audio'])
            wb = windows(b['audio'])
            x = wa[int(rng.integers(len(wa)))].copy()
            y = wb[int(rng.integers(len(wb)))].copy()
            x, y = rms_normalize(x), rms_normalize(y)
            y = np.roll(y, int(rng.integers(-SR // 3, SR // 3 + 1)))
            delta_db = float(rng.uniform(-12, 12))
            mix = x + y * 10**(delta_db/20)
            mix = (0.8 * mix / max(0.8, float(np.max(np.abs(mix))))).astype(np.float32)
            # Pair labels are semantic presence; no manually assigned filename labels.
            features.append(feature_dict(mix))
            targets.append(vector((lab_a, lab_b)))
            ids.append(f'mix:{split}:{pair_idx}:{j}')
            kinds.append('synthetic')
    return features, targets, ids, kinds, reuse


def build_split(records, split, mixture_count, train_singles_count, seed):
    rng = np.random.default_rng(seed)
    fa, ya, ia, ka = make_singles(records, split, train_singles_count, rng)
    fb, yb, ib, kb, reuse = make_mixtures(records, mixture_count, split, rng)
    features = pd.DataFrame(fa + fb)
    labels = np.asarray(ya + yb, dtype=np.int8)
    return features, labels, np.asarray(ia + ib), np.asarray(ka + kb), reuse


def probabilities(model, X):
    raw = model.predict_proba(X)
    out = np.zeros((len(X), len(LABELS)), dtype=float)
    if not isinstance(raw, list):
        raise RuntimeError('Expected multi-output RandomForest probabilities')
    for k, class_probs in enumerate(raw):
        matches = np.flatnonzero(model.classes_[k] == 1)
        if len(matches):
            out[:, k] = class_probs[:, int(matches[0])]
    return out


def aggregate(scores, Y, ids, kinds):
    """One averaged prediction for every real WAV, or one per synthetic scene."""
    grouped = defaultdict(list)
    for idx, sid in enumerate(ids):
        grouped[str(sid)].append(idx)
    s_out, y_out, k_out = [], [], []
    for ix in grouped.values():
        assert np.all(Y[ix] == Y[ix[0]])
        s_out.append(scores[ix].mean(axis=0))
        y_out.append(Y[ix[0]])
        k_out.append(str(kinds[ix[0]]))
    return np.asarray(s_out), np.asarray(y_out), np.asarray(k_out)


def decide(scores, thresholds):
    pred = (scores >= thresholds).astype(np.int8)
    for i in range(len(pred)):
        active = np.flatnonzero(pred[i])
        if len(active) == 0:
            pred[i, int(np.argmax(scores[i]))] = 1
        elif len(active) > 2:
            keep = active[np.argsort(scores[i, active])[-2:]]
            pred[i] = 0
            pred[i, keep] = 1
    return pred


def objective(y, pred):
    a,b,c = OBJECTIVE_WEIGHTS
    return float(a*accuracy_score(y,pred) + b*f1_score(y,pred,average='micro',zero_division=0)
                 + c*f1_score(y,pred,average='macro',zero_division=0))


def tune(scores, y, validation_records):
    """Full-multilabel coordinate search; too-few positive WAVs => fixed 0.5."""
    pos = {lab: sum(lab in r['labels'] for r in validation_records) for lab in LABELS}
    allowed = [i for i,lab in enumerate(LABELS) if pos[lab] >= MIN_VALIDATION_POSITIVE_WAVS]
    thresholds = np.full(len(LABELS), 0.5, dtype=float)
    best = objective(y, decide(scores,thresholds))
    grid = np.round(np.arange(0.2, 0.801, 0.05), 2)
    for _ in range(5):
        changed = False
        for idx in allowed:
            value, local = thresholds[idx], best
            for point in grid:
                trial = thresholds.copy(); trial[idx] = point
                result = objective(y, decide(scores,trial))
                if result > local + 1e-10:
                    local, value = result, point
            if value != thresholds[idx]:
                thresholds[idx] = value; best = local; changed = True
        if not changed:
            break
    return thresholds, best, {'positive_validation_real_wavs': pos,
                              'tuned_labels': [LABELS[i] for i in allowed],
                              'fixed_labels': [lab for lab in LABELS if lab not in [LABELS[i] for i in allowed]]}


def evaluation(y, scores, thresholds):
    pred = decide(scores, thresholds)
    precision, recall, f1, support = precision_recall_fscore_support(y,pred,average=None,zero_division=0)
    return {'count': int(len(y)), 'exact_match': float(accuracy_score(y,pred)),
            'micro_f1': float(f1_score(y,pred,average='micro',zero_division=0)),
            'macro_f1': float(f1_score(y,pred,average='macro',zero_division=0)),
            'hamming_loss': float(hamming_loss(y,pred)),
            'per_class': {lab: {'precision':float(precision[i]), 'recall':float(recall[i]),
                                'f1':float(f1[i]),'support':int(support[i])}
                          for i,lab in enumerate(LABELS)}}


def main():
    args = parse_args()
    records, skipped = load_records(args.data)
    splits, split_counts = split_by_raw_type(records, args.seed)
    audit = audit_splits(splits)
    print('\nBuilding train and validation feature matrices (this may take a while)...', flush=True)
    train = build_split(splits['train'], 'train', args.train_mixtures, args.train_windows_per_class, args.seed+1)
    valid = build_split(splits['validation'], 'validation', args.validation_mixtures, args.train_windows_per_class, args.seed+2)
    columns = list(train[0].columns)
    if set(valid[0].columns) != set(columns):
        raise RuntimeError('Feature columns differ across splits')
    xt = train[0][columns].to_numpy(dtype=np.float32)
    yt = train[1]
    xv = valid[0][columns].to_numpy(dtype=np.float32)
    yv = valid[1]
    if not np.all(yt.sum(axis=0) > 0):
        raise RuntimeError('Some classes are missing from training')
    configs = []
    winner_config, winner_thresholds, winner_score = None, None, -np.inf
    for i, cfg in enumerate(RF_CONFIGS, start=1):
        print(f'Fitting candidate {i}/{len(RF_CONFIGS)}: {cfg}', flush=True)
        model = RandomForestClassifier(**cfg, random_state=args.seed, n_jobs=-1,
                                       class_weight='balanced_subsample')
        model.fit(xt,yt)
        vs, vy, _ = aggregate(probabilities(model,xv), yv, valid[2], valid[3])
        thresholds, score, threshold_info = tune(vs, vy, splits['validation'])
        configs.append({'configuration': cfg, 'validation_composite': score,
                        'thresholds': dict(zip(LABELS,thresholds.tolist())),
                        'threshold_audit': threshold_info})
        print(f'  recording-level validation score: {score:.4f}', flush=True)
        if score > winner_score:
            winner_score, winner_config, winner_thresholds = score, cfg, thresholds.copy()
        del model
    print('\nFREEZE: chosen configuration and thresholds. No test examined yet.', flush=True)
    # Refit is precommitted: chosen configuration on train + validation, thresholds unchanged.
    # Validation examples are included in fit only AFTER all selection decisions are frozen.
    print('Refitting selected RF on train + validation...', flush=True)
    xfit = np.vstack((xt,xv)); yfit = np.vstack((yt,yv))
    final = RandomForestClassifier(**winner_config, random_state=args.seed, n_jobs=-1,
                                   class_weight='balanced_subsample')
    final.fit(xfit,yfit)
    print('Preparing held-out test examples only now...', flush=True)
    test = build_split(splits['test'], 'test', args.test_mixtures,
                       args.train_windows_per_class, args.seed+3)
    xte = test[0][columns].to_numpy(dtype=np.float32)
    scores, truths, kinds = aggregate(probabilities(final,xte),test[1],test[2],test[3])
    reports = {}
    for name, mask in [('real_single_events', kinds=='real'),
                       ('synthetic_two_events',kinds=='synthetic')]:
        reports[name] = evaluation(truths[mask], scores[mask], winner_thresholds) if mask.any() else None
        print('\nTEST',name, json.dumps(reports[name],indent=2),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    artifact = {'model': final, 'labels': LABELS, 'thresholds':winner_thresholds,
                'feature_columns':columns, 'sample_rate':SR, 'window_seconds':1.0,
                'hop_seconds':0.5, 'feature_version':3,
                'aggregation':'mean_window_probabilities',
                'max_labels':2, 'fallback':'argmax_if_none',
                'refit_on_train_and_validation':True}
    joblib.dump(artifact, args.out/'echo_random_forest.joblib')
    report = {'workflow':'wav_split_60_20_20', 'seed':args.seed,
              'limitations':audit, 'split_by_raw_type':split_counts,
              'split_files':{s:[r['file'] for r in rows] for s,rows in splits.items()},
              'skipped':skipped, 'feature_count':len(columns),
              'train_single_windows_per_class':args.train_windows_per_class,
              'mixture_targets': {'train':args.train_mixtures,
                                  'validation':args.validation_mixtures,'test':args.test_mixtures},
              'mixture_file_pair_reuse': {'train':train[4], 'validation':valid[4], 'test':test[4]},
              'candidates':configs, 'winner_configuration':winner_config,
              'winner_validation_composite':winner_score,
              'final_thresholds':dict(zip(LABELS,winner_thresholds.tolist())),
              'refit_on_train_and_validation':True,
              'refit_note':'Thresholds tuned on pre-refit candidate may be miscalibrated after refit; test is not used to retune.',
              'test':reports,
              'interpretation':'Held-out WAV performance, NOT unseen physical source generalisation; synthetic test mixes reuse held-out parent WAVs.'}
    (args.out/'echo_training_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('\nSaved:',args.out/'echo_random_forest.joblib')
    print('Saved:',args.out/'echo_training_report.json')

if __name__=='__main__':
    main()

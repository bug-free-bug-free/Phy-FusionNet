#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

CHEST_RATE = 700
WRIST_RATES = {
    'ACC': 32,
    'BVP': 64,
    'EDA': 4,
    'TEMP': 4,
}
LABEL_MAP = {
    1: 'Baseline',
    2: 'Stress',
    3: 'Amusement',
}


def default_wesad_root() -> Path:
    script_path = Path(__file__).resolve()
    candidates = [
        script_path.parents[4] / 'wesad' / 'WESAD',
        Path.cwd() / 'wesad' / 'WESAD',
        Path.cwd() / 'WESAD',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def default_output_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'input' / 'dataset' / 'merged_data.csv'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert raw WESAD pickle files into a tabular CSV compatible with Phy-FusionNet.'
    )
    parser.add_argument('--wesad-root', type=Path, default=default_wesad_root(), help='Path to the WESAD subject folders.')
    parser.add_argument('--output', type=Path, default=default_output_path(), help='Output CSV path.')
    parser.add_argument('--window-sec', type=float, default=5.0, help='Sliding window size in seconds.')
    parser.add_argument('--stride-sec', type=float, default=2.5, help='Sliding window stride in seconds.')
    parser.add_argument('--purity-threshold', type=float, default=0.95, help='Minimum dominant-label purity for keeping a window.')
    return parser.parse_args()


def compute_stats(values: np.ndarray) -> dict[str, float]:
    series = np.asarray(values, dtype=np.float32).reshape(-1)
    if series.size == 0:
        return {
            'mean': np.nan,
            'std': np.nan,
            'min': np.nan,
            'max': np.nan,
            'median': np.nan,
            'iqr': np.nan,
            'rms': np.nan,
        }

    q1, q3 = np.quantile(series, [0.25, 0.75])
    return {
        'mean': float(np.mean(series)),
        'std': float(np.std(series)),
        'min': float(np.min(series)),
        'max': float(np.max(series)),
        'median': float(np.median(series)),
        'iqr': float(q3 - q1),
        'rms': float(np.sqrt(np.mean(np.square(series)))),
    }


def add_feature_block(record: dict[str, float | str], prefix: str, values: np.ndarray) -> None:
    for stat_name, stat_value in compute_stats(values).items():
        record[f'{prefix}_{stat_name}'] = stat_value


def dominant_label(window_labels: np.ndarray) -> tuple[int | None, float]:
    labels = np.asarray(window_labels).reshape(-1)
    values, counts = np.unique(labels, return_counts=True)
    if len(values) == 0:
        return None, 0.0
    dominant_index = int(np.argmax(counts))
    label = int(values[dominant_index])
    purity = float(counts[dominant_index] / len(labels))
    return label, purity


def slice_1d(signal: np.ndarray, start_sec: float, end_sec: float, sample_rate: int) -> np.ndarray:
    start_idx = int(round(start_sec * sample_rate))
    end_idx = int(round(end_sec * sample_rate))
    return np.asarray(signal[start_idx:end_idx]).reshape(-1)


def slice_2d_axis(signal: np.ndarray, start_sec: float, end_sec: float, sample_rate: int, axis: int) -> np.ndarray:
    start_idx = int(round(start_sec * sample_rate))
    end_idx = int(round(end_sec * sample_rate))
    return np.asarray(signal[start_idx:end_idx, axis]).reshape(-1)


def process_subject(subject_dir: Path, window_sec: float, stride_sec: float, purity_threshold: float) -> pd.DataFrame:
    subject_id = subject_dir.name
    pickle_path = subject_dir / f'{subject_id}.pkl'
    with pickle_path.open('rb') as handle:
        subject_data = pickle.load(handle, encoding='latin1')

    labels = np.asarray(subject_data['label']).reshape(-1)
    chest_signals = subject_data['signal']['chest']
    wrist_signals = subject_data['signal']['wrist']
    total_duration_sec = len(labels) / CHEST_RATE
    rows: list[dict[str, float | str]] = []

    start_sec = 0.0
    while start_sec + window_sec <= total_duration_sec:
        end_sec = start_sec + window_sec
        label_window = slice_1d(labels, start_sec, end_sec, CHEST_RATE)
        label_id, purity = dominant_label(label_window)
        if label_id not in LABEL_MAP or purity < purity_threshold:
            start_sec += stride_sec
            continue

        record: dict[str, float | str] = {
            'dataset_name': 'WESAD',
            'participant': subject_id,
            'category': LABEL_MAP[label_id],
            'rec_time': (pd.Timestamp('1970-01-01') + pd.to_timedelta(start_sec, unit='s')).isoformat(),
            'utc': float(start_sec),
        }

        chest_acc = np.asarray(chest_signals['ACC'])
        add_feature_block(record, 'chest_acc_x', slice_2d_axis(chest_acc, start_sec, end_sec, CHEST_RATE, 0))
        add_feature_block(record, 'chest_acc_y', slice_2d_axis(chest_acc, start_sec, end_sec, CHEST_RATE, 1))
        add_feature_block(record, 'chest_acc_z', slice_2d_axis(chest_acc, start_sec, end_sec, CHEST_RATE, 2))
        add_feature_block(record, 'chest_ecg', slice_1d(chest_signals['ECG'], start_sec, end_sec, CHEST_RATE))
        add_feature_block(record, 'chest_emg', slice_1d(chest_signals['EMG'], start_sec, end_sec, CHEST_RATE))
        add_feature_block(record, 'chest_eda', slice_1d(chest_signals['EDA'], start_sec, end_sec, CHEST_RATE))
        add_feature_block(record, 'chest_temp', slice_1d(chest_signals['Temp'], start_sec, end_sec, CHEST_RATE))
        add_feature_block(record, 'chest_resp', slice_1d(chest_signals['Resp'], start_sec, end_sec, CHEST_RATE))

        wrist_acc = np.asarray(wrist_signals['ACC'])
        add_feature_block(record, 'wrist_acc_x', slice_2d_axis(wrist_acc, start_sec, end_sec, WRIST_RATES['ACC'], 0))
        add_feature_block(record, 'wrist_acc_y', slice_2d_axis(wrist_acc, start_sec, end_sec, WRIST_RATES['ACC'], 1))
        add_feature_block(record, 'wrist_acc_z', slice_2d_axis(wrist_acc, start_sec, end_sec, WRIST_RATES['ACC'], 2))
        add_feature_block(record, 'wrist_bvp', slice_1d(wrist_signals['BVP'], start_sec, end_sec, WRIST_RATES['BVP']))
        add_feature_block(record, 'wrist_eda', slice_1d(wrist_signals['EDA'], start_sec, end_sec, WRIST_RATES['EDA']))
        add_feature_block(record, 'wrist_temp', slice_1d(wrist_signals['TEMP'], start_sec, end_sec, WRIST_RATES['TEMP']))

        rows.append(record)
        start_sec += stride_sec

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.insert(0, 'subject', subject_id)
    print(f'{subject_id}: kept {len(frame)} windows')
    return frame


def main() -> None:
    args = parse_args()
    wesad_root = args.wesad_root
    if not wesad_root.exists():
        raise FileNotFoundError(f'WESAD root not found: {wesad_root}')

    subject_dirs = sorted(path for path in wesad_root.iterdir() if path.is_dir() and path.name.startswith('S'))
    if not subject_dirs:
        raise FileNotFoundError(f'No subject folders found under: {wesad_root}')

    frames = [process_subject(path, args.window_sec, args.stride_sec, args.purity_threshold) for path in subject_dirs]
    merged = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    if merged.empty:
        raise ValueError('No windows were generated. Try lowering --purity-threshold or reducing --window-sec.')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)

    print(f'Wrote {len(merged)} rows and {len(merged.columns)} columns to {args.output}')
    print('Category counts:')
    print(merged['category'].value_counts().sort_index())


if __name__ == '__main__':
    main()

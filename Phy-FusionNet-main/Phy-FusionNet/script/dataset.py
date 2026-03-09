import os

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch.utils.data import DataLoader, Dataset


KNOWN_CATEGORY_ORDERS = [
    ['SD', 'FD', 'DD', 'HD', 'SAD', 'AD', 'ND'],
    ['Baseline', 'Stress', 'Amusement'],
    ['baseline', 'stress', 'amusement'],
]


def infer_category_mapping(categories):
    unique_categories = [cat for cat in pd.Series(categories).dropna().unique().tolist() if str(cat).strip()]
    unique_set = set(unique_categories)

    for ordered_categories in KNOWN_CATEGORY_ORDERS:
        if unique_set.issubset(set(ordered_categories)):
            return {name: idx for idx, name in enumerate([cat for cat in ordered_categories if cat in unique_set])}

    sorted_categories = sorted(unique_categories)
    return {name: idx for idx, name in enumerate(sorted_categories)}


eeg_features = [f'neband_delta-sensor-{i}' for i in range(1, 33)] + \
               [f'neband_theta-sensor-{i}' for i in range(1, 33)] + \
               [f'neband_alpha-sensor-{i}' for i in range(1, 33)] + \
               [f'neband_beta-sensor-{i}' for i in range(1, 33)] + \
               [f'neband_gamma-sensor-{i}' for i in range(1, 33)]

other_phys_features = [f'ne_ch{i}' for i in range(1, 33)]

time_features = ['rec_time', 'utc']

features_columns = eeg_features + other_phys_features


class EmotionDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def get_dataloaders(csv_path, batch_size=128, seed=42):
    print('Loading and processing data...')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Data file not found: {csv_path}')
    df = pd.read_csv(csv_path)

    if 'category' not in df.columns:
        raise KeyError("Input CSV must contain a 'category' column.")

    category_mapping = infer_category_mapping(df['category'])
    print(f'Inferred category mapping: {category_mapping}')

    original_rows = len(df)
    df = df[df['category'].isin(category_mapping.keys())].copy()
    print(f'Filtered for relevant categories: {len(df)} rows remaining from {original_rows}')

    df['label'] = df['category'].map(category_mapping)
    df = df.drop(columns=['dataset_name', 'participant', 'subject', 'category', 'Unnamed: 0'], errors='ignore')

    if 'rec_time' in df.columns:
        if pd.api.types.is_numeric_dtype(df['rec_time']):
            df['rec_time'] = pd.to_numeric(df['rec_time'], errors='coerce')
        else:
            df['rec_time'] = pd.to_datetime(df['rec_time'], errors='coerce').apply(lambda value: value.timestamp() if pd.notnull(value) else np.nan)
    if 'utc' in df.columns:
        df['utc'] = pd.to_numeric(df['utc'], errors='coerce')

    df.dropna(inplace=True)
    print(f'After dropping NaNs: {len(df)} rows remaining')

    if len(df) == 0:
        raise ValueError('No data remaining after initial processing.')

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if 'label' not in numeric_df.columns:
        raise ValueError('No numeric label column available after preprocessing.')
    x = numeric_df.drop('label', axis=1).values
    y = numeric_df['label'].values

    print('Splitting data into train, validation, and test sets...')
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)

    print('Standardizing features...')
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    print('Applying SMOTE to the training set...')
    smote_k_neighbors = min(5, pd.Series(y_train).value_counts().min() - 1)
    if smote_k_neighbors > 0:
        smote = SMOTE(random_state=seed, k_neighbors=smote_k_neighbors)
        x_train, y_train = smote.fit_resample(x_train, y_train)
        print('Class distribution after SMOTE:')
        print(pd.Series(y_train).value_counts())
    else:
        print('Skipping SMOTE due to insufficient samples in a minority class.')

    use_poly = False
    if use_poly:
        print('Generating quadratic polynomial features...')
        poly = PolynomialFeatures(degree=2, include_bias=False)
        x_train = poly.fit_transform(x_train)
        x_val = poly.transform(x_val)
        x_test = poly.transform(x_test)
        print(f'Feature dimension after polynomial expansion: {x_train.shape[1]}')
    else:
        print('Skipping polynomial features.')

    train_dataset = EmotionDataset(x_train, y_train)
    val_dataset = EmotionDataset(x_val, y_val)
    test_dataset = EmotionDataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f'Train loader: {len(train_loader)} batches of size {batch_size}')
    print(f'Validation loader: {len(val_loader)} batches')
    print(f'Test loader: {len(test_loader)} batches')

    input_dim = x_train.shape[1]
    return train_loader, val_loader, test_loader, input_dim, category_mapping

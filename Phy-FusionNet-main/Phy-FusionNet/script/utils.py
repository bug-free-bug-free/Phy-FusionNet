import datetime
import json
import os
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

try:
    from torch.amp import GradScaler, autocast as torch_autocast

    def autocast_context(device_type, dtype):
        return torch_autocast(device_type=device_type, dtype=dtype)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast as torch_autocast

    def autocast_context(device_type, dtype):
        if device_type != 'cuda':
            return nullcontext()
        return torch_autocast(dtype=dtype)


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum() if self.reduction == 'sum' else focal_loss


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except Exception:
                pass

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass


class ExperimentLogger:
    def __init__(self, out_dir, seed=42):
        self.out_dir = out_dir
        self.payload = {
            'timestamp': datetime.datetime.now().isoformat(),
            'seed': seed,
            'artifacts': {},
            'metrics': {},
            'config': {},
            'software': {},
            'hardware': {},
            'notes': [],
        }
        self._t0 = time.time()

    def set(self, key, value):
        self.payload[key] = value

    def put(self, section, key, value):
        if section not in self.payload:
            self.payload[section] = {}
        self.payload[section][key] = value

    def add_note(self, txt):
        self.payload.setdefault('notes', []).append(str(txt))

    def add_artifact(self, key, path):
        self.payload.setdefault('artifacts', {})[key] = path

    def finalize(self):
        self.payload['runtime_sec'] = round(time.time() - self._t0, 3)
        out = os.path.join(self.out_dir, 'experiment_summary.json')
        try:
            with open(out, 'w', encoding='utf-8') as file_obj:
                json.dump(self.payload, file_obj, ensure_ascii=False, indent=2)
            print(f'[ExperimentLogger] Summary saved -> {out}')
        except Exception as exc:
            print(f'[ExperimentLogger] Failed to save summary: {exc}')


def train_epoch(model, dataloader, criterion, optimizer, device, scaler, max_grad_norm=1.0):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for x_batch, y_batch in dataloader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            with autocast_context(device.type, torch.float16):
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        running_loss += loss.item() * x_batch.size(0)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

    total_samples = len(all_labels)
    epoch_loss = running_loss / total_samples if total_samples > 0 else 0
    epoch_acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return epoch_loss, epoch_acc, f1


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            running_loss += loss.item() * x_batch.size(0)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    total_samples = len(all_labels)
    epoch_loss = running_loss / total_samples if total_samples > 0 else 0
    epoch_acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return epoch_loss, epoch_acc, f1

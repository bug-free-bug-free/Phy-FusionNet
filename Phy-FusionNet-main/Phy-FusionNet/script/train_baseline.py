import datetime
import os
import platform
import random
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import optuna
import optuna.visualization as vis
import seaborn as sns
import torch
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.tensorboard import SummaryWriter

from dataset import get_dataloaders
from models import PhyFusionNet
from utils import ExperimentLogger, FocalLoss, GradScaler, _Tee, evaluate, train_epoch


def main():
    seed = 42
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    warnings.filterwarnings('ignore', category=UserWarning, message='.*nonzero.*')

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    physio_file = os.path.join(project_root, 'input', 'dataset', 'merged_data.csv')
    output_dir = os.path.join(project_root, 'experiment_output')
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    log_path = os.path.join(output_dir, 'experiment_console.log')
    sys_stdout = sys.stdout
    sys_stderr = sys.stderr
    try:
        log_fp = open(log_path, 'a', buffering=1, encoding='utf-8')
        sys.stdout = _Tee(sys.stdout, log_fp)
        sys.stderr = _Tee(sys.stderr, log_fp)
        print('\n' + '=' * 100)
        print(f'[{datetime.datetime.now().isoformat()}] Experiment logging started. Console tee -> {log_path}')
        print('=' * 100 + '\n')
    except Exception as exc:
        print(f'[LOG INIT WARNING] Failed to initialize tee logger: {exc}')

    exp_log = ExperimentLogger(output_dir, seed=seed)
    exp_log.put('software', 'python', sys.version)
    exp_log.put('software', 'numpy', np.__version__)
    exp_log.put('software', 'torch', torch.__version__)
    exp_log.put('software', 'optuna', optuna.__version__)
    try:
        import pandas as pd

        exp_log.put('software', 'pandas', pd.__version__)
    except Exception:
        pass
    exp_log.put('hardware', 'platform', platform.platform())

    batch_size = 128
    train_loader, val_loader, test_loader, input_dim, category_mapping = get_dataloaders(
        physio_file,
        batch_size=batch_size,
        seed=seed,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    exp_log.put('hardware', 'device', str(device))

    criterion = FocalLoss(alpha=1, gamma=2, reduction='mean').to(device)
    exp_log.put('config', 'loss_function', {'type': 'FocalLoss', 'alpha': 1, 'gamma': 2})

    scaler = GradScaler() if device.type == 'cuda' else None

    def objective(trial):
        embed_dim = trial.suggest_categorical('embed_dim', [128, 256])
        memory_dim = trial.suggest_categorical('memory_dim', [128, 256])
        num_heads_options = [head for head in [4, 8] if embed_dim % head == 0 and memory_dim % head == 0]
        if not num_heads_options:
            raise optuna.exceptions.TrialPruned('No valid head count for selected dims.')
        num_heads = trial.suggest_categorical('num_heads', num_heads_options)
        num_layers = trial.suggest_categorical('num_layers', [1, 2])
        dropout = trial.suggest_float('dropout', 0.2, 0.5)
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-4, log=True)
        focal_gamma = trial.suggest_float('focal_gamma', 1.5, 3.0)

        model_trial = PhyFusionNet(
            input_dim=input_dim,
            embed_dim=embed_dim,
            memory_dim=memory_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            num_classes=len(category_mapping),
            dropout=dropout,
            memory_capacity=20,
        ).to(device)

        criterion_trial = FocalLoss(alpha=1, gamma=focal_gamma).to(device)
        optimizer_trial = optim.AdamW(model_trial.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler_trial = optim.lr_scheduler.ReduceLROnPlateau(optimizer_trial, mode='max', factor=0.2, patience=5)
        scaler_trial = GradScaler() if device.type == 'cuda' else None

        num_epochs_trial = 30
        best_val_f1_trial = 0.0
        patience_trial = 7
        counter_trial = 0

        for epoch in range(num_epochs_trial):
            train_epoch(model_trial, train_loader, criterion_trial, optimizer_trial, device, scaler_trial)
            _, _, val_f1_trial = evaluate(model_trial, val_loader, criterion_trial, device)
            scheduler_trial.step(val_f1_trial)
            trial.report(val_f1_trial, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            if val_f1_trial > best_val_f1_trial:
                best_val_f1_trial = val_f1_trial
                counter_trial = 0
            else:
                counter_trial += 1
                if counter_trial >= patience_trial:
                    break
        return best_val_f1_trial

    print('\n--- Starting Optuna Hyperparameter Optimization ---')
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=10, timeout=3600)

    try:
        best_trial = study.best_trial
    except ValueError:
        best_trial = None

    if best_trial:
        print('\nOptuna Optimization Finished.')
        print(f'Best Trial: {best_trial.number}, Best Validation F1-Score: {best_trial.value:.4f}')
        print('Best Hyperparameters:', best_trial.params)
        exp_log.put('optuna', 'best_params', best_trial.params)
        exp_log.put('optuna', 'best_val_f1', best_trial.value)
        try:
            vis.plot_optimization_history(study).write_image(os.path.join(output_dir, 'optuna_history.png'))
            vis.plot_param_importances(study).write_image(os.path.join(output_dir, 'optuna_importance.png'))
            exp_log.add_artifact('optuna_plots', output_dir)
        except Exception as exc:
            print(f'Could not generate Optuna visualization charts: {exc}')
    else:
        print('Optuna found no successful trials, will use default parameters.')
        best_params = {
            'embed_dim': 256,
            'memory_dim': 256,
            'num_heads': 8,
            'num_layers': 2,
            'dropout': 0.4,
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'focal_gamma': 2.0,
        }
        exp_log.put('optuna', 'status', 'Failed, using default params.')
        exp_log.put('optuna', 'best_params', best_params)

    print('\n--- Starting final model training with best hyperparameters ---')
    final_params = best_trial.params if best_trial else best_params
    final_model = PhyFusionNet(
        input_dim=input_dim,
        num_classes=len(category_mapping),
        embed_dim=final_params['embed_dim'],
        memory_dim=final_params['memory_dim'],
        num_heads=final_params['num_heads'],
        num_layers=final_params['num_layers'],
        dropout=final_params['dropout'],
        memory_capacity=20,
    ).to(device)

    final_criterion = FocalLoss(alpha=1, gamma=final_params['focal_gamma']).to(device)
    final_optimizer = optim.AdamW(final_model.parameters(), lr=final_params['learning_rate'], weight_decay=final_params['weight_decay'])
    final_scheduler = optim.lr_scheduler.ReduceLROnPlateau(final_optimizer, mode='max', factor=0.2, patience=10, verbose=True)

    num_epochs_final = 100
    patience_final = 15
    best_val_f1_final = 0.0
    counter_final = 0
    final_model_path = os.path.join(output_dir, 'final_best_model.pth')
    writer_final = SummaryWriter(os.path.join(output_dir, 'runs/final_training'))

    for epoch in range(num_epochs_final):
        train_loss, train_acc, train_f1 = train_epoch(final_model, train_loader, final_criterion, final_optimizer, device, scaler)
        val_loss, val_acc, val_f1 = evaluate(final_model, val_loader, final_criterion, device)

        print(
            f'Epoch {epoch + 1}/{num_epochs_final} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | '
            f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}'
        )

        writer_final.add_scalar('Loss/Train', train_loss, epoch)
        writer_final.add_scalar('Accuracy/Train', train_acc, epoch)
        writer_final.add_scalar('F1_Macro/Train', train_f1, epoch)
        writer_final.add_scalar('Loss/Val', val_loss, epoch)
        writer_final.add_scalar('Accuracy/Val', val_acc, epoch)
        writer_final.add_scalar('F1_Macro/Val', val_f1, epoch)
        writer_final.add_scalar('Learning_Rate', final_optimizer.param_groups[0]['lr'], epoch)

        final_scheduler.step(val_f1)

        if val_f1 > best_val_f1_final:
            best_val_f1_final = val_f1
            torch.save(final_model.state_dict(), final_model_path)
            print(f'  New best validation F1: {best_val_f1_final:.4f}. Model saved.')
            counter_final = 0
        else:
            counter_final += 1
            if counter_final >= patience_final:
                print('  Early stopping triggered.')
                break

    writer_final.close()
    exp_log.put('metrics', 'final_best_val_f1', best_val_f1_final)
    exp_log.add_artifact('final_model', final_model_path)

    if os.path.exists(final_model_path) and test_loader:
        print('\n--- Evaluating final model on the test set ---')
        final_model.load_state_dict(torch.load(final_model_path, map_location=device))
        test_loss, test_acc, test_f1 = evaluate(final_model, test_loader, final_criterion, device)

        print(f'Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}% | Test F1-Score (Macro): {test_f1:.4f}')
        exp_log.put('metrics', 'test_loss', test_loss)
        exp_log.put('metrics', 'test_accuracy', test_acc)
        exp_log.put('metrics', 'test_f1_macro', test_f1)

        y_true, y_pred = [], []
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = final_model(features)
                _, predicted = torch.max(outputs.data, 1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predicted.cpu().numpy())

        class_names = list(category_mapping.keys())
        print('\nClassification Report (Test Set):')
        report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0, digits=4)
        print(report)
        exp_log.put(
            'metrics',
            'classification_report',
            classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True),
        )

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        cm_path = os.path.join(output_dir, 'confusion_matrix.png')
        plt.savefig(cm_path)
        plt.close()
        print(f'Confusion matrix saved to {cm_path}')
        exp_log.add_artifact('confusion_matrix', cm_path)
    else:
        print('Final model or test data not found, skipping final evaluation.')

    print('\n--- Script execution finished ---')
    print(f"All outputs, logs, and models are saved in the '{output_dir}' directory.")
    exp_log.finalize()

if __name__ == '__main__':
    main()

"""Train or evaluate a sine-embedded AI-generated image detector."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import INPUT_SIZE, ImageFolderPair
from models.our_model_sine import SineDetector, load_checkpoint, load_model
from utils.utils import Visualizer


THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('train', 'eval'), required=True)
    parser.add_argument('--train_real_folder', type=Path)
    parser.add_argument('--train_fake_folder', type=Path)
    parser.add_argument('--eval_real_folder', type=Path, required=True)
    parser.add_argument('--eval_fake_folder', type=Path, required=True)
    parser.add_argument('--model', choices=('resnet50', 'resnet18'), default='resnet50')
    parser.add_argument('--model_path', type=Path, help='Checkpoint for evaluation')
    parser.add_argument('--output_dir', type=Path, default=Path('runs/sine'))
    parser.add_argument('--output_file', type=Path, help='Optional per-image evaluation CSV')
    parser.add_argument('--model_name', default='sine', help='Prefix for training plots and metrics')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--crop_size', type=int, choices=(INPUT_SIZE,), default=INPUT_SIZE,
                        help='Classifier input resolution; released setup uses 256')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--no_pretrained', action='store_true', help='Train without ImageNet initialization')
    args = parser.parse_args()
    if args.mode == 'train' and (args.train_real_folder is None or args.train_fake_folder is None):
        parser.error('training requires --train_real_folder and --train_fake_folder')
    if args.mode == 'eval' and args.model_path is None:
        parser.error('evaluation requires --model_path')
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.workers < 0:
        parser.error('epochs, batch_size and learning_rate must be positive; workers must be nonnegative')
    if not args.model_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.model_name):
        parser.error('model_name must contain only letters, digits, underscores, or hyphens')
    return args


def make_loader(dataset, args, device, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=device.type == 'cuda')


def report_metrics(labels, probabilities):
    y = np.asarray(labels)
    scores = np.asarray(probabilities)
    predictions = (scores > THRESHOLD).astype(int)
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in matrix.ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(y, predictions, average='binary', zero_division=0)
    return {
        'n': len(y), 'n_real': tn + fp, 'n_fake': tp + fn,
        'accuracy': float(np.mean(y == predictions)),
        'average_precision': float(average_precision_score(y, scores)),
        'precision': float(precision), 'recall': float(recall), 'f1_score': float(f1),
        'auc': float(roc_auc_score(y, scores)),
        'specificity': tn / (tn + fp), 'false_positive_rate': fp / (tn + fp),
        'false_negative_rate': fn / (fn + tp), 'confusion_matrix': matrix.tolist(),
        'true_negative': tn, 'false_positive': fp, 'false_negative': fn, 'true_positive': tp,
    }


@torch.inference_mode()
def evaluate(model, loader, device, output_file=None):
    model.eval()
    labels, probabilities, paths = [], [], []
    for sine_patches, target, image_paths in tqdm(loader, desc='Evaluating'):
        scores = model(sine_patches.to(device)).sigmoid().flatten().cpu().tolist()
        labels.extend(target.tolist())
        probabilities.extend(scores)
        if output_file is not None:
            paths.extend(image_paths)
    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['path', 'label', 'prob_fake', 'prediction'])
            for path, label, score in zip(paths, labels, probabilities):
                writer.writerow([path, label, score, int(score > THRESHOLD)])
    return report_metrics(labels, probabilities)


def run_epoch(model, loader, device, criterion, optimizer=None, description='Validation'):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for sine_patches, target, _ in tqdm(loader, desc=description):
            target = target.to(device=device, dtype=torch.float32).view(-1, 1)
            if training:
                optimizer.zero_grad()
            logits = model(sine_patches.to(device))
            loss = criterion(logits, target)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            loss_sum += loss.item()
            correct += ((logits.detach().sigmoid() > THRESHOLD) == target.bool()).sum().item()
            total += target.numel()
    return loss_sum / len(loader), correct / total


def train(args, device, validation):
    training = ImageFolderPair(args.train_real_folder, args.train_fake_folder)
    training_paths = {path.resolve() for path, _ in training.samples}
    if any(path.resolve() in training_paths for path, _ in validation.samples):
        raise ValueError('The training and validation folders contain overlapping image paths.')
    train_loader = make_loader(training, args, device, shuffle=True)
    val_loader = make_loader(validation, args, device)
    model = SineDetector(args.model, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = nn.BCEWithLogitsLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = {key: [] for key in ('epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'learning_rate')}
    best_stem = args.output_dir / 'best.pth'
    best_accuracy = -1.0
    config = {'base_model': args.model, 'learning_rate': args.learning_rate}
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer, f'Epoch {epoch} training')
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']
        for key, value in zip(history, (epoch, train_loss, val_loss, train_acc, val_acc, lr)):
            history[key].append(value)
        print(f'Epoch {epoch} | train loss={train_loss:.4f} acc={train_acc:.4f} | '
              f'val loss={val_loss:.4f} acc={val_acc:.4f} | lr={lr:.6g}')
        improved = val_acc > best_accuracy
        if improved:
            best_accuracy = val_acc
        state = {'model': model.state_dict(), 'config': config, 'epoch': epoch - 1,
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'best_val_acc': best_accuracy}
        torch.save(state, args.output_dir / 'last.pth')
        if improved:
            torch.save(state, best_stem)

    model.load_state_dict(load_checkpoint(best_stem)['model'], strict=True)
    metrics = evaluate(model, val_loader, device)
    prefix = args.model_name
    report = {'validation': metrics, 'best_val_acc': best_accuracy, 'config': config, 'history': history}
    (args.output_dir / f'{prefix}_metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    Visualizer.plot_training_history(history, args.output_dir / f'{prefix}_training_history.png')
    Visualizer.plot_confusion_matrix(metrics['confusion_matrix'], args.output_dir / f'{prefix}_confusion_matrix.png')
    return report


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    validation = ImageFolderPair(args.eval_real_folder, args.eval_fake_folder)
    if args.mode == 'train':
        train(args, device, validation)
    else:
        model = load_model(args.model_path, device)
        metrics = evaluate(model, make_loader(validation, args, device), device, args.output_file)
        print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()

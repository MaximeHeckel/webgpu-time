"""Train the token tagger and save the weights with the lowest validation loss."""

import argparse
import hashlib
import math
from pathlib import Path

import torch
from torch import nn

from dataset import IGNORE_LABEL, LabeledDataset, ensure_separate, load_labels, make_loader
from encoder import ENCODER_VERSION, FEATURE_NAMES, FEATURE_SIZES
from model import TokenTagger


ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = {'embedding_dim': 24, 'context_dim': 24, 'window_size': 5}


def run_epoch(model, loader, device, optimizer=None) -> dict[str, float]:
    """One pass through a split. Only a supplied optimizer enables learning."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL, reduction='sum')
    loss_total = 0.0
    token_total = token_correct = sentence_total = sentence_correct = 0

    # Validation needs forward calculations only, so do not record gradients.
    with torch.set_grad_enabled(training):
        for batch in loader:
            features = batch['feature_ids'].to(device)
            targets = batch['label_ids'].to(device)
            mask = batch['mask'].to(device)
            count = int(mask.sum().item())

            if count == 0:
                continue

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(features, mask)
            loss_sum = criterion(logits.reshape(-1, model.num_labels), targets.reshape(-1))
            loss = loss_sum / count

            if not torch.isfinite(loss).item():
                raise ValueError('Non-finite loss; stop and inspect the data or learning rate.')

            if training:
                loss.backward()
                optimizer.step()

            # Accumulate totals, not batch averages: final batches can be smaller.
            correct = logits.argmax(dim=-1) == targets
            real_sentences = mask.any(dim=1)
            loss_total += loss_sum.detach().item()
            token_total += count
            token_correct += int((correct & mask).sum().item())
            sentence_total += int(real_sentences.sum().item())
            sentence_correct += int(((correct | ~mask).all(dim=1) & real_sentences).sum().item())

    if token_total == 0:
        raise ValueError('No real tokens to evaluate.')

    return {
        'loss': loss_total / token_total,
        'token_accuracy': token_correct / token_total,
        'sentence_accuracy': sentence_correct / sentence_total,
    }


def save_checkpoint(path, model, labels, epoch, metrics, settings, data_hashes) -> None:
    """Save plain metadata and CPU tensors; no pickled model object is needed."""
    checkpoint = {
        'format_version': 1,
        'model_config': {'num_labels': len(labels), **MODEL_CONFIG},
        'model_state': {name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()},
        'labels': labels,
        'encoder_version': ENCODER_VERSION,
        'feature_names': list(FEATURE_NAMES),
        'feature_sizes': list(FEATURE_SIZES),
        'epoch': epoch,
        'validation': metrics,
        'settings': settings,
        'data_sha256': data_hashes,
        'torch_version': str(torch.__version__),
    }
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/generated-1500/train.jsonl')
    parser.add_argument('--validation', type=Path, default=ROOT / 'data/generated-1500/validation.jsonl')
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/labels.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'training/runs/first')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error('Epochs and batch size must be positive.')

    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')

    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('Apple GPU support is unavailable.')

    # Validate inputs and split separation before creating any output files.
    labels = load_labels(args.labels)
    train_data = LabeledDataset(args.train, labels)
    validation_data = LabeledDataset(args.validation, labels)
    ensure_separate(train_data, validation_data)
    train_loader = make_loader(train_data, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation_data, batch_size=args.batch_size, shuffle=False)

    # A fresh directory prevents accidental replacement of a previous model.
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Output already exists; choose a new --output directory.')

    torch.manual_seed(args.seed)
    model = TokenTagger(num_labels=len(labels), **MODEL_CONFIG).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    settings = {'seed': args.seed, 'device': args.device, 'epochs': args.epochs,
                'batch_size': args.batch_size, 'learning_rate': args.learning_rate}
    data_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for name, path in [('train', args.train), ('validation', args.validation),
                                      ('labels', args.labels)]}

    print(f'Device: {args.device}; parameters: {model.parameter_count}', flush=True)
    print(f'Train: {len(train_data)} sentences; validation: {len(validation_data)} sentences')
    print('Accuracy measures token labels, not resolved dates. Each run starts from random weights.')
    baseline = run_epoch(model, validation_loader, args.device)
    print(f'Before training: validation loss {baseline["loss"]:.4f}', flush=True)
    best_loss = float('inf')
    best_epoch = 0

    # One epoch is one complete pass through the training sentences.
    with (args.output / 'metrics.csv').open('w') as history:
        history.write('epoch,train_loss,train_token_accuracy,train_sentence_accuracy,'
                      'validation_loss,validation_token_accuracy,validation_sentence_accuracy\n')

        for epoch in range(1, args.epochs + 1):
            training = run_epoch(model, train_loader, args.device, optimizer)
            validation = run_epoch(model, validation_loader, args.device)
            improved = validation['loss'] < best_loss

            if improved:
                save_checkpoint(args.output / 'best.pt', model, labels, epoch,
                                validation, settings, data_hashes)
                best_loss, best_epoch = validation['loss'], epoch

            history.write(','.join(map(str, [epoch, *training.values(), *validation.values()])) + '\n')
            history.flush()
            print(f'Epoch {epoch:02d}/{args.epochs}: train loss {training["loss"]:.4f} | '
                  f'validation loss {validation["loss"]:.4f}, '
                  f'tokens {validation["token_accuracy"]:.1%}, '
                  f'whole sentences {validation["sentence_accuracy"]:.1%}'
                  + (' — saved best' if improved else ''), flush=True)

    print(f'Best validation loss: {best_loss:.4f} at epoch {best_epoch}')
    print(f'Saved: {args.output / "best.pt"}')


if __name__ == '__main__':
    main()

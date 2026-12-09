"""Train a paper-conditioned policy and validate on held-out start positions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from school_pdf.dataset import export_dataset
from school_pdf.policy import Policy
from school_pdf.train import ManifestDataset, canonical_hash, evaluate_model


def split_by_position(manifest, seed, validation_positions=None):
    episodes = manifest['episodes']
    if any(episode['task'] != 'paper' for episode in episodes):
        raise ValueError('Use a paper-only data directory for this experiment')
    for episode in episodes:
        meta = json.loads((Path(episode['path']) / 'meta.json').read_text())
        episode['position_id'] = meta['recording_context']['position_id']
    counts = Counter(e['position_id'] for e in episodes)
    if len(counts) < 3:
        raise ValueError('Need at least three start positions for this experiment')
    if validation_positions:
        held_out = set(validation_positions)
        if not held_out < counts.keys():
            raise ValueError('Validation positions must be known and leave at least one training position')
    else:
        positions = sorted(counts)
        random.Random(seed).shuffle(positions)
        held_out = set(positions[:max(1, round(len(positions) * .25))])
    by_id = {}
    for episode in episodes:
        episode['split'] = 'val' if episode['position_id'] in held_out else 'train'
        by_id[episode['episode_id']] = episode['split']
    rows = manifest['splits']['train']
    manifest['splits'] = {name: [r for r in rows if by_id[r['episode_id']] == name]
                          for name in ('train', 'val')}
    manifest.update(smoke_only=False, experiment='paper-position-holdout',
                    validation_positions=sorted(held_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--camera-mode', choices=('csi', 'dual'), default='csi')
    parser.add_argument('--holdout-position', action='append', help='Keep this start position in validation; repeat for multiple positions')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    seed, image_size, batch_size = 42, 96, 64
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=False)
    print('Validating source recordings', flush=True)
    source = export_dataset(args.data, args.output / 'source', camera_mode=args.camera_mode, smoke_only=True)
    manifest = json.loads(source.read_text())
    split_by_position(manifest, seed, args.holdout_position)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Validation positions:', manifest['validation_positions'],
          'Episodes:', dict(Counter(e['split'] for e in manifest['episodes'])), flush=True)

    dataset = ManifestDataset(manifest, image_size=image_size, cap_idle=True, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    counts = np.bincount(np.array([s['actions'] for s in dataset.samples]).ravel() + 1, minlength=3)
    weights = np.divide(counts.sum(), np.count_nonzero(counts) * counts,
                        out=np.zeros(3), where=counts > 0)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    model = Policy(args.camera_mode, image_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    history, best = [], -1.
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for image, measured, task, actions, _ in loader:
            optimizer.zero_grad()
            prediction, _ = model(image, measured, task)
            loss = criterion(prediction.flatten(0, 1), actions.flatten())
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(image)
        metrics = evaluate_model(model, manifest, 'val', 'cpu', batch_size)
        metrics.pop('recognition')
        score = metrics['action']['macro_f1']
        history.append(dict(epoch=epoch, loss=total / len(dataset), validation=metrics))
        if score > best:
            best = score
            torch.save(dict(schema_version=2, policy=dict(camera_mode=args.camera_mode, image_size=image_size),
                            manifest_fingerprint=canonical_hash(manifest),
                            task_config_hash=manifest['task_config_hash'], contract=manifest['contract'],
                            state_dict=model.state_dict(), task='paper', epoch=epoch,
                            metrics=metrics), args.output / 'best.pt')
        (args.output / 'metrics.json').write_text(json.dumps(history, indent=2, allow_nan=False))
        print(f'Epoch {epoch}/{args.epochs}  val macro F1={score:.3f}  '
              f'always hold={metrics["hold_all_action"]["macro_f1"]:.3f}', flush=True)


if __name__ == '__main__':
    main()

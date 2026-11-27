"""Train an SVM benchmark and CFR-MLP with group-safe evaluation."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .models import CFRMLP


def run(data_path: str, output_dir: str, epochs: int = 60, seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = np.load(data_path, allow_pickle=False)
    X = data['X'].astype('float32')
    labels = data['labels'].astype(str)
    groups = data['groups'].astype(str)
    frequencies = data['frequencies_hz']
    if X.ndim != 2 or len(X) != len(labels) or len(labels) != len(groups):
        raise ValueError('Unexpected dataset shape')
    if len(np.unique(groups)) < 5:
        raise ValueError('At least 5 independently grouped sessions/specimens are required')
    classes = sorted(np.unique(labels).tolist())
    if len(classes) < 2:
        raise ValueError('Need at least two classes')
    # Repeat split attempts until all classes are represented on both sides.
    valid_split = None
    for attempt in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + attempt)
        tr, te = next(splitter.split(X, labels, groups))
        if set(labels[tr]) == set(classes) and set(labels[te]) == set(classes):
            valid_split = (tr, te)
            break
    if valid_split is None:
        raise ValueError('Cannot create a group-held-out split with all classes. Collect more independent groups per class.')
    tr, te = valid_split
    scaler = StandardScaler().fit(X[tr])  # fit only on training data
    Xtr = scaler.transform(X[tr]).astype('float32')
    Xte = scaler.transform(X[te]).astype('float32')
    encoder = LabelEncoder().fit(labels[tr])
    ytr = encoder.transform(labels[tr])
    yte = encoder.transform(labels[te])
    svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(Xtr, ytr)
    svm_pred = svm.predict(Xte)
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    model = CFRMLP(X.shape[1], len(encoder.classes_)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_x = torch.from_numpy(Xtr)
    train_y = torch.from_numpy(ytr).long()
    batch_size = min(32, len(train_x))
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_x))
        for ids in order.split(batch_size):
            xb = train_x[ids].to(device)
            yb = train_y[ids].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        mlp_pred = model(torch.from_numpy(Xte).to(device)).argmax(1).cpu().numpy()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        'source': str(data['source'].item()) if 'source' in data else 'unspecified',
        'device': str(device),
        'classes': encoder.classes_.tolist(),
        'test_group_count': int(len(np.unique(groups[te]))),
        'train_group_count': int(len(np.unique(groups[tr]))),
        'train_records': int(len(tr)),
        'test_records': int(len(te)),
        'svm_accuracy': float(accuracy_score(yte, svm_pred)),
        'mlp_accuracy': float(accuracy_score(yte, mlp_pred)),
        'mlp_confusion_matrix': confusion_matrix(yte, mlp_pred, labels=np.arange(len(classes))).tolist(),
        'mlp_classification_report': classification_report(yte, mlp_pred, labels=np.arange(len(classes)), target_names=encoder.classes_, output_dict=True, zero_division=0),
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    torch.save({'weights': model.cpu().state_dict(), 'num_features': X.shape[1],
                'classes': encoder.classes_.tolist(), 'frequencies_hz': frequencies.tolist(),
                'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist()}, out / 'cfr_mlp.pt')
    print('Data source:', metrics['source'])
    print('Training device:', device)
    print('Training records:', len(tr), '| Held-out records:', len(te))
    print(f'SVM accuracy: {metrics["svm_accuracy"]:.3f}')
    print(f'MLP accuracy: {metrics["mlp_accuracy"]:.3f}')
    if metrics['source'] == 'synthetic_demo':
        print('DEMO ONLY: synthetic results are not evidence of material classification.')
    print('Saved:', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed/demo_cfr.npz')
    p.add_argument('--out', default='results/demo')
    p.add_argument('--epochs', type=int, default=60)
    args = p.parse_args()
    run(args.data, args.out, epochs=args.epochs)

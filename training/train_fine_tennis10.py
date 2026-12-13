"""Train a 10-class stroke classifier on Fine-Tennis10 3D skeleton sequences."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from tennisvision.strokes import Classifier, prepare_skeleton

class SkeletonDataset(Dataset):
    def __init__(self, directory, num_classes, frames):
        directory = Path(directory)
        self.frames = frames
        self.samples = []
        annotation = directory / "annotation.txt"
        for line in annotation.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            filename, class_id = line.rsplit(maxsplit=1)
            label = int(class_id)
            if not 0 <= label < num_classes:
                raise ValueError(f"{annotation}: class ID fuori intervallo: {label}")
            self.samples.append((directory / filename, label))
        if not self.samples:
            raise ValueError(f"Nessun campione in {annotation}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        d = json.loads(path.read_text(encoding="utf-8"))
        try:
            sequence = prepare_skeleton(d["skeletons"], self.frames)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        return sequence, torch.tensor(label, dtype=torch.long)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="datasets/Fine-Tennis10/3D Skeleton")
    p.add_argument("--epochs",type=int,default=60); p.add_argument("--batch",type=int,default=128)
    p.add_argument("--lr",type=float,default=1e-3); p.add_argument("--frames",type=int,default=32)
    p.add_argument("--out",default="runs/fine-tennis10")
    a = p.parse_args()
    root = Path(a.data)
    labels = root.parent / "labels.txt"
    names_by_id = {}
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            name, class_id = line.rsplit(maxsplit=1)
            names_by_id[int(class_id)] = name
    if set(names_by_id) != set(range(10)):
        raise ValueError(f"{labels}: attesi i 10 ID di classe da 0 a 9")
    names = [names_by_id[i] for i in range(10)]
    train = SkeletonDataset(root / "train", len(names), a.frames)
    test = SkeletonDataset(root / "test", len(names), a.frames)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=Classifier(a.frames*17*3,len(names)).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); loss_fn=nn.CrossEntropyLoss()
    train, val = random_split(train, [0.9, 0.1], generator=torch.Generator().manual_seed(0))
    tl = DataLoader(train, batch_size=a.batch, shuffle=True)
    vl = DataLoader(val, batch_size=a.batch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1,a.epochs+1):
        model.train(); total=correct=loss_sum=0
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        model.eval(); vtotal=vcorrect=0
        with torch.no_grad():
            for x,y in vl:
                pred=model(x.to(device)).argmax(1).cpu(); vcorrect+=(pred==y).sum().item(); vtotal+=len(y)
        acc=vcorrect/vtotal; print(f"epoch {epoch:03d}/{a.epochs} loss={loss_sum/total:.4f} train_acc={correct/total:.4f} val_acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "labels": names,
                        "frames": a.frames, "val_accuracy": best}, out / "best.pt")
    checkpoint = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    test_correct = 0
    with torch.no_grad():
        for x, y in DataLoader(test, batch_size=a.batch):
            predictions = model(x.to(device)).argmax(1).cpu()
            test_correct += (predictions == y).sum().item()
    test_accuracy = test_correct / len(test)
    summary = {"best_val_accuracy": best, "test_accuracy": test_accuracy,
               "train_samples": len(train), "val_samples": len(val),
               "test_samples": len(test), "labels": names}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"Test accuracy: {test_accuracy:.4f}. Checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()

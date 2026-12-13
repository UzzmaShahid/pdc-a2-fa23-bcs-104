"""PDC A2 - Food-101 training on Kaggle (FA23-BCS-104).

First run  (no model.pt in the checkpoint dataset): ImageNet ResNet-50, 15 epochs on all of train.txt.
Later runs (checkpoint has model.pt): load it, train 5 epochs on the new batch rows
           + 30,000 random train.txt images, then evaluate on test.txt.
Writes model.pt and metrics.json to /kaggle/working (downloaded by Jenkins)."""
import os, csv, json, time, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

SEED = 1728534135              # from config/fa23-bcs-104.json
STUDENT_ID = "FA23-BCS-104"
EXPECTED_BATCH = ""            # filled in by Jenkins before each push
INP, OUT = "/kaggle/input", "/kaggle/working"


def find_files(pred):
    hits = []
    for root, dirs, files in os.walk(INP):
        dirs[:] = [d for d in dirs if d != "images"]      # skip the 101k image files
        hits += [os.path.join(root, f) for f in files if pred(root, f)]
    return sorted(hits)


# ---------- locate inputs ----------
food = os.path.dirname(os.path.dirname(
    find_files(lambda r, f: f == "classes.txt" and r.endswith("meta"))[0]))
IMG = os.path.join(food, "images")
ckpts = find_files(lambda r, f: f == "model.pt" and "checkpoint" in r)
batches = find_files(lambda r, f: f.endswith(".csv") and "batches" in r)
print("food-101 dir:", food)
print("checkpoint:", ckpts)
print("batch files:", batches)
NGPU = torch.cuda.device_count()
print("GPUs:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], flush=True)


# ---------- same split as split.py ----------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = os.path.join(food_dir, "meta")
    classes = [l.strip() for l in open(os.path.join(meta, "classes.txt")) if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(os.path.join(meta, name)):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


train_ids, test_ids, _ = split(SEED, food)
classes = sorted(l.strip() for l in open(os.path.join(food, "meta", "classes.txt")) if l.strip())
cidx = {c: i for i, c in enumerate(classes)}
lab = lambda iid: cidx[iid.split("/")[0]]
print(f"train={len(train_ids)} test={len(test_ids)}")

# ---------- data ----------
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), transforms.Normalize(mean, std)])
test_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), transforms.Normalize(mean, std)])


class Food(Dataset):
    def __init__(s, items, tf): s.items, s.tf = items, tf      # items: (image_id, class_index)
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        iid, y = s.items[i]
        return s.tf(Image.open(f"{IMG}/{iid}.jpg").convert("RGB")), y


def loader(items, tf, bs, shuffle):
    return DataLoader(Food(items, tf), batch_size=bs, shuffle=shuffle, num_workers=4,
                      pin_memory=True, drop_last=shuffle)


def make_model(state=None):
    m = models.resnet50(weights=None if state else models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(2048, 101)
    if state: m.load_state_dict(state)
    m = m.cuda()
    return nn.DataParallel(m) if NGPU > 1 else m


def train(model, dl, epochs, lr):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler, crit = torch.amp.GradScaler(), nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        model.train(); t = time.time(); tot = n = 0
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        print(f"epoch {ep+1}/{epochs}  loss {tot/n:.3f}  {time.time()-t:.0f}s", flush=True)


@torch.no_grad()
def evaluate(model):
    model.eval(); c = n = 0
    for x, y in loader([(i, lab(i)) for i in test_ids], test_tf, 256, False):
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x.cuda()).argmax(1).cpu()
        c += (p == y).sum().item(); n += len(y)
    return c / n


# ---------- train ----------
t0 = time.time()
if not ckpts:
    print("== FIRST RUN: ImageNet ResNet-50, 15 epochs on all of train.txt", flush=True)
    model = make_model()
    train(model, loader([(i, lab(i)) for i in train_ids], train_tf, 128, True), 15, 0.01)
    meta = {"trained_on_batch": "none", "gpus": NGPU,
            "train_minutes": round((time.time() - t0) / 60, 1)}
else:
    ck = torch.load(ckpts[-1], map_location="cpu")
    prev_path = os.path.join(os.path.dirname(ckpts[-1]), "metrics.json")
    prev = json.load(open(prev_path)) if os.path.exists(prev_path) else {}
    if EXPECTED_BATCH:
        batches = [b for b in batches if os.path.basename(b) == EXPECTED_BATCH + ".csv"]
        if not batches:
            raise SystemExit(f"ERROR: {EXPECTED_BATCH}.csv not found in the batches dataset")
    if not batches:
        raise SystemExit("ERROR: no batch csv found")
    bfile = batches[-1]
    bname = os.path.splitext(os.path.basename(bfile))[0]
    rows = [(r["image_id"].strip(), cidx[r["label"].strip()]) for r in csv.DictReader(open(bfile))]
    extra = random.Random().sample(train_ids, 30000)
    items = rows + [(i, lab(i)) for i in extra]
    print(f"== RETRAIN on {bname}: {len(rows)} batch rows + {len(extra)} train.txt images, 5 epochs",
          flush=True)
    model = make_model(ck["state_dict"])
    train(model, loader(items, train_tf, 128, True), 5, 0.001)
    # gpus and train_minutes describe the first full training run, so keep them
    meta = {"trained_on_batch": bname, "gpus": prev.get("gpus", 2),
            "train_minutes": prev.get("train_minutes", 0)}

acc = evaluate(model)
run_minutes = round((time.time() - t0) / 60, 1)
sd = (model.module if isinstance(model, nn.DataParallel) else model).state_dict()
torch.save({"state_dict": sd, "classes": classes}, f"{OUT}/model.pt")
metrics = {"accuracy": round(acc, 4), "model_version": "kaggle", **meta, "student_id": STUDENT_ID}
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
print(f"TEST ACCURACY: {acc:.4f}   this run: {run_minutes} min")
print("metrics:", json.dumps(metrics))

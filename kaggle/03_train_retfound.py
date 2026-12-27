# %% [markdown]
# # 03 · Train Model 2: RETFound (retina foundation model, ViT-Large)
# **Inputs (Add Input):** `dr-src` (with `splits/messidor2_split_v2.csv`) + *Notebooks → 01-prepare-data* (its output).
#
# **v03 = RETFound on the same data as v02.** Only the model changes, so v02 vs v03 is a clean comparison:
# ResNet-style CNN (EfficientNet-B3, 512 px) vs a Vision Transformer pre-trained on ~900k retinal images (224 px).
#
# **One-time setup (RETFound weights are gated on Hugging Face):**
# 1. huggingface.co → open `YukunZhou/RETFound_mae_meh` → accept the terms (wait for access).
# 2. huggingface.co → Settings → Access Tokens → *New token* (type **Read**) → copy it.
# 3. In this Kaggle notebook: *Add-ons → Secrets → Add secret*: label **`HF_TOKEN`**, value = the token → tick it.
#    (The token stays in Kaggle's secret store; it is never written into the notebook.)
# **Settings:** Accelerator **GPU T4 ×2**. Then **Save Version → Save & Run All**.
#
# Everything this run produces lands in `/kaggle/working/<RUN>/`, and also as
# **`<RUN>.zip`** (small one-click download of everything except the weights):
# ```
# <RUN>/
#   model/      retfound_best.pth  (fp16 weights, ~0.6 GB, NOT in the zip: download only if v03 wins)
#   logs/       train_log.txt (every printed line), history.csv (per-epoch train & val),
#               run_info.json (config, library versions, GPU, data sizes, timings)
#   predictions/ logits_<set>.npz + predictions_<set>.csv (per-image probabilities)
#   tables/     metrics.csv, classification_report_<set>.txt, dataset_distribution.csv
#   figures/    training_curves.png, cm_<set>.png, cm_norm_<set>.png, class_distribution.png
# ```
# Evaluation sets: `aptos_val`, `aptos_test` (internal), `messidor2_val`, `messidor2_test`, `idrid_test` (held-out external parts).

# %%
import sys, glob, time, json, platform, datetime, shutil
from pathlib import Path

src_file = glob.glob("/kaggle/input/**/data.py", recursive=True)
assert src_file, "Attach the 'dr-src' dataset."
sys.path.insert(0, str(Path(src_file[0]).parent))
from data import RetinaDataset, train_transforms, eval_transforms, summary_metrics, qwk, GRADE_NAMES

lab = glob.glob("/kaggle/input/**/processed/labels.csv", recursive=True)
assert lab, "Attach the output of notebook 01-prepare-data."
ROOT = Path(lab[0]).parent

import numpy as np, pandas as pd, torch, torch.nn as nn, timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

# Experiment version: NEW name for every run (see experiments/EXPERIMENTS.md), never reuse one.
RUN = "v03_retfound_multisource"
OUT = Path("/kaggle/working") / RUN
DIRS = {k: OUT / k for k in ["model", "logs", "predictions", "tables", "figures"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

LOG = open(DIRS["logs"] / "train_log.txt", "a", buffering=1)
def log(*a):
    """print to the notebook AND to logs/train_log.txt"""
    msg = " ".join(str(x) for x in a)
    print(msg); LOG.write(f"[{datetime.datetime.now():%H:%M:%S}] {msg}\n")

CFG = dict(
    arch="vit_large_patch16_224", weights="YukunZhou/RETFound_mae_meh (MAE, colour fundus)",
    img_size=224, batch_size=16, epochs=30,
    # RETFound fine-tuning recipe (Zhou et al. 2023): lr = 5e-3 * batch/256, layer-wise lr decay 0.65,
    # weight decay 0.05, drop path 0.2, warm-up. 30 instead of 50 epochs to fit the Kaggle time limit.
    lr=5e-3 * 16 / 256, layer_decay=0.65, drop_path=0.2,
    weight_decay=0.05, label_smoothing=0.05, warmup_epochs=3,
    class_weighting="1/sqrt(freq)", seed=42,
    split="APTOS 70/15/15 (notebook 01) + Messidor-2 50/15/35 patient-grouped (split_v2) + IDRiD official train/test",
    train_sources=["aptos/train", "idrid/idrid_train", "messidor2/train"],
    selection="mean of APTOS-val QWK and Messidor-2-val QWK",
)
FIG_DPI = 300   # print quality for the thesis
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
torch.backends.cudnn.benchmark = True
device = "cuda"

labels = pd.read_csv(ROOT / "labels.csv")
# Messidor-2: replace split "external" with the fixed patient-grouped train/val/test split (split_v2)
split_file = glob.glob("/kaggle/input/**/messidor2_split_v2.csv", recursive=True)
assert split_file, "dr-src has no splits/messidor2_split_v2.csv: upload a new version of dr-src."
m2split = pd.read_csv(split_file[0]).set_index("image").split
is_m2 = labels.dataset == "messidor2"
labels.loc[is_m2, "split"] = labels.loc[is_m2, "image"].map(m2split)
assert labels.loc[is_m2, "split"].notna().all(), "Messidor-2 image missing from split_v2"

aptos = labels[labels.dataset == "aptos"]
mess = labels[labels.dataset == "messidor2"]
idrid = labels[labels.dataset == "idrid"]
train_df = pd.concat([aptos[aptos.split == "train"], idrid[idrid.split == "idrid_train"],
                      mess[mess.split == "train"]])
val_df = pd.concat([aptos[aptos.split == "val"], mess[mess.split == "val"]])

run_info = dict(run=RUN, started=datetime.datetime.now().isoformat(timespec="seconds"), cfg=CFG,
                python=platform.python_version(), torch=torch.__version__, timm=timm.__version__,
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
log("RUN", RUN, "| GPUs:", run_info["gpus"])
log("train images per source:", train_df.dataset.value_counts().to_dict(),
    "| val:", val_df.dataset.value_counts().to_dict())

# %% [markdown]
# ## Data overview (thesis: dataset table + class distribution figure)

# %%
dist = labels.groupby(["dataset", "split"]).label.value_counts().unstack(fill_value=0)
dist.columns = [f"grade_{c}" for c in dist.columns]
dist["total"] = dist.sum(1)
dist.to_csv(DIRS["tables"] / "dataset_distribution.csv")
log("\n" + dist.to_string())
run_info["n_images"] = {f"{a}/{b}": int(v) for (a, b), v in dist.total.items()}

fig, axes = plt.subplots(1, labels.dataset.nunique(), figsize=(4 * labels.dataset.nunique(), 3.2))
for ax, (ds, g) in zip(np.atleast_1d(axes), labels.groupby("dataset")):
    c = g.label.value_counts().reindex(range(5), fill_value=0)
    ax.bar(range(5), c.values, color=["#059669", "#65A30D", "#D97706", "#EA580C", "#DC2626"])
    ax.set_title(f"{ds} (n={len(g)})"); ax.set_xlabel("ICDR grade"); ax.set_xticks(range(5))
    for i, v in enumerate(c.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
np.atleast_1d(axes)[0].set_ylabel("images")
plt.tight_layout(); plt.savefig(DIRS["figures"] / "class_distribution.png", dpi=FIG_DPI); plt.show()

# %% [markdown]
# ## Model, loss, optimiser
# Class weights = 1/sqrt(frequency): helps rare grades without over-correcting.

# %%
def loader(df, train):
    tf = train_transforms(CFG["img_size"]) if train else eval_transforms(CFG["img_size"])
    return DataLoader(RetinaDataset(df, ROOT, tf), batch_size=CFG["batch_size"] * (1 if train else 2),
                      shuffle=train, drop_last=train, num_workers=4, pin_memory=True)

train_dl, val_dl = loader(train_df, True), loader(val_df, False)

# ---- RETFound: ViT-Large/16 encoder from the gated Hugging Face repo, new 5-class head
from huggingface_hub import hf_hub_download, list_repo_files
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    raise SystemExit("Add the Kaggle secret HF_TOKEN first (see the top cell). " + str(e))
REPO = "YukunZhou/RETFound_mae_meh"
ckpt_name = [f for f in list_repo_files(REPO, token=HF_TOKEN) if f.endswith((".pth", ".pt", ".bin"))][0]
ckpt = torch.load(hf_hub_download(REPO, ckpt_name, token=HF_TOKEN), map_location="cpu", weights_only=False)
state = ckpt.get("model", ckpt)
model = timm.create_model(CFG["arch"], pretrained=False, num_classes=5, global_pool="avg",
                          drop_path_rate=CFG["drop_path"], img_size=CFG["img_size"])
for k in ["head.weight", "head.bias"]:
    state.pop(k, None)
msg = model.load_state_dict(state, strict=False)
log("RETFound checkpoint:", ckpt_name, "| missing:", msg.missing_keys, "| unused:", msg.unexpected_keys)
assert set(msg.missing_keys) <= {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}, \
    "RETFound weights did not load into the ViT: check the checkpoint"
torch.nn.init.trunc_normal_(model.head.weight, std=2e-5)
run_info["retfound_checkpoint"] = ckpt_name
del ckpt, state
net = nn.DataParallel(model).to(device) if torch.cuda.device_count() > 1 else model.to(device)
run_info["n_params_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

counts = np.bincount(train_df.label, minlength=5)
w = 1 / np.sqrt(counts); w = w / w.mean()
run_info["class_weights"] = [round(float(x), 4) for x in w]
criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                label_smoothing=CFG["label_smoothing"])
# layer-wise lr decay: the head learns at full lr, each block below it at 0.65x the one above
def layer_id(name, n_layers):
    if name.startswith(("cls_token", "pos_embed", "patch_embed")):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    return n_layers + 1
n_layers = len(model.blocks); groups = {}
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    lid = layer_id(name, n_layers)
    no_wd = p.ndim == 1 or name in ("cls_token", "pos_embed")
    key = (lid, no_wd)
    if key not in groups:
        scale = CFG["layer_decay"] ** (n_layers + 1 - lid)
        groups[key] = {"params": [], "lr_scale": scale, "weight_decay": 0.0 if no_wd else CFG["weight_decay"]}
    groups[key]["params"].append(p)
param_groups = list(groups.values())
for g in param_groups:
    g["lr"] = CFG["lr"] * g["lr_scale"]
opt = torch.optim.AdamW(param_groups, lr=CFG["lr"])
steps_per_epoch = len(train_dl); total = CFG["epochs"] * steps_per_epoch
warm = CFG["warmup_epochs"] * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
scaler = torch.amp.GradScaler()
log("params (M):", run_info["n_params_millions"], "| class weights:", run_info["class_weights"])

@torch.no_grad()
def predict(dl):
    net.eval(); L, Y = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            L.append(net(x.to(device, non_blocking=True)).float().cpu())
        Y.append(y)
    return torch.cat(L).numpy(), torch.cat(Y).numpy()

# %% [markdown]
# ## Train (best epoch by validation QWK is kept)

# %%
hist, best, t_start = [], -1, time.time()
for ep in range(CFG["epochs"]):
    net.train(); t0 = time.time(); losses, P, Y = [], [], []
    for x, y in tqdm(train_dl, leave=False, desc=f"epoch {ep}"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x); loss = criterion(out, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        losses.append(loss.item()); P.append(out.argmax(1).cpu()); Y.append(y.cpu())
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()

    v_logits, v_y = predict(val_dl)
    v_pred = v_logits.argmax(1)
    v_loss = float(criterion(torch.tensor(v_logits, device=device), torch.tensor(v_y, device=device)))
    src = val_df.dataset.values
    q_aptos, q_mess = qwk(v_y[src == "aptos"], v_pred[src == "aptos"]), qwk(v_y[src == "messidor2"], v_pred[src == "messidor2"])
    row = dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"],
               train_loss=float(np.mean(losses)), train_qwk=qwk(Y, P), train_acc=float((P == Y).mean()),
               val_loss=v_loss, val_qwk=(q_aptos + q_mess) / 2, val_qwk_aptos=q_aptos, val_qwk_messidor2=q_mess,
               val_acc=float((v_pred == v_y).mean()), minutes=(time.time() - t0) / 60)
    hist.append(row)
    pd.DataFrame(hist).to_csv(DIRS["logs"] / "history.csv", index=False)   # saved every epoch
    flag = ""
    if row["val_qwk"] > best:
        best = row["val_qwk"]; flag = "  <- best, saved"
        torch.save({"state_dict": {k: v.half() for k, v in model.state_dict().items()}, "arch": CFG["arch"],
                    "img_size": CFG["img_size"], "val_qwk": best, "epoch": ep + 1, "cfg": CFG},
                   DIRS["model"] / "retfound_best.pth")
    log(f"ep {ep+1:02d} | train loss {row['train_loss']:.3f} QWK {row['train_qwk']:.3f} | "
        f"val loss {row['val_loss']:.3f} QWK {row['val_qwk']:.4f} (APTOS {q_aptos:.3f}, Messidor-2 {q_mess:.3f}) "
        f"acc {row['val_acc']:.3f} | "
        f"{row['minutes']:.1f} min{flag}")

H = pd.DataFrame(hist)
run_info.update(best_val_qwk=round(best, 4), best_epoch=int(H.loc[H.val_qwk.idxmax(), "epoch"]),
                train_minutes=round((time.time() - t_start) / 60, 1))
log("BEST validation QWK:", round(best, 4), "at epoch", run_info["best_epoch"])

# %% [markdown]
# ## Training curves (thesis figure)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(H.epoch, H.train_loss, "o-", label="train"); ax[0].plot(H.epoch, H.val_loss, "s-", label="validation")
ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(H.epoch, H.train_qwk, "o-", label="train"); ax[1].plot(H.epoch, H.val_qwk, "s-", label="validation (mean)")
ax[1].plot(H.epoch, H.val_qwk_aptos, ":", label="val APTOS"); ax[1].plot(H.epoch, H.val_qwk_messidor2, ":", label="val Messidor-2")
ax[1].axvline(run_info["best_epoch"], color="crimson", ls="--", alpha=.6, label=f"best epoch ({run_info['best_epoch']})")
ax[1].set_title("Quadratic weighted kappa"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.suptitle("RETFound (ViT-L), multi-source (APTOS + IDRiD + Messidor-2)"); plt.tight_layout()
plt.savefig(DIRS["figures"] / "training_curves.png", dpi=FIG_DPI); plt.show()

# %% [markdown]
# ## Evaluate the best model on every set: logits, per-image predictions, metrics, confusion matrices
# Logits are what every later step needs (calibration, rejection curve, ensemble), so they run on the laptop.

# %%
model.load_state_dict({k: v.float() for k, v in
                       torch.load(DIRS["model"] / "retfound_best.pth", map_location=device)["state_dict"].items()})
EVAL_SETS = {
    "aptos_val": aptos[aptos.split == "val"],
    "aptos_test": aptos[aptos.split == "test"],
    "messidor2_val": mess[mess.split == "val"],
    "messidor2_test": mess[mess.split == "test"],      # held out: v02's main external result
    "idrid_test": idrid[idrid.split == "idrid_test"],  # held out
}
# compare with v01 on exactly these sets: results/tables/v01_on_split_v2.csv (laptop)
rows = []
names = [f"{g}\n{GRADE_NAMES[g]}" for g in range(5)]
for name, df in EVAL_SETS.items():
    if len(df) == 0:
        log("skip", name, "(not prepared)"); continue
    t0 = time.time()
    logits, y = predict(loader(df, False))
    ms_per_img = (time.time() - t0) * 1000 / len(df)
    probs = torch.softmax(torch.tensor(logits), 1).numpy(); pred = probs.argmax(1)

    np.savez(DIRS["predictions"] / f"logits_{name}.npz", logits=logits, labels=y, images=df.image.values)
    pr = pd.DataFrame({"image": df.image.values, "label": y, "pred": pred, "confidence": probs.max(1)})
    for g in range(5):
        pr[f"p{g}"] = probs[:, g]
    pr.to_csv(DIRS["predictions"] / f"predictions_{name}.csv", index=False)

    m = summary_metrics(probs, y); m.update(set=name, model=RUN, ms_per_image=round(ms_per_img, 2))
    rows.append(m)
    rep = classification_report(y, pred, labels=range(5), target_names=[GRADE_NAMES[g] for g in range(5)],
                                digits=3, zero_division=0)
    (DIRS["tables"] / f"classification_report_{name}.txt").write_text(rep)
    log(f"\n=== {name} (n={len(y)}) QWK {m['qwk']:.4f} | acc {m['accuracy']:.3f} | "
        f"referable AUC {m['referable_auc']:.3f}\n{rep}")

    cm = confusion_matrix(y, pred, labels=range(5))
    for norm in (False, True):
        mat = cm / cm.sum(1, keepdims=True).clip(min=1) if norm else cm
        plt.figure(figsize=(6.2, 5.2))
        sns.heatmap(mat, annot=True, fmt=".2f" if norm else "d", cmap="Blues",
                    xticklabels=names, yticklabels=names, cbar=False)
        plt.xlabel("Predicted grade"); plt.ylabel("True grade")
        plt.title(f"RETFound · {name}" + (" (row-normalised)" if norm else ""))
        plt.tight_layout()
        plt.savefig(DIRS["figures"] / f"cm_{'norm_' if norm else ''}{name}.png", dpi=FIG_DPI); plt.close()

metrics = pd.DataFrame(rows).set_index("set")
metrics.to_csv(DIRS["tables"] / "metrics.csv")
run_info["metrics"] = metrics[["n", "qwk", "accuracy", "referable_auc"]].round(4).to_dict("index")
metrics[["n", "qwk", "accuracy", "f1_macro", "f1_weighted", "referable_auc", "referable_sensitivity",
         "referable_specificity", "ms_per_image"]].round(3)

# %% [markdown]
# ## Save run info and zip everything

# %%
run_info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
(DIRS["logs"] / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
LOG.close()
# the zip holds everything EXCEPT the 0.6 GB weights (slow internet): logits are enough for all laptop steps.
# Download model/retfound_best.pth separately only if v03 becomes the best model (★) for the web app.
import zipfile
with zipfile.ZipFile(f"{OUT}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.is_file() and f.suffix != ".pth":
            z.write(f, f.relative_to(OUT))
print("DONE. Download", f"{RUN}.zip", "from the Output tab → unzip to D:\\FYP\\dr-screening\\experiments\\" + RUN + "\\ and add a row to EXPERIMENTS.md")

# %% [markdown]
# # 04 · Grad-CAM vs real lesions (Objective 3, Table 4)
# **Question:** when the model grades an image, does its heatmap (Grad-CAM) point at real DR lesions?
# We test this on the **81 IDRiD images that have pixel-level lesion masks** drawn by experts
# (microaneurysms MA, haemorrhages HE, hard exudates EX, soft exudates SE; the optic disc is not a lesion).
#
# **Inputs (Add Input):**
# - `dr-src` (latest version: needs `xai_metrics.py`)
# - *Notebooks → 01-prepare-data* (its output has `processed/idrid_masks/`)
# - *Notebooks → the training notebook* whose model you want to explain: `02-train-effnet` (pick the
#   version of v01 or v02) or `03-train-retfound`. Then set `EXP` below.
#
# **Settings:** GPU T4 (one is enough), Internet **On** (to install `grad-cam`). About 5–10 min.
# **Output:** `gradcam_<EXP>.zip` → unzip to `D:\FYP\dr-screening\results\gradcam\<EXP>\`

# %%
!pip -q install grad-cam

# %%
import os, sys, glob, json, shutil, datetime
from pathlib import Path

src_file = glob.glob("/kaggle/input/**/xai_metrics.py", recursive=True)
assert src_file, "Attach the LATEST version of 'dr-src' (it must contain xai_metrics.py)."
sys.path.insert(0, str(Path(src_file[0]).parent))
from data import eval_transforms, GRADE_NAMES
from xai_metrics import cam_lesion_scores, summarise, shuffled_baseline, LESION_TYPES

import numpy as np, pandas as pd, torch, timm, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Which experiment to explain. Must match the experiment folder name in experiments/EXPERIMENTS.md.
EXP = "v02_effnetb3_multisource"
CKPT_NAME = "effnet_b3_best.pth"          # v01/v02: effnet_b3_best.pth   ·   v03: retfound_best.pth

idx_file = glob.glob("/kaggle/input/**/idrid_masks/index.csv", recursive=True)
assert idx_file, "Attach the output of notebook 01-prepare-data."
MD = Path(idx_file[0]).parent
ckpts = glob.glob(f"/kaggle/input/**/{CKPT_NAME}", recursive=True)
print("checkpoints found:", ckpts)
# One run's output can hold the same file twice (folder copy + unzipped copy): keep one per file size.
if len({os.path.getsize(c) for c in ckpts}) == 1:
    ckpts = sorted(ckpts)[:1]
assert len(ckpts) == 1, "Attach exactly ONE training-notebook output that holds " + CKPT_NAME
OUT = Path("/kaggle/working") / f"gradcam_{EXP}"
for d in ["figures", "tables", "cams"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## Load the model and choose the layer Grad-CAM looks at
# EfficientNet: the last convolutional feature map (`bn2`, 16×16 for a 512 px input).
# RETFound (ViT): the tokens of the last transformer block, re-shaped into a 14×14 map.

# %%
ck = torch.load(ckpts[0], map_location="cpu", weights_only=False)
arch, size = ck["arch"], ck["img_size"]
state = {k: v.float() for k, v in ck["state_dict"].items()}
is_vit = arch.startswith("vit")
if is_vit:
    model = timm.create_model(arch, pretrained=False, num_classes=5, global_pool="avg", img_size=size)
else:
    model = timm.create_model(arch, pretrained=False, num_classes=5)
model.load_state_dict(state); model.eval().to(device)
print(f"{EXP}: {arch}, {size}px, val QWK {ck.get('val_qwk', float('nan')):.4f}, epoch {ck.get('epoch')}")

if is_vit:
    side = size // 16
    target_layers = [model.blocks[-1].norm1]
    def reshape(t):  # (B, 1 + side*side, C) -> (B, C, side, side), dropping the class token
        t = t[:, model.num_prefix_tokens:, :]
        return t.reshape(t.size(0), side, side, t.size(2)).permute(0, 3, 1, 2)
    cam_engine = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape)
else:
    target_layers = [model.bn2]
    cam_engine = GradCAM(model=model, target_layers=target_layers)
tf = eval_transforms(size)

# %% [markdown]
# ## Heatmap for every image (for the grade the model predicts), scored against the lesion masks

# %%
index = pd.read_csv(MD / "index.csv")
rows, cams, lesions, fundi, examples = [], [], [], [], []
for r in index.itertuples():
    img = np.array(Image.open(MD / "images" / f"{r.id}.png").convert("RGB"))
    H, W = img.shape[:2]
    x = tf(Image.fromarray(img)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    pred = int(probs.argmax())
    cam = cam_engine(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    cam = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)

    masks = {}
    for k in LESION_TYPES:
        f = MD / "masks" / f"{r.id}_{k}.png"
        if f.exists():
            masks[k] = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0
    lesion = np.zeros((H, W), bool)
    for m in masks.values():
        lesion |= m
    fundus = img.max(2) > 10                      # the model image is black outside the retina

    s = cam_lesion_scores(cam, lesion, fundus)
    s.update(id=r.id, split=r.split, pred=pred, confidence=float(probs.max()),
             lesion_types="+".join(sorted(masks)))
    for k, m in masks.items():                     # how much heat falls on each lesion type
        if m.any():
            s[f"energy_ratio_{k}"] = cam_lesion_scores(cam, m, fundus)["energy_ratio"]
    rows.append(s)
    cams.append(cam.astype(np.float16)); lesions.append(lesion); fundi.append(fundus)
    examples.append((r.id, pred, probs.max()))
print(len(rows), "images scored")

# %% [markdown]
# ## Table 4: true heatmaps vs two controls
# * **Random (flat)**: an uninformative heatmap; its expected scores follow from the lesion area.
# * **Shuffled**: each heatmap scored against *another* image's lesions. If the model really looks at
#   lesions, the true pairing must clearly beat this.

# %%
per_image = pd.DataFrame(rows)
per_image.to_csv(OUT / "tables" / "per_image.csv", index=False)
true = summarise(rows)
shuf = shuffled_baseline([c.astype(np.float32) for c in cams], lesions, fundi)
flat = {"energy_in": true["area_frac"], "energy_ratio": 1.0, "top_precision": true["area_frac"],
        "top_recall": 0.10, "pointing_hit": true["pointing_rand"], "pixel_auc": 0.5}
metrics = ["energy_in", "energy_ratio", "top_precision", "top_recall", "pointing_hit", "pixel_auc"]
table4 = pd.DataFrame({"Grad-CAM (true)": {m: true[m] for m in metrics},
                       "Shuffled control": {m: shuf[m] for m in metrics},
                       "Random (flat) map": flat}).T
table4.index.name = EXP
table4.to_csv(OUT / "tables" / "table4_gradcam_vs_lesions.csv")
by_type = {k: float(per_image[f"energy_ratio_{k}"].mean()) for k in LESION_TYPES if f"energy_ratio_{k}" in per_image}
by_split = per_image.groupby("split")[["energy_ratio", "pointing_hit", "pixel_auc"]].mean()
by_split.to_csv(OUT / "tables" / "by_split.csv")
print(table4.round(3).to_string())
print("\nenergy ratio per lesion type:", {k: round(v, 2) for k, v in by_type.items()})
print("\n", by_split.round(3).to_string())

# %% [markdown]
# ## Figures: examples (photo · heatmap · expert lesions) and the score distribution

# %%
disp_dir = MD / "display"
order = per_image.sort_values("energy_ratio", ascending=False).index
pick = list(order[:4]) + list(order[-2:])          # 4 best + 2 worst: honest examples
fig, axes = plt.subplots(len(pick), 3, figsize=(9.6, 3.2 * len(pick)))
for row, i in zip(axes, pick):
    rid = per_image.loc[i, "id"]
    photo = np.array(Image.open(disp_dir / f"{rid}.png").convert("RGB")) if (disp_dir / f"{rid}.png").exists() \
        else np.array(Image.open(MD / "images" / f"{rid}.png").convert("RGB"))
    cam = cams[i].astype(np.float32)
    row[0].imshow(photo); row[0].set_title(f"{rid} · pred G{per_image.loc[i, 'pred']}", fontsize=9)
    row[1].imshow(photo); row[1].imshow(np.ma.masked_where(~fundi[i], cam), cmap="jet", alpha=.45)
    row[1].set_title(f"Grad-CAM · energy ratio {per_image.loc[i, 'energy_ratio']:.1f}×", fontsize=9)
    row[2].imshow(photo); row[2].contour(lesions[i], levels=[0.5], colors="yellow", linewidths=.6)
    row[2].contour(cam >= np.quantile(cam[fundi[i]], .9), levels=[0.5], colors="cyan", linewidths=.8)
    row[2].set_title("expert lesions (yellow) · hottest 10 % (cyan)", fontsize=9)
    for a in row:
        a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "figures" / "gradcam_examples.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(per_image.energy_ratio, bins=25, color="#2563eb")
ax[0].axvline(1, color="crimson", ls="--", label="random = 1×"); ax[0].legend()
ax[0].set(title="Heat on lesions vs random (per image)", xlabel="energy ratio", ylabel="images")
ax[1].bar(list(by_type), list(by_type.values()), color="#059669")
ax[1].axhline(1, color="crimson", ls="--")
ax[1].set(title="Energy ratio per lesion type", ylabel="× better than random")
plt.tight_layout(); plt.savefig(OUT / "figures" / "gradcam_scores.png", dpi=300); plt.close()

# %%
np.savez_compressed(OUT / "cams" / "cams_256.npz", ids=per_image.id.values,
                    cams=np.stack([cv2.resize(c.astype(np.float32), (256, 256)) for c in cams]).astype(np.float16))
(OUT / "run_info.json").write_text(json.dumps(dict(
    exp=EXP, checkpoint=ckpts[0], arch=arch, img_size=size, target_layer=str(target_layers[0].__class__.__name__),
    method="Grad-CAM for the predicted grade", n_images=len(rows),
    finished=datetime.datetime.now().isoformat(timespec="seconds"),
    table4={k: {m: round(v, 4) for m, v in d.items()} for k, d in table4.to_dict("index").items()},
    energy_ratio_by_type=by_type), indent=2, default=str))
shutil.make_archive(str(OUT), "zip", OUT)
print("DONE. Download", OUT.name + ".zip", "→ unzip to D:\\FYP\\dr-screening\\results\\gradcam\\" + EXP + "\\")

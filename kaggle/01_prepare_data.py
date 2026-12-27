# %% [markdown]
# # 01 · Prepare data
# **What this does:** finds every attached dataset, preprocesses all images to 512×512
# (crop → CLAHE → Ben Graham), writes one `labels.csv` and aligned IDRiD lesion masks.
#
# **Inputs to attach (Add Input):** `aptos2019-blindness-detection`, `dr-src`,
# and when you have them: `messidor2`, Messidor-2 grades, `idrid`.
# Missing datasets are skipped. Re-run later when you add them.
#
# **Settings:** Accelerator *None*, Internet *On*. Then **Save Version → Save & Run All**.

# %%
import sys, glob, os, re, json
from pathlib import Path

src_file = glob.glob("/kaggle/input/**/preprocess.py", recursive=True)
assert src_file, "Attach the 'dr-src' dataset (Add Input → Your Datasets)."
sys.path.insert(0, str(Path(src_file[0]).parent))
import preprocess as P

import numpy as np, pandas as pd, cv2
from sklearn.model_selection import train_test_split
from concurrent.futures import ProcessPoolExecutor
from tqdm.auto import tqdm

INP = Path("/kaggle/input")
OUT = Path("/kaggle/working/processed")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

all_files = [p for p in INP.rglob("*") if p.suffix.lower() in IMG_EXT]
all_csvs = list(INP.rglob("*.csv"))
print(f"{len(all_files)} image files, {len(all_csvs)} csv files found under /kaggle/input")

# %% [markdown]
# ## 1. Build a list of (source image, dataset, label, split)

# %%
rows = []  # dicts: src, dataset, stem, label, split

# ---- APTOS 2019 (train.csv: id_code, diagnosis) -------------------------
aptos_csv = [c for c in all_csvs if c.name == "train.csv" and "aptos" in str(c).lower()]
if aptos_csv:
    df = pd.read_csv(aptos_csv[0])
    img_dir = aptos_csv[0].parent / "train_images"
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df.diagnosis, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.diagnosis, random_state=SEED)
    split_of = {**{i: "train" for i in tr.id_code}, **{i: "val" for i in va.id_code},
                **{i: "test" for i in te.id_code}}
    for r in df.itertuples():
        rows.append(dict(src=img_dir / f"{r.id_code}.png", dataset="aptos",
                         stem=r.id_code, label=int(r.diagnosis), split=split_of[r.id_code]))
    print("APTOS:", len(df), "images")
else:
    print("APTOS not attached!  (Add Input → Competitions → aptos2019-blindness-detection)")

# ---- Messidor-2 (grades csv has 'adjudicated_dr_grade') -----------------
mess_csv = None
for c in all_csvs:
    try:
        if "adjudicated_dr_grade" in pd.read_csv(c, nrows=1).columns:
            mess_csv = c; break
    except Exception:
        pass
if mess_csv is not None:
    g = pd.read_csv(mess_csv).dropna(subset=["adjudicated_dr_grade"])
    by_stem = {p.stem.lower(): p for p in all_files if "messidor" in str(p).lower()}
    found = 0
    for r in g.itertuples():
        stem = Path(str(r.image_id)).stem.lower()
        if stem in by_stem:
            rows.append(dict(src=by_stem[stem], dataset="messidor2", stem=stem,
                             label=int(r.adjudicated_dr_grade), split="external"))
            found += 1
    print(f"Messidor-2: {found} of {len(g)} graded images matched to files")
else:
    print("Messidor-2 grades not attached: skipped")

# ---- IDRiD disease grading ('Retinopathy grade') ------------------------
idrid_csvs = []
for c in all_csvs:
    try:
        cols = [x.strip() for x in pd.read_csv(c, nrows=1).columns]
        if "Retinopathy grade" in cols:
            idrid_csvs.append(c)
    except Exception:
        pass
if idrid_csvs:
    # IDRiD's training and testing folders REUSE the same file names (IDRiD_001 ... in both),
    # so images are looked up inside their own part, and the output name gets a train_/test_ prefix.
    grading_imgs = [p for p in all_files if "grading" in str(p).lower()]
    by_part = {
        "idrid_train": {p.stem: p for p in grading_imgs if "train" in str(p.parent).lower()},
        "idrid_test":  {p.stem: p for p in grading_imgs if "test" in str(p.parent).lower()},
    }
    for c in idrid_csvs:
        d = pd.read_csv(c); d.columns = [x.strip() for x in d.columns]
        d = d.dropna(subset=["Image name"])
        part = "idrid_train" if "train" in c.name.lower() else "idrid_test"
        for name, grade in zip(d["Image name"], d["Retinopathy grade"]):
            stem = str(name).strip()
            if stem in by_part[part]:
                rows.append(dict(src=by_part[part][stem], dataset="idrid",
                                 stem=f"{part.split('_')[1]}_{stem}",   # e.g. test_IDRiD_001
                                 label=int(grade), split=part))
    print("IDRiD grading:", {p: sum(r.get("split") == p for r in rows) for p in by_part},
          f"(train folder {len(by_part['idrid_train'])} imgs, test folder {len(by_part['idrid_test'])} imgs)")
else:
    print("IDRiD not attached: skipped")

todo = pd.DataFrame(rows)
# some Kaggle mirrors contain the same folder twice (e.g. "A. Segmentation" and "A.%20Segmentation")
todo = todo.drop_duplicates(subset=["dataset", "stem"]).reset_index(drop=True)
todo.groupby(["dataset", "split"]).size()

# %% [markdown]
# ## 2. Preprocess every image (parallel, about 20–40 min)

# %%
def work(args):
    src, dataset, stem = args
    dst = OUT / dataset / f"{stem}.png"
    if dst.exists():
        return True
    try:
        P.save_rgb(dst, P.preprocess_file(src))
        return True
    except Exception as e:
        print("FAILED", src, e)
        return False

for ds in todo.dataset.unique():
    (OUT / ds).mkdir(exist_ok=True)

jobs = list(zip(todo.src, todo.dataset, todo.stem))
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    ok = list(tqdm(ex.map(work, jobs, chunksize=8), total=len(jobs)))
todo["ok"] = ok

labels = todo[todo.ok].copy()
labels["image"] = labels.dataset + "/" + labels.stem + ".png"
labels = labels[["dataset", "image", "label", "split"]]
labels.to_csv(OUT / "labels.csv", index=False)
print(labels.groupby(["dataset", "split"]).label.value_counts().unstack(fill_value=0))

# %% [markdown]
# ## 3. IDRiD lesion masks, aligned to the processed images (for Grad-CAM, Step 6)

# %%
LESIONS = {"MA": "microaneurysms", "HE": "haemorrhages", "EX": "hard_exudates",
           "SE": "soft_exudates", "OD": "optic_disc"}
seg_imgs = [p for p in all_files
            if "segmentation" in str(p).lower() and "original" in str(p).lower()
            and re.fullmatch(r"IDRiD_\d+", p.stem)]
seg_imgs = list({p.stem: p for p in seg_imgs}.values())   # de-duplicate mirrors
mask_files = [p for p in all_files if re.fullmatch(r"IDRiD_\d+_(MA|HE|EX|SE|OD)", p.stem)]
masks_by_img = {}
for m in mask_files:
    img_id, kind = m.stem.rsplit("_", 1)
    masks_by_img.setdefault(img_id, {})[kind] = m

if seg_imgs:
    MD = OUT / "idrid_masks"; (MD / "images").mkdir(parents=True, exist_ok=True)
    (MD / "display").mkdir(exist_ok=True); (MD / "masks").mkdir(exist_ok=True)
    meta = []
    for p in tqdm(seg_imgs):
        rgb = P.load_rgb(p)
        model_img, display, geo = P.preprocess_array(rgb, return_all=True)
        P.save_rgb(MD / "images" / f"{p.stem}.png", model_img)
        P.save_rgb(MD / "display" / f"{p.stem}.png", display)
        row = {"id": p.stem, "split": "train" if "train" in str(p).lower() else "test"}
        for kind, mpath in masks_by_img.get(p.stem, {}).items():
            m = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
            if m is None:            # some tifs are RGB
                m = cv2.cvtColor(P.load_rgb(mpath), cv2.COLOR_RGB2GRAY)
            m = (m > 0).astype(np.uint8) * 255
            m = P.apply_geometry(m, geo, is_mask=True)
            cv2.imwrite(str(MD / "masks" / f"{p.stem}_{kind}.png"), m)
            row[kind] = 1
        meta.append(row)
    pd.DataFrame(meta).fillna(0).to_csv(MD / "index.csv", index=False)
    print(len(meta), "IDRiD segmentation images with masks")
else:
    print("No IDRiD segmentation images: skipped")

# %% [markdown]
# ## 4. Sanity check: look at some images (they should look like enhanced retinas)

# %%
import matplotlib.pyplot as plt
sample = labels.groupby("dataset").head(4)
fig, axes = plt.subplots(len(sample) // 4 or 1, 4, figsize=(14, 3.6 * max(1, len(sample) // 4)))
for ax, r in zip(np.ravel(axes), sample.itertuples()):
    ax.imshow(P.load_rgb(OUT / r.image)); ax.set_title(f"{r.dataset} · grade {r.label}")
    ax.axis("off")
plt.tight_layout(); plt.savefig("/kaggle/working/sample_grid.png", dpi=80); plt.show()

# %%
print("DONE. Output folder:", OUT)
print("Next: notebook 02_train_effnet, Add Input → Notebooks → this notebook.")

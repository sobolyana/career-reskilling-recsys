# %% [markdown]
# # 03. Донавчання та порівняння нейромереж для зіставлення навичок
# 
# Відповідає підрозділу **3.2** магістерської роботи:
# - підготовка навчальних наборів `train_raw` (автоматичні мітки) та `train_manual` (перевірені мітки);
# - донавчання бі-енкодерів (`OnlineContrastiveLoss`) та крос-енкодера (`BCE`);
# - оцінювання 8 конфігурацій на валідаційній і контрольній вибірках, бутстреп-інтервали, аналіз 5 підгруп та крива навчання.

# %% [markdown]
# ## 1. Формування навчальних наборів

# %%
import pandas as pd
V3_DIR = "../data/v3"

c = pd.read_csv(f"{V3_DIR}/train_positives_check.csv")
c["label"] = c["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
print("пар у файлі:", len(c))
print(c["label"].value_counts(dropna=False))
print("пар із коментарем:", int(c["comment"].notna().sum()))

s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv"); s["llm_label"] = s["llm_label"].astype(str)
tr = s[(s["split"] == "train") & (s["llm_label"] != "X")].merge(
    c[["pair_id", "label"]].rename(columns={"label": "check"}), on="pair_id", how="left")

# сирий варіант: мітки Gemini як є
raw = tr.assign(y=(tr["llm_label"] == "1").astype(int))
# ручний варіант: «так» від Gemini замінено твоєю міткою, X вилучено
man = tr[(tr["llm_label"] == "0") | tr["check"].isin(["1", "0"])].copy()
man["y"] = ((man["llm_label"] == "1") & (man["check"] == "1")).astype(int)

cols = ["pair_id", "req_idx", "skill_idx", "requirement", "skill", "depth", "stratum_r", "y"]
raw[cols].to_csv(f"{V3_DIR}/train_raw.csv", index=False)
man[cols].to_csv(f"{V3_DIR}/train_manual.csv", index=False)
print("\nсирий набір:  пар", len(raw), "| «так»", int(raw["y"].sum()))
print("ручний набір: пар", len(man), "| «так»", int(man["y"].sum()), "| вимог", man["req_idx"].nunique())
print("\nпідтверджено тобою за смугами:")
print(pd.crosstab(tr.loc[tr["llm_label"] == "1", "depth"], tr.loc[tr["llm_label"] == "1", "check"]))

# %% [markdown]
# ## 2. Донавчання бі-енкодерів та крос-енкодера

# %%
import os, random, numpy as np, pandas as pd, torch
os.environ["WANDB_DISABLED"] = "true"
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sklearn.metrics import average_precision_score

V3_DIR = "../data/v3"
OUT_DIR = f"{V3_DIR}/models"; os.makedirs(OUT_DIR, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("пристрій:", dev)

man = pd.read_csv(f"{V3_DIR}/train_manual.csv"); raw = pd.read_csv(f"{V3_DIR}/train_raw.csv")
h = pd.read_csv(f"{V3_DIR}/annotation_main_human.csv")
h["label"] = h["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")
d = s.merge(h[["pair_id", "label"]], on="pair_id")
val = d[(d["split"] == "val") & d["label"].isin(["1", "0"])].reset_index(drop=True)
y = (val["label"] == "1").astype(int).values
print("train:", len(man), "| validation:", len(val), "| збігів у validation:", int(y.sum()))

BASE = {"MiniLM": "sentence-transformers/all-MiniLM-L6-v2", "gte": "thenlper/gte-small"}
RUNS = [("MiniLM-дотр", "MiniLM", man, False), ("MiniLM-дотр-ролі", "MiniLM", man, True),
        ("MiniLM-дотр-сирі", "MiniLM", raw, False),
        ("gte-дотр", "gte", man, False), ("gte-дотр-ролі", "gte", man, True)]
FILES = {"MiniLM-дотр": "minilm_ft", "MiniLM-дотр-ролі": "minilm_ft_role", "MiniLM-дотр-сирі": "minilm_ft_raw",
         "gte-дотр": "gte_ft", "gte-дотр-ролі": "gte_ft_role"}

def texts(df, role):
    a = df["requirement"].astype(str).tolist(); b = df["skill"].astype(str).tolist()
    if role: a = ["Requirement: " + x for x in a]; b = ["Skill: " + x for x in b]
    return a, b

def score(model, df, role):
    a, b = texts(df, role)
    A = model.encode(a, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    B = model.encode(b, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (A * B).sum(1)

def prf(y, pred):
    tp = int((pred & (y == 1)).sum())
    p = tp / max(1, int(pred.sum())); r = tp / max(1, int((y == 1).sum()))
    return p, r
def f05(p, r): return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0
def best(y, x):
    b = (-1.0, None, 0.0, 0.0)
    for t in np.unique(x):
        p, r = prf(y, x >= t); f = f05(p, r)
        if f >= b[0]: b = (f, float(t), p, r)
    return b

rows = []
def add(name, x):
    f, t, p, r = best(y, x)
    rows.append(dict(модель=name, AP=average_precision_score(y, x), F05=f, поріг=t, точність=p, повнота=r))

add("MiniLM (готова)", val["cos_minilm"].values.astype(float))
add("gte (готова)", val["cos_gte"].values.astype(float))

for name, base, train_df, role in RUNS:
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    model = SentenceTransformer(BASE[base], device=dev)
    a, b = texts(train_df, role)
    ex = [InputExample(texts=[u, v], label=int(l)) for u, v, l in zip(a, b, train_df["y"])]
    dl = DataLoader(ex, shuffle=True, batch_size=32)
    model.fit(train_objectives=[(dl, losses.OnlineContrastiveLoss(model))], epochs=4,
              warmup_steps=int(0.1 * len(dl) * 4), optimizer_params={"lr": 2e-5}, show_progress_bar=False)
    model.save(f"{OUT_DIR}/{FILES[name]}")
    val[name] = score(model, val, role)
    add(name, val[name].values.astype(float))
    print("готово:", name)
    del model; torch.cuda.empty_cache()

val[["pair_id"] + [r[0] for r in RUNS]].to_csv(f"{V3_DIR}/val_scores_ft.csv", index=False)
print("\n", pd.DataFrame(rows).set_index("модель").round(3).to_string())

# %%
from sentence_transformers import CrossEncoder
CE = "cross-encoder/stsb-distilroberta-base"
pv = list(zip(val["requirement"].astype(str), val["skill"].astype(str)))

ce0 = CrossEncoder(CE, device=dev); ce0.model.float()
x0 = np.asarray(ce0.predict(pv, batch_size=64, show_progress_bar=False), dtype=float)
val["крос (готовий)"] = x0; add("крос (готовий)", x0); del ce0

random.seed(42); np.random.seed(42); torch.manual_seed(42)
ce = CrossEncoder(CE, num_labels=1, device=dev); ce.model.float()
ex = [InputExample(texts=[str(r), str(k)], label=float(l))
      for r, k, l in zip(man["requirement"], man["skill"], man["y"])]
dl = DataLoader(ex, shuffle=True, batch_size=16)
ce.fit(train_dataloader=dl, epochs=4, warmup_steps=int(0.1 * len(dl) * 4),
       optimizer_params={"lr": 2e-5}, show_progress_bar=False)
x1 = np.asarray(ce.predict(pv, batch_size=64, show_progress_bar=False), dtype=float)
assert np.isfinite(x1).all(), "модель видала NaN"
ce.save(f"{OUT_DIR}/cross_ft")
val["крос-дотр"] = x1; add("крос-дотр", x1)

val[["pair_id", "крос (готовий)", "крос-дотр"]].to_csv(f"{V3_DIR}/val_scores_cross.csv", index=False)
print(pd.DataFrame(rows).set_index("модель").round(3).to_string())

# %% [markdown]
# ## 3. Оцінювання 8 конфігурацій на контрольній вибірці та бутстреп

# %%
import os, numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics import average_precision_score

V3_DIR = "../data/v3"; OUT_DIR = f"{V3_DIR}/models"
dev = "cuda" if torch.cuda.is_available() else "cpu"
CE = "cross-encoder/stsb-distilroberta-base"

h = pd.read_csv(f"{V3_DIR}/annotation_main_human.csv")
h["label"] = h["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")
d = s.merge(h[["pair_id", "label"]], on="pair_id"); d = d[d["label"].isin(["1", "0"])]
vs = pd.read_csv(f"{V3_DIR}/val_scores_ft.csv").merge(pd.read_csv(f"{V3_DIR}/val_scores_cross.csv"), on="pair_id")
val = d[d["split"] == "val"].merge(vs, on="pair_id")
test = d[d["split"] == "test"].reset_index(drop=True)
yv = (val["label"] == "1").astype(int).values; yt = (test["label"] == "1").astype(int).values
print("test: пар", len(test), "| збігів", int(yt.sum()), "| вимог", test["req_idx"].nunique())

def texts(df, role):
    a = df["requirement"].astype(str).tolist(); b = df["skill"].astype(str).tolist()
    if role: a = ["Requirement: " + x for x in a]; b = ["Skill: " + x for x in b]
    return a, b
def bi(folder, role):
    m = SentenceTransformer(f"{OUT_DIR}/{folder}", device=dev); a, b = texts(test, role)
    A = m.encode(a, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    B = m.encode(b, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    del m; return (A * B).sum(1).astype(float)

test["MiniLM-дотр"] = bi("minilm_ft", False); test["MiniLM-дотр-ролі"] = bi("minilm_ft_role", True)
test["MiniLM-дотр-сирі"] = bi("minilm_ft_raw", False)
test["gte-дотр"] = bi("gte_ft", False); test["gte-дотр-ролі"] = bi("gte_ft_role", True)
pt = list(zip(test["requirement"].astype(str), test["skill"].astype(str)))
c0 = CrossEncoder(CE, device=dev); c0.model.float()
test["крос (готовий)"] = np.asarray(c0.predict(pt, batch_size=64, show_progress_bar=False), dtype=float); del c0
c1 = CrossEncoder(f"{OUT_DIR}/cross_ft", device=dev)
test["крос-дотр"] = np.asarray(c1.predict(pt, batch_size=64, show_progress_bar=False), dtype=float); del c1

def pr(y, pred):
    tp = int((pred & (y == 1)).sum())
    return tp / max(1, int(pred.sum())), tp / max(1, int((y == 1).sum()))
def f05(p, r): return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0
def best_thr(y, x):
    b = (-1.0, None)
    for t in np.unique(x):
        f = f05(*pr(y, x >= t))
        if f >= b[0]: b = (f, float(t))
    return b[1]

COL = {"MiniLM (готова)": "cos_minilm", "gte (готова)": "cos_gte", "лексичний": "lexsim"}
for n in ["MiniLM-дотр", "MiniLM-дотр-ролі", "MiniLM-дотр-сирі", "gte-дотр", "gte-дотр-ролі", "крос (готовий)", "крос-дотр"]: COL[n] = n
THR = {n: best_thr(yv, val[c].values.astype(float)) for n, c in COL.items()}
COL["MiniLM, старий поріг 0.70"] = "cos_minilm"; THR["MiniLM, старий поріг 0.70"] = 0.70
assert all(np.isfinite(test[c].values.astype(float)).all() for c in COL.values())

rng = np.random.default_rng(0)
groups = [g.index.values for _, g in test.groupby("req_idx")]
samples = []
while len(samples) < 2000:
    i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
    if 0 < yt[i].sum() < len(i): samples.append(i)

rows, B = [], {}
for n, c in COL.items():
    x = test[c].values.astype(float); pred = x >= THR[n]
    p, r = pr(yt, pred)
    bap = np.array([average_precision_score(yt[i], x[i]) for i in samples])
    bf = np.array([f05(*pr(yt[i], pred[i])) for i in samples])
    B[n] = (bap, bf)
    rows.append(dict(модель=n, поріг=round(THR[n], 3), AP=average_precision_score(yt, x),
                     AP_95=f"[{np.percentile(bap, 2.5):.2f}, {np.percentile(bap, 97.5):.2f}]",
                     F05=f05(p, r), F05_95=f"[{np.percentile(bf, 2.5):.2f}, {np.percentile(bf, 97.5):.2f}]",
                     точність=p, повнота=r))
res = pd.DataFrame(rows).set_index("модель").round(3)
print("\n", res.to_string())

REF = "MiniLM (готова)"
print(f"\nрізниця з базою «{REF}» (95% інтервал; якщо не містить 0, різниця значуща):")
for n in COL:
    if n == REF: continue
    da = B[n][0] - B[REF][0]; df_ = B[n][1] - B[REF][1]
    print(f"{n:28s} ΔAP {res.loc[n, 'AP'] - res.loc[REF, 'AP']:+.3f} [{np.percentile(da, 2.5):+.2f}, {np.percentile(da, 97.5):+.2f}]"
          f" | ΔF0.5 {res.loc[n, 'F05'] - res.loc[REF, 'F05']:+.3f} [{np.percentile(df_, 2.5):+.2f}, {np.percentile(df_, 97.5):+.2f}]")

for key in ["depth", "stratum_r"]:
    print(f"\nзрізи за {key} (точність / повнота):")
    out = []
    for g, part in test.groupby(key):
        yy = (part["label"] == "1").astype(int).values
        row = {"зріз": g, "пар": len(part), "збігів": int(yy.sum())}
        for n in [REF, "MiniLM-дотр-ролі", "крос-дотр"]:
            p, r = pr(yy, part[COL[n]].values.astype(float) >= THR[n]); row[n] = f"{p:.2f} / {r:.2f}"
        out.append(row)
    print(pd.DataFrame(out).set_index("зріз").to_string())

res.to_csv(f"{V3_DIR}/test_results.csv")
test[["pair_id", "label"] + sorted(set(COL.values()))].to_csv(f"{V3_DIR}/test_scores.csv", index=False)
print("\nзбережено: test_results.csv, test_scores.csv")

# %%
import numpy as np, pandas as pd
V3_DIR = "../data/v3"
res = pd.read_csv(f"{V3_DIR}/test_results.csv", index_col="модель")
sc = pd.read_csv(f"{V3_DIR}/test_scores.csv").merge(
    pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")[["pair_id", "depth", "req_idx"]], on="pair_id")
y = (sc["label"].astype(str) == "1").astype(int).values
band = sc["depth"].values
N = {"1_10": 10, "11_50": 40, "51_200": 150}          # скільки кандидатів у смузі на одну вимогу
n_req = sc["req_idx"].nunique()

OLD, BASE = "MiniLM, старий поріг 0.70", "MiniLM (готова)"
MAP = {"MiniLM (готова)": "cos_minilm", "gte (готова)": "cos_gte", "лексичний": "lexsim", OLD: "cos_minilm"}
MODELS = [OLD, BASE, "gte (готова)", "MiniLM-дотр-ролі", "крос-дотр"]
pred = {n: sc[MAP.get(n, n)].values >= res.loc[n, "поріг"] for n in MODELS}

def weights(idx, nr):
    w = np.zeros(len(idx))
    for b, Nb in N.items():
        m = band[idx] == b
        if m.sum(): w[m] = Nb * nr / m.sum()
    return w
def metrics(idx, p, nr):
    w, yy, pp = weights(idx, nr), y[idx], p[idx]
    tp = (w * pp * (yy == 1)).sum()
    pr = tp / max((w * pp).sum(), 1e-9); rc = tp / max((w * (yy == 1)).sum(), 1e-9)
    return pr, rc, (1.25 * pr * rc / (0.25 * pr + rc) if pr + rc else 0.0)

print("смуга | пар у тесті | збігів | вага однієї пари")
for b, Nb in N.items():
    m = band == b
    print(f"{b:7s} | {m.sum():3d} | {int(y[m].sum()):3d} | {Nb * n_req / m.sum():6.1f}")

full = np.arange(len(sc))
groups = [g.index.values for _, g in sc.groupby("req_idx")]
rng = np.random.default_rng(0); boots = []
while len(boots) < 2000:
    i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
    boots.append(i)

out, B = [], {}
for n in MODELS:
    pr, rc, f = metrics(full, pred[n], n_req)
    bs = np.array([metrics(i, pred[n], len(groups)) for i in boots]); B[n] = bs
    ci = lambda k: f"[{np.percentile(bs[:, k], 2.5):.2f}, {np.percentile(bs[:, k], 97.5):.2f}]"
    out.append(dict(модель=n, точність=f"{pr:.2f} {ci(0)}", повнота=f"{rc:.2f} {ci(1)}",
                    F05=f"{f:.2f} {ci(2)}", F05_без_ваг=round(res.loc[n, "F05"], 2)))
print("\nзважена оцінка на test (смуги 1–10, 11–50, 51–200):")
print(pd.DataFrame(out).set_index("модель").to_string())
d = B["крос-дотр"][:, 2] - B[BASE][:, 2]
print(f"\nΔF0.5 (крос-дотр − база), зважено: {np.mean(d):+.3f}  95% інтервал [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")

# %% [markdown]
# ## 4. Крива навчання донавченого крос-енкодера

# %%
import os, random, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
os.environ["WANDB_DISABLED"] = "true"
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, CrossEncoder
from sklearn.metrics import average_precision_score
V3_DIR = "../data/v3"; FIG = f"{V3_DIR}/figures"; os.makedirs(FIG, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; print("пристрій:", dev, "(без GPU буде дуже повільно)")

man = pd.read_csv(f"{V3_DIR}/train_manual.csv")
h = pd.read_csv(f"{V3_DIR}/annotation_main_human.csv")
h["label"] = h["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")
d = s.merge(h[["pair_id", "label"]], on="pair_id")
val = d[(d["split"] == "val") & d["label"].isin(["1", "0"])].reset_index(drop=True)
yv = (val["label"] == "1").astype(int).values

def best_f05(y, x):
    b = 0.0
    for t in np.unique(x):
        pr = x >= t; tp = (pr & (y == 1)).sum(); p = tp / max(1, pr.sum()); r = tp / max(1, (y == 1).sum())
        b = max(b, 1.25 * p * r / (0.25 * p + r) if p + r else 0.0)
    return b
def texts(df, role):
    a = df["requirement"].astype(str).tolist(); b = df["skill"].astype(str).tolist()
    if role: a = ["Requirement: " + x for x in a]; b = ["Skill: " + x for x in b]
    return a, b
def bi_score(m, df, role):
    a, b = texts(df, role)
    A = m.encode(a, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    B = m.encode(b, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (A * B).sum(1)
def seed_all(k): random.seed(k); np.random.seed(k); torch.manual_seed(k)

MINI, CE = "sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/stsb-distilroberta-base"
reqs = man["req_idx"].unique(); rows = []
for frac in [0.25, 0.5, 1.0]:
    for seed in [0, 1, 2]:
        chosen = np.random.default_rng(seed).choice(reqs, size=int(round(frac * len(reqs))), replace=False)
        sub = man[man["req_idx"].isin(chosen)]
        seed_all(seed)
        m = SentenceTransformer(MINI, device=dev); a, b = texts(sub, True)
        dl = DataLoader([InputExample(texts=[u, v], label=int(l)) for u, v, l in zip(a, b, sub["y"])], shuffle=True, batch_size=32)
        m.fit(train_objectives=[(dl, losses.OnlineContrastiveLoss(m))], epochs=4, warmup_steps=int(0.1 * len(dl) * 4),
              optimizer_params={"lr": 2e-5}, show_progress_bar=False)
        x = bi_score(m, val, True)
        rows.append(("MiniLM-дотр-ролі", frac, seed, len(sub), int(sub["y"].sum()), average_precision_score(yv, x), best_f05(yv, x)))
        del m
        seed_all(seed)
        ce = CrossEncoder(CE, num_labels=1, device=dev); ce.model.float()
        dl = DataLoader([InputExample(texts=[str(r), str(k)], label=float(l)) for r, k, l in zip(sub["requirement"], sub["skill"], sub["y"])],
                        shuffle=True, batch_size=16)
        ce.fit(train_dataloader=dl, epochs=4, warmup_steps=int(0.1 * len(dl) * 4), optimizer_params={"lr": 2e-5}, show_progress_bar=False)
        x = np.asarray(ce.predict(list(zip(val["requirement"].astype(str), val["skill"].astype(str))), batch_size=64, show_progress_bar=False), dtype=float)
        rows.append(("крос-дотр", frac, seed, len(sub), int(sub["y"].sum()), average_precision_score(yv, x), best_f05(yv, x)))
        del ce; torch.cuda.empty_cache()
        print("готово:", frac, seed)

R = pd.DataFrame(rows, columns=["модель", "частка", "seed", "пар", "збігів", "AP", "F05"])
R.to_csv(f"{V3_DIR}/learning_curve.csv", index=False)
T = R.groupby(["модель", "частка"]).agg(пар=("пар", "mean"), AP=("AP", "mean"), AP_мін=("AP", "min"), AP_макс=("AP", "max"),
                                          F05=("F05", "mean"), F05_мін=("F05", "min"), F05_макс=("F05", "max")).round(3)
print(T.to_string())

base_ap = average_precision_score(yv, val["cos_minilm"].values); base_f = best_f05(yv, val["cos_minilm"].values)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (k, ttl, bl) in zip(axs, [("AP", "AP на validation", base_ap), ("F05", "F0.5 на validation", base_f)]):
    for name, c in [("MiniLM-дотр-ролі", "#7aa2f7"), ("крос-дотр", "#2563eb")]:
        g = T.loc[name]; ax.errorbar(g["пар"], g[k], yerr=[g[k] - g[f"{k}_мін"], g[f"{k}_макс"] - g[k]], marker="o", color=c, lw=2, capsize=3, label=name)
    ax.axhline(bl, color="#374151", ls="--", lw=1); ax.text(ax.get_xlim()[0], bl + 0.005, "MiniLM готова", fontsize=8, color="#374151")
    ax.set_xlabel("Кількість навчальних пар"); ax.set_title(ttl, loc="left"); ax.grid(alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(frameon=False, fontsize=9)
fig.text(0.01, 0.01, "точка — середнє з 3 підвибірок, «вуса» — мінімум і максимум; validation: 209 пар", fontsize=8, color="#6b7280")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(f"{FIG}/fig_learning_curve.png", dpi=200); plt.show()

# %% [markdown]
# ## 5. Графіки порівняння нейромереж (рис. 3.6–3.9)

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
})

BLUE       = '#1F568D'   # донавчені (перевірені мітки)
LIGHT_BLUE = '#6B99C5'   # без донавчання (підібране θ)
RED        = '#C0392B'   # базова (початкове θ = 0,70)
GRAY       = '#95A5A6'   # донавчена (автоматичні мітки)

# Усі 8 нейромереж в єдиному порядку (Назва, F0.5, CI_lo, CI_hi, Precision %, Recall %, категорія)
models = [
    ('Крос-енкодер (донавчений)',        0.721, 0.64, 0.80, 73.9, 65.7, 'ft'),
    ('MiniLM (донавч., префікси)',       0.708, 0.62, 0.79, 72.2, 65.7, 'ft'),
    ('MiniLM (донавч., перевір. мітки)', 0.700, 0.61, 0.78, 74.0, 57.6, 'ft'),
    ('MiniLM (донавч., автом. мітки)',   0.690, 0.59, 0.77, 80.0, 44.4, 'raw'),
    ('MiniLM (без донавчання)',          0.680, 0.57, 0.77, 77.6, 45.5, 'ready'),
    ('Крос-енкодер (без донавчання)',    0.672, 0.58, 0.76, 69.4, 59.6, 'ready'),
    ('GTE (без донавчання)',             0.669, 0.57, 0.75, 70.5, 55.6, 'ready'),
    ('MiniLM (базова, θ = 0,70)',        0.587, 0.50, 0.67, 54.6, 83.8, 'base'),
]
color_map = {'ft': BLUE, 'ready': LIGHT_BLUE, 'base': RED, 'raw': GRAY}

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.4, 5.6), sharey=True, gridspec_kw={'width_ratios': [1.05, 1.0]}
)

y = np.arange(len(models))[::-1]
vals = [m[1] for m in models]
lo   = [m[1] - m[2] for m in models]
hi   = [m[3] - m[1] for m in models]
prec = [m[4] for m in models]
rec  = [m[5] for m in models]
cols = [color_map[m[6]] for m in models]

# ---------------- ПАНЕЛЬ (а): F0.5 з 95% ДІ ----------------
ax1.barh(y, vals, height=0.60, color=cols, alpha=0.88, edgecolor='white', zorder=2)
ax1.errorbar(vals, y, xerr=[lo, hi], fmt='none', ecolor='#222222',
             elinewidth=1.2, capsize=3.5, capthick=1.2, zorder=3)
ax1.axvline(0.587, color=RED, linestyle='--', linewidth=1.1, alpha=0.6, zorder=1)

for yi, (_, v, _, upper, _, _, _) in zip(y, models):
    ax1.text(upper + 0.015, yi, f'{v:.3f}'.replace('.', ','), va='center', ha='left',
             fontsize=9.2, color='#222222')

ax1.set_yticks(y)
ax1.set_yticklabels([m[0] for m in models], fontsize=9.8)
ax1.set_xlim(0, 0.91)
ax1.set_xlabel('Метрика $F_{0.5}$ на контрольній вибірці (з 95% ДІ)', fontsize=10)
ax1.set_title('а) Порівняння нейромереж на контрольній вибірці (316 пар)',
              fontsize=10.5, pad=36, fontweight='bold')
ax1.grid(axis='x', linestyle='-', alpha=0.18)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

leg1 = [
    Patch(facecolor=BLUE, label='Донавчання (перевірені мітки)'),
    Patch(facecolor=LIGHT_BLUE, label='Без донавчання (підібране θ)'),
    Patch(facecolor=GRAY, label='Донавчання (автом. мітки)'),
    Patch(facecolor=RED, label='Базова (θ = 0,70)'),
]
ax1.legend(handles=leg1, loc='upper center', bbox_to_anchor=(0.48, 1.12),
           ncol=2, frameon=False, fontsize=8.6, columnspacing=1.0, handletextpad=0.5)

# ---------------- ПАНЕЛЬ (б): Точність і повнота в тому самому порядку ----------------
h = 0.34
b1 = ax2.barh(y + h/2, prec, height=h, color=BLUE, label='Точність (Precision)', zorder=2)
b2 = ax2.barh(y - h/2, rec,  height=h, color=LIGHT_BLUE, label='Повнота (Recall)', zorder=2)

for bar in b1:
    w = bar.get_width()
    ax2.text(w + 1.4, bar.get_y() + bar.get_height()/2, f'{w:.1f}%'.replace('.', ','),
             va='center', ha='left', fontsize=8.8, color='#222222')
for bar in b2:
    w = bar.get_width()
    ax2.text(w + 1.4, bar.get_y() + bar.get_height()/2, f'{w:.1f}%'.replace('.', ','),
             va='center', ha='left', fontsize=8.8, color='#444444')

ax2.tick_params(axis='y', length=0)
ax2.set_xlim(0, 97)
ax2.set_xlabel('Значення метрики на контрольній вибірці, %', fontsize=10)
ax2.set_title('б) Точність і повнота на контрольній вибірці',
              fontsize=10.5, pad=36, fontweight='bold')
ax2.grid(axis='x', linestyle='-', alpha=0.18)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 1.10), ncol=2, frameon=False, fontsize=9.2)

plt.tight_layout(w_pad=1.6)
plt.savefig('fig_3_9_models_test.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3 = "../data/"

S = pd.read_csv(V3 + "test_scores.csv")
R = pd.read_csv(V3 + "test_results.csv").set_index("модель")
req = pd.read_csv(V3 + "pool_v3_split.csv")[["pair_id", "req_idx"]]
S = S.merge(req, on="pair_id")
S["label"] = (
    S["label"]
    .astype(str)
    .str.strip()
    .str.upper()
    .str.replace(".0", "", regex=False)
)
S = S[S["label"].isin(["1", "0"])].reset_index(drop=True)
y = (S["label"] == "1").astype(int).values

# Відповідність назв у таблиці та стовпців у test_scores.csv
MODELS = [
    ("крос-дотр", "крос-дотр", "Крос-енкодер (донавчений)", "#1F568D"),
    (
        "MiniLM-дотр-ролі",
        "MiniLM-дотр-ролі",
        "MiniLM (донавч., префікси)",
        "#1F568D",
    ),
    (
        "MiniLM-дотр",
        "MiniLM-дотр",
        "MiniLM (донавч., перевір. мітки)",
        "#1F568D",
    ),
    (
        "MiniLM-дотр-сирі",
        "MiniLM-дотр-сирі",
        "MiniLM (донавч., автом. мітки)",
        "#95A5A6",
    ),
    ("MiniLM (готова)", "cos_minilm", "MiniLM (без донавчання)", "#6B99C5"),
    (
        "крос (готовий)",
        "крос (готовий)",
        "Крос-енкодер (без донавчання)",
        "#6B99C5",
    ),
    ("gte (готова)", "cos_gte", "GTE (без донавчання)", "#6B99C5"),
    (
        "MiniLM, старий поріг 0.70",
        "cos_minilm",
        "MiniLM (базова, θ = 0,70)",
        "#C0392B",
    ),
]


def f05(yy, pr):
    tp = (pr & (yy == 1)).sum()
    p = tp / max(1, pr.sum())
    r = tp / max(1, (yy == 1).sum())
    return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0


# 2 000 бутстреп-реплік за сім'ями вимог (як у комірці 87)
rng = np.random.default_rng(0)
groups = [g.index.values for _, g in S.groupby("req_idx")]
samples = []
while len(samples) < 2000:
    idx = np.concatenate(
        [groups[k] for k in rng.integers(0, len(groups), len(groups))]
    )
    if 0 < y[idx].sum() < len(idx):
        samples.append(idx)

point_f, boot_f = {}, {}
for key, col, label, _ in MODELS:
    thr = float(R.loc[key, "поріг"])
    pr = S[col].values.astype(float) >= thr
    point_f[key] = f05(y, pr)
    boot_f[key] = np.array([f05(y[i], pr[i]) for i in samples])

REF_A = "MiniLM, старий поріг 0.70"  # Початкова (θ = 0,70)
REF_B = "MiniLM (готова)"  # Без донавчання (θ = 0,839)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), sharey=True)
fig.patch.set_facecolor("white")
yy = np.arange(len(MODELS))[::-1]

for ax, ref_key, title, xlim in [
    (
        ax1,
        REF_A,
        "а) Відносно початкової MiniLM (базова, θ = 0,70)",
        (-0.08, 0.28),
    ),
    (
        ax2,
        REF_B,
        "б) Відносно MiniLM (без донавчання, θ = 0,839)",
        (-0.23, 0.22),
    ),
]:
    ax.axvline(
        0, color="#333333", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1
    )
    for yi, (key, _, label, col) in zip(yy, MODELS):
        d_pt = point_f[key] - point_f[ref_key]
        d_bt = boot_f[key] - boot_f[ref_key]
        lo, hi = np.quantile(d_bt, [0.025, 0.975])
        s = f"{d_pt:+.3f}".replace(".", ",") if key != ref_key else "0,000"
        if key == ref_key:
            ax.scatter([0], [yi], color=col, s=42, zorder=3)
            ax.text(
                0.012,
                yi,
                s,
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
                color="#222222",
            )
        else:
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.1, zorder=2)
            ax.plot(
                [lo, lo],
                [yi - 0.14, yi + 0.14],
                color=col,
                linewidth=1.4,
                zorder=2,
            )
            ax.plot(
                [hi, hi],
                [yi - 0.14, yi + 0.14],
                color=col,
                linewidth=1.4,
                zorder=2,
            )
            ax.scatter([d_pt], [yi], color=col, s=38, zorder=3)
            ax.text(
                hi + 0.008,
                yi,
                s,
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
                color="#222222",
            )
        print(
            f"{title[:2]} | {label:34s}: ΔF0.5 = {d_pt:+.3f} [{lo:+.2f};"
            f" {hi:+.2f}]"
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("$\\Delta F_{0.5}$ (95% ДІ)", fontsize=10.5)
    ax.set_xlim(*xlim)
    ax.grid(axis="x", linestyle="-", alpha=0.22, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

ax1.set_yticks(yy)
ax1.set_yticklabels([m[2] for m in MODELS], fontsize=10, color="#111111")

fig.suptitle(
    "Різниця метрики $\\Delta F_{0.5}$ відносно базових варіантів на"
    " контрольній вибірці (316 пар)",
    fontsize=11.5,
    fontweight="bold",
    x=0.58,
    y=1.02,
)
plt.tight_layout()
plt.savefig(
    V3 + "figures/fig_3_9b_bootstrap_diffs.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3_DIR = "../data/v3"

res = pd.read_csv(f"{V3_DIR}/test_results.csv", index_col="модель")
sc = pd.read_csv(f"{V3_DIR}/test_scores.csv").merge(
    pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")[
        ["pair_id", "depth", "stratum_r"]
    ],
    on="pair_id",
)
y = (sc["label"].astype(str) == "1").astype(int).values

OLD, BASE, MID, BEST = (
    "MiniLM, старий поріг 0.70",
    "MiniLM (готова)",
    "MiniLM-дотр-ролі",
    "крос-дотр",
)
MAP = {BASE: "cos_minilm", OLD: "cos_minilm"}
pred = {
    n: sc[MAP.get(n, n)].values >= res.loc[n, "поріг"]
    for n in [OLD, BASE, MID, BEST]
}


def pr(mask, n):
    yy, pp = y[mask], pred[n][mask]
    tp = (pp & (yy == 1)).sum()
    p = (tp / pp.sum() * 100) if pp.sum() else 0.0
    r = (tp / (yy == 1).sum() * 100) if (yy == 1).sum() else 0.0
    return p, r


# 5 змістовних підгруп (з назвами як у 3.1.2)
slices = [
    ("Часті вимоги\n(≥ 10 згадок)", sc["stratum_r"].eq("часта").values),
    ("Рідкісні вимоги\n(< 10 згадок)", sc["stratum_r"].eq("рідкісна").values),
    ("Лексично схожі пари\n(спільні слова)", sc["depth"].eq("lex").values),
    ("Найближчі за схожістю\n(позиції 1–10)", sc["depth"].eq("1_10").values),
    ("Помірно близькі\n(позиції 11–50)", sc["depth"].eq("11_50").values),
][::-1]

group_labels = [
    f"{name}\n({int(m.sum())} пар, {int(y[m].sum())} збігів)"
    for name, m in slices
]

models = [
    (BEST, "Крос-енкодер (донавчений)", "#1F568D"),
    (MID, "MiniLM (донавч., префікси)", "#3B75AF"),
    (BASE, "MiniLM (без донавчання, θ = 0,839)", "#7FA6C9"),
    (OLD, "MiniLM (базова, θ = 0,70)", "#C0392B"),
]

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

yy = np.arange(len(slices))
h = 0.19
offsets = [1.5 * h, 0.5 * h, -0.5 * h, -1.5 * h]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), sharey=True)
fig.patch.set_facecolor("white")

for (key, label, color), dy in zip(models, offsets):
    p_vals = [pr(m, key)[0] for _, m in slices]
    r_vals = [pr(m, key)[1] for _, m in slices]
    b1 = ax1.barh(
        yy + dy, p_vals, height=h * 0.92, color=color, label=label, zorder=3
    )
    b2 = ax2.barh(
        yy + dy, r_vals, height=h * 0.92, color=color, label=label, zorder=3
    )
    for ax, bars in ((ax1, b1), (ax2, b2)):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 1.2,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.0f}%",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

ax1.set_yticks(yy)
ax1.set_yticklabels(group_labels, fontsize=9.8, color="#111111")
ax1.set_xlim(0, 98)
ax2.set_xlim(0, 102)

ax1.set_xlabel("Точність (Precision), %", fontsize=10.5, labelpad=6)
ax2.set_xlabel("Повнота (Recall), %", fontsize=10.5, labelpad=6)
ax1.set_title(
    "а) Точність за підгрупами контрольної вибірки",
    fontsize=11.5,
    fontweight="bold",
    pad=10,
)
ax2.set_title(
    "б) Повнота за підгрупами контрольної вибірки",
    fontsize=11.5,
    fontweight="bold",
    pad=10,
)

for ax in (ax1, ax2):
    ax.grid(axis="x", linestyle="-", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=9.8,
    bbox_to_anchor=(0.55, 1.03),
)

plt.tight_layout()
plt.subplots_adjust(top=0.84, wspace=0.08)
plt.savefig(
    f"{V3_DIR}/figures/fig_3_9c_subgroups.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()

# %%
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.8,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
})

BLUE = '#1F568D'
LIGHT_BLUE = '#6B99C5'
GRAY = '#666666'

x = np.array([0, 1, 2])
x_labels = [
    '25% вибірки\n(~353 пари)',
    '50% вибірки\n(~729 пар)',
    '100% вибірки\n(1 469 пар)',
]

ce_mean = np.array([0.726, 0.802, 0.812])
ce_lo = np.array([0.718, 0.793, 0.785])
ce_hi = np.array([0.730, 0.808, 0.830])

ml_mean = np.array([0.667, 0.650, 0.667])
ml_lo = np.array([0.638, 0.638, 0.660])
ml_hi = np.array([0.686, 0.664, 0.676])

base_val = 0.644

fig, ax = plt.subplots(figsize=(7.4, 3.3))
fig.patch.set_facecolor('white')

# Крос-енкодер
ax.fill_between(x, ce_lo, ce_hi, color=BLUE, alpha=0.14, zorder=2)
ax.plot(
    x,
    ce_mean,
    color=BLUE,
    marker='D',
    markersize=5.8,
    linewidth=1.9,
    label='Крос-енкодер (донавчений)',
    zorder=4,
)
for xi, ym, yhi in zip(x, ce_mean, ce_hi):
    ax.text(
        xi,
        yhi + 0.007,
        f'{ym:.3f}'.replace('.', ','),
        ha='center',
        va='bottom',
        fontsize=8.3,
        fontweight='bold',
        color=BLUE,
    )

# MiniLM із префіксами
ax.fill_between(x, ml_lo, ml_hi, color=LIGHT_BLUE, alpha=0.18, zorder=2)
ax.plot(
    x,
    ml_mean,
    color=LIGHT_BLUE,
    marker='o',
    markersize=5.8,
    linewidth=1.9,
    label='MiniLM (донавч., префікси)',
    zorder=4,
)
for xi, ym, yhi in zip(x, ml_mean, ml_hi):
    ax.text(
        xi,
        yhi + 0.006,
        f'{ym:.3f}'.replace('.', ','),
        ha='center',
        va='bottom',
        fontsize=8.3,
        fontweight='bold',
        color='#2B5B84',
    )

# Орієнтир MiniLM без донавчання
ax.axhline(
    base_val,
    color=GRAY,
    linestyle='--',
    linewidth=1.1,
    alpha=0.85,
    label='MiniLM (без донавчання): 0,644',
    zorder=1,
)

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=8.6)
ax.set_xlim(-0.22, 2.22)
ax.set_ylim(0.61, 0.865)
ax.set_ylabel('$F_{0.5}$ на валідаційній вибірці', fontsize=8.8)
ax.set_xlabel('Обсяг навчальної вибірки (train_manual)', fontsize=8.8)

ax.grid(axis='y', linestyle='-', alpha=0.25, zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.legend(
    loc='upper left',
    frameon=True,
    facecolor='white',
    edgecolor='#E0E0E0',
    fontsize=8.2,
)

plt.tight_layout()
plt.savefig(
    '../figures/fig_3_10_learning_curve.png',
    dpi=300,
    bbox_inches='tight',
    facecolor='white',
)
plt.show()

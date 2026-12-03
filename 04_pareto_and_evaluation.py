# %% [markdown]
# # 04. Багатокритеріальний підбір параметрів (α, θ, δ) та контрольне порівняння A–D
# 
# Відповідає підрозділам **3.3** та **3.4** магістерської роботи:
# - підбір $\alpha$ (вакансії), $\theta$ (навички) та $\delta$ (курси) методом ідеальної точки на фронті Парето;
# - перевірка фронтів еволюційним алгоритмом NSGA-II (`pymoo`);
# - фінальне порівняння початкової (`A`) і підібраної (`D`) конфігурацій + проміжних версій `B`, `C` із критерієм Вілкоксона.

# %% [markdown]
# ## 1. Налаштування ваги α на 25 сценаріях

# %%
import pandas as pd, numpy as np, json
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.cluster import KMeans

ROOT = "../data/"
S4 = ROOT + "step4/"
ALPHAS = [0.4, 0.55, 0.7, 0.85]
TOP = 3
N_NEAR, N_FAR = 12, 13
SEED = 33

jobs = pd.read_parquet(ROOT + "step1/jobs_30k.parquet").reset_index(drop=True)
J = np.load(ROOT + "step1/job_embeddings.npy")
prof = pd.read_csv(S4 + "profiles_v3.csv")
key_c = pd.read_csv(S4 + "vacancy_labeling_key.csv")
cfg = json.load(open(ROOT + "v3/matcher_config.json"))
THETA = cfg["threshold_theta"]

mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
bge = SentenceTransformer("BAAI/bge-small-en-v1.5")
mp = cfg["model_path"]
ce = CrossEncoder(mp if mp.startswith("/") else ROOT + mp)

def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
def enc(m, t): return nrm(m.encode(list(t), batch_size=64, show_progress_bar=False))

# ---------- вектори профілів і цілей ----------
def skills_of(r): return [s.strip() for s in str(r).split(";") if s.strip()]
def profile_vec(row, mode="join"):
    sk = skills_of(row["skills"])
    sv = enc(mini, [", ".join(sk)])[0] if mode == "join" else nrm(enc(mini, sk).mean(0))
    tv = enc(mini, [row["current_role"]])[0]
    return nrm(2.0 * sv + 0.5 * tv)
def target_vec(role):
    t = [f"Job title: {role}", f"Position: {role}", f"I am looking for a job as {role}"]
    return nrm(enc(mini, t).mean(0))

src_sk = dict(zip(jobs["job_link"], jobs["job_skills"]))
def topk(p, q, alpha, source_link, k=TOP):
    sc = alpha * (J @ q) + (1 - alpha) * (J @ p)
    out, seen = [], set()
    for j in np.argsort(-sc)[:400]:
        r = jobs.iloc[j]
        if r["job_link"] == source_link: continue
        if str(r["job_skills"]) == str(src_sk.get(source_link)): continue
        if r["job_text"] in seen: continue
        seen.add(r["job_text"]); out.append(int(j))
        if len(out) == k: break
    return out

# ---------- 0. ПЕРЕВІРКА: чи відтворюємо старі контрольні рекомендації ----------
ctrl_ids = key_c["scenario_id"].unique()
pc = prof[prof["scenario_id"].isin(ctrl_ids)]
hit = tot = 0
for _, r in pc.iterrows():
    got = set(topk(profile_vec(r), target_vec(r["target_role"]), 0.7, r["source_job_link"]))
    exp = set(key_c[(key_c.scenario_id == r["scenario_id"]) & (key_c.rank_a07 > 0)]["job"])
    hit += len(got & exp); tot += len(exp)
print(f"відтворення рекомендацій: {hit/tot:.1%}")
assert hit / tot >= 0.9, "Новий код не збігається зі старим"

# ---------- крос-енкодер (порядок пари: вимога, навичка) і збіг із real_proxy ----------
def ce_scores(reqs, skills):
    pairs = [(r, s) for r in reqs for s in skills]
    return ce.predict(pairs, batch_size=64, show_progress_bar=False).reshape(len(reqs), len(skills)).max(1)
def reqs_of(j): return [x.strip() for x in str(jobs.iloc[j]["job_skills"]).split(",") if x.strip()]
chk = key_c.merge(pc[["scenario_id", "skills"]], on="scenario_id").head(40)
err = [abs((ce_scores(reqs_of(r["job"]), skills_of(r["skills"])) >= THETA).mean() - r["real_proxy"])
       for _, r in chk.iterrows()]
print(f"середня розбіжність із старим Realism: {np.mean(err):.4f}")
assert np.mean(err) < 0.02, "Крос-енкодер рахує не так, як раніше"

# ---------- 1. Відбір 25 налаштувальних сценаріїв ----------
ctrl_split = prof[prof["scenario_id"].isin(ctrl_ids)]["split"].unique()
tun = prof[~prof["split"].isin(ctrl_split)].copy()
ctrl_roles = set(pc["target_role"]) | set(pc["current_role"])
tun = tun[~tun["target_role"].isin(ctrl_roles) & ~tun["current_role"].isin(ctrl_roles)]
print("налаштувальних сценаріїв у пулі:", len(tun), "| типи:", tun["type"].value_counts().to_dict())

roles = sorted(tun["target_role"].unique())
cl = KMeans(10, random_state=SEED, n_init=10).fit_predict(enc(bge, roles))
tun["cluster"] = tun["target_role"].map(dict(zip(roles, cl)))
rng = np.random.default_rng(SEED)

def pick(df, n, used_t):
    chosen, cur_cnt = [], {}
    df = df.sample(frac=1, random_state=SEED)
    by_c = {c: list(g.index) for c, g in df.groupby("cluster")}
    while len(chosen) < n and any(by_c.values()):
        for c in list(by_c):
            while by_c[c]:
                i = by_c[c].pop(0); r = df.loc[i]
                if r["target_role"] in used_t or cur_cnt.get(r["current_role"], 0) >= 2:
                    continue
                chosen.append(i); used_t.add(r["target_role"])
                cur_cnt[r["current_role"]] = cur_cnt.get(r["current_role"], 0) + 1
                break
            if len(chosen) == n: break
    return chosen

near = [t for t in tun["type"].unique() if "близ" in str(t)][0]
far = [t for t in tun["type"].unique() if "дал" in str(t)][0]
used_targets = set()
sel_near = pick(tun[tun["type"] == near], N_NEAR, used_targets)
sel_far = pick(tun[tun["type"] == far], N_FAR, used_targets)
sel = tun.loc[sel_near + sel_far].reset_index(drop=True)
assert sel["target_role"].is_unique
assert len(sel) == N_NEAR + N_FAR, f"обрано лише {len(sel)} сценаріїв"
print("обрано сценаріїв:", len(sel), "| кластерів ролей:", sel["cluster"].nunique())

# ---------- 2. Рекомендації, проксі, сирі оцінки крос-енкодера ----------
recs = {}
for _, r in sel.iterrows():
    p, q = profile_vec(r), target_vec(r["target_role"])
    for a in ALPHAS:
        for rank, j in enumerate(topk(p, q, a, r["source_job_link"]), 1):
            recs.setdefault((r["scenario_id"], j), {})[a] = rank
S = sel.set_index("scenario_id")
rows = []
for (sid, j), rk in recs.items():
    reqs = reqs_of(j); sk = skills_of(S.loc[sid, "skills"])
    m = ce_scores(reqs, sk) if reqs and sk else np.array([])
    asp = float((enc(bge, [jobs.iloc[j]["job_title"]]) @ enc(bge, [S.loc[sid, "target_role"]]).T)[0, 0])
    rows.append(dict(scenario_id=sid, type=S.loc[sid, "type"], job=j, asp_proxy=asp,
                     real_proxy=float((m >= THETA).mean()) if len(m) else 0.0,
                     ce_max=json.dumps([round(float(x), 4) for x in m]),
                     requirements=json.dumps(reqs, ensure_ascii=False),
                     **{f"rank_a{int(a*100):03d}": rk.get(a, 0) for a in ALPHAS}))
k = pd.DataFrame(rows)

# ---------- 3. Сліпий файл ----------
order_sc = list(rng.permutation(k["scenario_id"].unique()))
k["so"] = k["scenario_id"].map({s: i for i, s in enumerate(order_sc)})
k = k.assign(rnd=rng.random(len(k))).sort_values(["so", "rnd"]).reset_index(drop=True)
k.insert(0, "n", np.arange(1, len(k) + 1))
blind = pd.DataFrame({
    "n": k["n"],
    "current_role": k["scenario_id"].map(S["current_role"]),
    "profile_skills": k["scenario_id"].map(S["skills"]),
    "target_role": k["scenario_id"].map(S["target_role"]),
    "vacancy_title": [jobs.iloc[j]["job_title"] for j in k["job"]],
    "vacancy_requirements": [jobs.iloc[j]["job_skills"] for j in k["job"]],
    "fit": "", "reach": "", "comment": ""})
blind.to_csv(S4 + "vacancy_labeling_tun.csv", index=False)
k.drop(columns=["so", "rnd"]).to_csv(S4 + "vacancy_labeling_tun_key.csv", index=False)
sel.to_csv(S4 + "vacancy_tun_scenarios.csv", index=False)

print(f"\nсценаріїв: {k.scenario_id.nunique()} | рядків для розмітки: {len(k)} | "
      f"у середньому на сценарій: {len(k)/k.scenario_id.nunique():.1f}")
print(sel[["type", "current_role", "target_role"]].to_string())

# %%
import pandas as pd, numpy as np, json, re
from scipy.stats import spearmanr

BASE = "../data/"
THETA = json.load(open("../data/matcher_config.json"))["threshold_theta"]
hum = pd.read_csv(BASE + "vacancy_labeling_tun_human.csv", sep=None, engine="python")
key = pd.read_csv(BASE + "vacancy_labeling_tun_key.csv")
rng = np.random.default_rng(11)

# ---------- 0. Перевірка файлу ----------
hum["fit"] = pd.to_numeric(hum["fit"], errors="coerce")
hum["reach"] = pd.to_numeric(hum["reach"], errors="coerce")
print("рядків:", len(hum), "| очікувалось:", len(key))
print("порожніх fit/reach:", hum["fit"].isna().sum(), "/", hum["reach"].isna().sum())
bad = hum[~hum["fit"].isin([0, 1, 2]) | ~hum["reach"].isin([0, 1, 2])]
print("недопустимих значень:", len(bad))
assert len(bad) == 0 and len(hum) == len(key), "Виправ файл"

unread = hum["comment"].astype(str).str.contains("нерозбірл", case=False, na=False)
print("рядків «нерозбірливо» (виключаємо):", int(unread.sum()))
d = key.merge(hum[["n", "fit", "reach"]], on="n")
d = d[~d["n"].isin(hum.loc[unread, "n"])].copy()
d["good"] = ((d["fit"] >= 1) & (d["reach"] >= 1)).astype(float)
print("у аналізі:", len(d), "рядків,", d["scenario_id"].nunique(), "сценаріїв")
print("\nfit x reach:"); print(pd.crosstab(d["fit"], d["reach"]))

# ---------- 1. Вибір alpha ----------
rank_cols = sorted(c for c in d.columns if c.startswith("rank_a"))
alphas = {c: int(c[-3:]) / 100 for c in rank_cols}
scen = d["scenario_id"].unique()
M = {}
for c, a in alphas.items():
    g = d[d[c] > 0].groupby("scenario_id")[["fit", "reach", "good"]].mean()
    M[a] = g.reindex(scen)
print("\n===== 1. ВИБІР alpha (людські оцінки, налаштувальні сценарії) =====")
rows = []
for a, g in M.items():
    r = {"alpha": a, "вакансій": int((d[[c for c, x in alphas.items() if x == a][0]] > 0).sum())}
    for m in ["fit", "reach", "good"]:
        v = g[m].dropna().values
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]
        r[m] = f"{v.mean():.3f} [{np.percentile(bs,2.5):.2f}; {np.percentile(bs,97.5):.2f}]"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

mean_good = {a: M[a]["good"].mean() for a in M}
best = max(mean_good, key=mean_good.get)
tied = [best]
print(f"\nнайбільша частка придатних: alpha={best} ({mean_good[best]:.3f})")
for a in M:
    if a == best: continue
    diff = (M[best]["good"] - M[a]["good"]).dropna().values
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    istotna = lo > 0
    print(f"  alpha={best} проти {a}: різниця {diff.mean():+.3f} [{lo:+.3f}; {hi:+.3f}] -> "
          f"{'істотно краще' if istotna else 'рівні'}")
    if not istotna: tied.append(a)
choice = max(tied, key=lambda a: M[a]["fit"].mean())
print(f"\nрівні за правилом: {sorted(tied)} -> за правилом обираємо alpha = {choice} (найвищий fit серед рівних)")

# ---------- 2. Варіанти Realism ----------
print("\n===== 2. ВАРІАНТИ REALISM ПРОТИ reach =====")
NONSKILL = re.compile(r"insurance|vacation|paid time off|\bpto\b|401|pension|salary|bonus|benefit|holiday|"
                      r"leave of|coverage|stock purchase|incentive|discount|healthcare|dental|vision|disability|"
                      r"clearance|right to work|driver|licen[sc]e|disclosure|barring|\bdbs\b|registration|"
                      r"\bnvq\b|years of|travel|full.?time|day job|relocation|visa|citizen|awards?|"
                      r"matching gifts|adoption|scheme|refer a friend|work environment|competitive", re.I)
def variants(r):
    ce = np.array(json.loads(r["ce_max"]), dtype=float)
    reqs = json.loads(r["requirements"])
    if len(ce) == 0 or len(ce) != len(reqs):
        return pd.Series({"R0 поточний (поріг θ)": 0, "R1 м'яка (середнє)": 0, "R2a поріг 0.5": 0,
                          "R2b поріг 0.6": 0, "R3 м'яка лише навички": 0, "_removed": 0, "_n": 0})
    keep = np.array([not NONSKILL.search(q) for q in reqs])
    ce3 = ce[keep] if keep.any() else ce
    return pd.Series({"R0 поточний (поріг θ)": (ce >= THETA).mean(), "R1 м'яка (середнє)": ce.mean(),
                      "R2a поріг 0.5": (ce >= 0.5).mean(), "R2b поріг 0.6": (ce >= 0.6).mean(),
                      "R3 м'яка лише навички": ce3.mean(), "_removed": (~keep).sum(), "_n": len(ce)})
V = d.apply(variants, axis=1)
d = pd.concat([d, V], axis=1)
print(f"відфільтровано як не-навички: {int(d['_removed'].sum())} з {int(d['_n'].sum())} вимог "
      f"({d['_removed'].sum()/d['_n'].sum():.1%})")
bad_req = [q for r in key["requirements"] for q in json.loads(r) if NONSKILL.search(q)]
print("приклади відфільтрованого:", list(pd.Series(bad_req).drop_duplicates().head(12)))

groups = {s: g for s, g in d.groupby("scenario_id")}
vnames = [c for c in V.columns if not c.startswith("_")]
out_rows, res = [], {}
for v in vnames:
    rho = spearmanr(d[v], d["reach"]).correlation
    bs = []
    for _ in range(1500):
        s = pd.concat([groups[x] for x in rng.choice(scen, len(scen))])
        bs.append(spearmanr(s[v], s["reach"]).correlation)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    within = [spearmanr(g[v], g["reach"]).correlation for g in groups.values()
              if g[v].nunique() > 1 and g["reach"].nunique() > 1]
    out_rows.append({"варіант": v, "Спірмен": round(rho, 3), "інтервал": f"[{lo:.3f}; {hi:.3f}]",
                     "усередині сценаріїв": round(np.mean(within), 3)})
    res[v] = float(rho)
print(pd.DataFrame(out_rows).to_string(index=False))
best_v = max(res, key=res.get)
print(f"\nнайкращий варіант за правилом: {best_v} (Спірмен {res[best_v]:.3f})")
print("критерій >= 0.5 і нижня межа > 0.3 перевіряється один раз на контрольних сценаріях, не тут")

# ---------- 3. Додатково: Aspiration на цих мітках ----------
rho = spearmanr(d["asp_proxy"], d["fit"]).correlation
print(f"\nдодатково: Aspiration ~ fit на налаштувальних мітках: Спірмен = {rho:.3f}")

json.dump({"alpha_by_rule": float(choice), "tied": [float(x) for x in sorted(tied)],
           "mean_good": {str(a): float(v) for a, v in mean_good.items()},
           "realism_variant": best_v, "realism_spearman": res},
          open(BASE + "alpha_realism_choice_human.json", "w"), ensure_ascii=False, indent=2)
d.drop(columns=["ce_max", "requirements"]).to_csv(BASE + "vacancy_tun_analysis.csv", index=False)
print("\nЗбережено: alpha_realism_choice_human.json, vacancy_tun_analysis.csv")

# %%
import pandas as pd, numpy as np, json
from sentence_transformers import SentenceTransformer

ROOT = "../data/"
S4 = ROOT + "step4/"
jobs = pd.read_parquet(ROOT + "step1/jobs_30k.parquet").reset_index(drop=True)
J = np.load(ROOT + "step1/job_embeddings.npy")
prof = pd.read_csv(S4 + "profiles_v3.csv")

# ---------- 1. Об'єднуємо мітки: старі 175 + нові 62 ----------
def load(key, hum):
    k = pd.read_csv(S4 + key); h = pd.read_csv(S4 + hum)
    h.columns = [c.strip().lower() for c in h.columns]
    h = h[["n", "fit", "reach"]]
    return k[["n", "scenario_id", "job"]].merge(h, on="n", how="left")
L = pd.concat([load("vacancy_labeling_tun_key.csv", "vacancy_labeling_tun_human.csv"),
               load("vacancy_labeling_tun2_key.csv", "vacancy_labeling_tun2_human.csv")], ignore_index=True)
L["job"] = L["job"].astype(int)
print("рядків міток:", len(L), "| порожніх fit/reach:", int(L[["fit", "reach"]].isna().sum().sum()))
print("значення fit:", L["fit"].value_counts().to_dict(), "| reach:", L["reach"].value_counts().to_dict())
assert L[["fit", "reach"]].notna().all().all(), "є порожні оцінки: покажи мені, які n"
assert L["fit"].isin([0, 1, 2]).all() and L["reach"].isin([0, 1, 2]).all(), "оцінки мають бути 0, 1 або 2"
assert not L.duplicated(["scenario_id", "job"]).any(), "повтори пар у мітках"
lab = {(r.scenario_id, r.job): (r.fit, r.reach) for r in L.itertuples()}

# ---------- 2. Top-3 для кожного α у 25 сценаріях ----------
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
def enc(t): return nrm(mini.encode(list(t), batch_size=64, show_progress_bar=False))
def skills_of(r): return [s.strip() for s in str(r).split(";") if s.strip()]
def profile_vec(row):
    sv = enc([", ".join(skills_of(row["skills"]))])[0]; tv = enc([row["current_role"]])[0]
    return nrm(2.0 * sv + 0.5 * tv)
def target_vec(role):
    return nrm(enc([f"Job title: {role}", f"Position: {role}", f"I am looking for a job as {role}"]).mean(0))
src_sk = dict(zip(jobs["job_link"], jobs["job_skills"]))
def topk(p_, q_, alpha, link, k=3):
    sc = alpha * (J @ q_) + (1 - alpha) * (J @ p_); out, seen = [], set()
    for j in np.argsort(-sc)[:400]:
        r = jobs.iloc[j]
        if r["job_link"] == link or str(r["job_skills"]) == str(src_sk.get(link)) or r["job_text"] in seen: continue
        seen.add(r["job_text"]); out.append(int(j))
        if len(out) == k: break
    return out

grid = [round(a, 2) for a in np.arange(0.30, 0.96, 0.05)]
sids = list(L["scenario_id"].unique())
pt = prof[prof["scenario_id"].isin(sids)].set_index("scenario_id")
res = {a: {"fit": [], "reach": [], "good": []} for a in grid}
for sid in sids:
    r = pt.loc[sid]; p_, q_ = profile_vec(r), target_vec(r["target_role"])
    for a in grid:
        js = topk(p_, q_, a, r["source_job_link"])
        v = [lab[(sid, j)] for j in js]                      # KeyError означало б, що чогось не розмічено
        res[a]["fit"].append(np.mean([x[0] for x in v])); res[a]["reach"].append(np.mean([x[1] for x in v]))
        res[a]["good"].append(np.mean([(x[0] >= 1) and (x[1] >= 1) for x in v]))
print("усі Top-3 мають мітки: так | сценаріїв:", len(sids))

# ---------- 3. Показники по α, бутстреп по сценаріях ----------
rng = np.random.default_rng(2026); B = 2000; n = len(sids)
W = rng.integers(0, n, size=(B, n))
arr = {a: {m: np.array(res[a][m]) for m in res[a]} for a in grid}
print("\nα | fit [95% ДІ] | reach [95% ДІ] | частка придатних [95% ДІ] | придатних проти α=0.70")
for a in grid:
    line = f"{a:.2f} |"
    for m in ["fit", "reach", "good"]:
        bs = arr[a][m][W].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        line += f" {arr[a][m].mean():.3f} [{lo:.2f}; {hi:.2f}] |"
    d = (arr[a]["good"][W].mean(1) - arr[0.70]["good"][W].mean(1)); lo, hi = np.percentile(d, [2.5, 97.5])
    line += f" {arr[a]['good'].mean() - arr[0.70]['good'].mean():+.3f} [{lo:+.2f}; {hi:+.2f}]"
    print(line)

json.dump({str(a): {m: [float(x) for x in res[a][m]] for m in res[a]} for a in grid} | {"scenario_ids": sids},
          open(S4 + "vacancy_alpha_grid.json", "w"), ensure_ascii=False)
print("\nЗбережено: vacancy_alpha_grid.json")

# %% [markdown]
# ## 2. Фронти Парето та перевірка алгоритмом NSGA-II

# %%
import subprocess, sys
try:
    import pymoo
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymoo"])
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT = "../data/"
V3, S4 = ROOT + "v3/", ROOT + "step4/"
START = {"alpha": 0.70, "theta": 0.75, "delta": 0.45}
CHOSEN = {"alpha": 0.50, "theta": 0.627, "delta": 0.598}
def read(p): return pd.read_csv(p, sep=None, engine="python")
def f05(P, R): return 0 if P + R == 0 else 1.25 * P * R / (0.25 * P + R)
def front_idx(pts): return NonDominatedSorting().do(np.asarray(pts, float), only_non_dominated_front=True)
def is_nd(pt, pts):
    pts = np.asarray(pts); return not np.any(np.all(pts <= pt + 1e-12, axis=1) & np.any(pts < pt - 1e-12, axis=1))

# ===== θ: f1 і f2 на валідації =====
ann = read(V3 + "annotation_main_human.csv"); ann["label"] = ann["label"].astype(str).str.strip().str.upper()
vs = pd.read_csv(V3 + "val_scores_cross.csv").merge(ann[ann["label"].isin(["0", "1"])][["pair_id", "label"]], on="pair_id")
yv, sv_ = vs["label"].astype(int).values, vs["крос-дотр"].values
print("валідаційних пар:", len(vs))
def theta_m(th):
    pr = sv_ >= th; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum(); fn = (~pr & (yv == 1)).sum()
    if tp + fp == 0 or tp + fn == 0: return None
    P, R = tp / (tp + fp), tp / (tp + fn); return 1 - P, 1 - R, f05(P, R)

# ===== δ: f3 і покриття (налаштувальна частина курсів, ваги по клітинах) =====
def nz(x): return str(x).strip().upper()
k1 = pd.read_csv(S4 + "course_labeling_key.csv").merge(pd.read_csv(S4 + "course_labeling_human.csv")[["№", "label"]], on="№")
k2 = pd.read_csv(S4 + "course_labeling_r2_key.csv").merge(pd.read_csv(S4 + "course_labeling_r2_human.csv")[["№", "label"]], on="№")
c = pd.concat([k1, k2], ignore_index=True); c["label"] = c["label"].map(nz)
c = c.drop_duplicates(["split", "skill"]); c = c[(c["split"] == "tuning") & c["label"].isin(["1", "0", "N"])].copy()
cp = pd.read_csv(S4 + "course_pool_sims.csv"); cp = cp[cp["split"] == "tuning"].sort_values("sim", ascending=False).drop_duplicates("skill")
bandf = lambda s: np.where(s < 0.5, "<0.50", np.where(s < 0.6, "0.50-0.60", "0.60+"))
cp["band"] = bandf(cp["sim"].values); c["band"] = bandf(c["sim"].values)
c = c.join(cp.groupby(["freq", "band"]).size().rename("N"), on=["freq", "band"]).dropna(subset=["N"])
c["w"] = c["N"] / c.groupby(["freq", "band"])["N"].transform("size")
cs, cw, cl = c["sim"].values, c["w"].values, c["label"].values; NT = len(cp)
print("розмічених навичок для δ:", len(c))
def delta_m(de):
    sh = cs >= de; rel = (cw * sh * (cl == "1")).sum(); den = (cw * sh * np.isin(cl, ["1", "0"])).sum()
    if den == 0: return None
    tot = (cw * (cl == "1")).sum(); P, R = rel / den, rel / tot
    return 1 - P, rel / NT, f05(P, R)             # f3, покриття, F0.5

# ===== α: fit, reach з твоїх оцінок (14 значень) =====
G = json.load(open(S4 + "vacancy_alpha_grid.json"))
AL = sorted(float(k) for k in G if k != "scenario_ids")
def gk(a): return f"{a:g}" if f"{a:g}" in G else str(a)
FIT = np.array([np.mean(G[gk(a)]["fit"]) for a in AL]); REA = np.array([np.mean(G[gk(a)]["reach"]) for a in AL])

TH = [(t, theta_m(t)) for t in np.arange(0.30, 0.9501, 0.005)]; TH = [(t, m) for t, m in TH if m]
DE = [(d, delta_m(d)) for d in np.arange(0.30, 0.8001, 0.005)]; DE = [(d, m) for d, m in DE if m]
tp_ = np.array([[m[0], m[1]] for _, m in TH]); dp_ = np.array([[m[0], -m[1]] for _, m in DE]); ap_ = np.column_stack([-FIT, -REA])
fth, fde, fal = front_idx(tp_), front_idx(dp_), front_idx(ap_)
ths = np.array([t for t, _ in TH]); des = np.array([d for d, _ in DE])
print(f"точок на фронті: θ {len(fth)} з {len(TH)} | δ {len(fde)} з {len(DE)} | α {len(fal)} з {len(AL)}")
print("α на фронті:", [AL[i] for i in sorted(fal)])

def nearest(arr, v): return int(np.argmin(np.abs(arr - v)))
nearest_f05 = lambda M: int(np.argmax([m[2] for _, m in M]))
def report(name, arr, pts, front, M, key, start, chosen, labels):
    pts = np.array(pts); f = pts[front]
    n01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    dist = np.sqrt(sum(n01(f[:, j]) ** 2 for j in range(2)))
    ideal = arr[front][int(dist.argmin())]; best = arr[nearest_f05(M)]
    print(f"\n--- {name} ---")
    for lab, v in [("старт", start), ("обране D", chosen)]:
        i = nearest(arr, v); m = M[i][1]
        print(f"{lab} {key}={v}: {labels[0]}={m[0]:.3f}, {labels[1]}={abs(m[1]):.3f}, F0.5={m[2]:.3f} | на фронті: {'так' if is_nd(pts[i], pts) else 'ні'}")
    print(f"оптимум за F0.5: {key}={best:.3f} (F0.5 {max(m[2] for _, m in M):.3f}) | за ідеальною точкою (рівні ваги): {key}={ideal:.3f}")
report("θ (навички, валідація)", ths, tp_, fth, TH, "θ", START["theta"], CHOSEN["theta"], ["f1", "f2"])
report("δ (курси, налаштування)", des, dp_, fde, DE, "δ", START["delta"], CHOSEN["delta"], ["f3", "покриття"])
print("\n--- α (вакансії, налаштування) ---")
for lab, v in [("старт", START["alpha"]), ("обране D", CHOSEN["alpha"])]:
    i = AL.index(v); print(f"{lab} α={v}: fit={FIT[i]:.3f}, reach={REA[i]:.3f} | на фронті: {'так' if is_nd(ap_[i], ap_) else 'ні'}")

# ===== NSGA-II з 6 цілями: чи знаходить він те саме =====
fitn = (FIT - FIT.min()) / (FIT.max() - FIT.min()); rean = (REA - REA.min()) / (REA.max() - REA.min())
ai = lambda x: int(np.clip(round(x[0] * (len(AL) - 1)), 0, len(AL) - 1))
class P6(ElementwiseProblem):
    def __init__(self): super().__init__(n_var=3, n_obj=6, xl=np.array([0, 0.30, 0.30]), xu=np.array([1, 0.95, 0.80]))
    def _evaluate(self, x, out, *a, **k):
        t, d = theta_m(x[1]), delta_m(x[2])
        out["F"] = [9.0] * 6 if (t is None or d is None) else [t[0], t[1], d[0], -d[1], 1 - fitn[ai(x)], 1 - rean[ai(x)]]
res = minimize(P6(), NSGA2(pop_size=150), ("n_gen", 120), seed=1, verbose=False)
Xn = res.X; aln = {AL[ai(x)] for x in Xn}
okt = [x for x in Xn if theta_m(x[1]) is not None]; okd = [x for x in Xn if delta_m(x[2]) is not None]
on_th = np.mean([is_nd(np.array([theta_m(x[1])[0], theta_m(x[1])[1]]), tp_) for x in okt])
on_de = np.mean([is_nd(np.array([delta_m(x[2])[0], -delta_m(x[2])[1]]), dp_) for x in okd])
print(f"\nNSGA-II (6 цілей): розв'язків {len(Xn)} | θ у межах {Xn[:,1].min():.3f}-{Xn[:,1].max():.3f}, "
      f"δ {Xn[:,2].min():.3f}-{Xn[:,2].max():.3f}, α серед {len(aln)} значень | "
      f"частка θ на точному фронті {on_th:.0%}, δ {on_de:.0%}")

# ===== Графіки =====
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
def panel(a, pts, front, sy, sel, xl, yl, tt):
    a.plot(pts[:, 0], pts[:, 1] * sy, ".", color="lightgray", ms=4)
    f = pts[front]; o = np.argsort(f[:, 0]); a.plot(f[o, 0], f[o, 1] * sy, "-o", color="tab:blue", ms=3)
    for (i, mk, col, lb) in sel: a.scatter(pts[i, 0], pts[i, 1] * sy, marker=mk, s=130, color=col, zorder=5, label=lb)
    a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(tt); a.legend(fontsize=8)
panel(ax[0], tp_, fth, 1, [(nearest(ths, START["theta"]), "s", "tab:blue", "старт θ=0.75"), (nearest(ths, CHOSEN["theta"]), "*", "tab:orange", "обране θ=0.627")],
      "f1 (хибно «покрито»)", "f2 (хибні прогалини)", "Крок навичок: фронт θ")
panel(ax[1], dp_, fde, -1, [(nearest(des, START["delta"]), "s", "tab:blue", "старт δ=0.45"), (nearest(des, CHOSEN["delta"]), "*", "tab:orange", "обране δ=0.598")],
      "f3 (нерелевантні серед показаних)", "покриття", "Крок курсів: фронт δ")
ax[2].plot(REA, FIT, "-o", color="gray", ms=4)
for a_, r_, f_ in zip(AL, REA, FIT): ax[2].annotate(f"{a_:.2f}", (r_, f_), xytext=(4, 4), textcoords="offset points", fontsize=7)
ax[2].scatter(REA[AL.index(0.70)], FIT[AL.index(0.70)], marker="s", s=130, color="tab:blue", zorder=5, label="старт α=0.70")
ax[2].scatter(REA[AL.index(0.50)], FIT[AL.index(0.50)], marker="*", s=180, color="tab:orange", zorder=5, label="обране α=0.50")
ax[2].set_xlabel("reach"); ax[2].set_ylabel("fit"); ax[2].set_title("Крок вакансій: компроміс α"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(S4 + "fig_fronts_by_step.png", dpi=150)
json.dump({"front_sizes": {"theta": int(len(fth)), "delta": int(len(fde)), "alpha": int(len(fal))},
           "alpha_on_front": [AL[i] for i in sorted(fal)], "nsga6_solutions": int(len(Xn)),
           "nsga6_theta_on_front": float(on_th), "nsga6_delta_on_front": float(on_de)},
          open(S4 + "fronts_by_step.json", "w"), indent=2)
print("\nЗбережено: fig_fronts_by_step.png, fronts_by_step.json")

# %%
import subprocess, sys
try:
    import pymoo
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymoo"])
import pandas as pd, numpy as np, json
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT = "../data/"
V3, S4 = ROOT + "v3/", ROOT + "step4/"
def read(p): return pd.read_csv(p, sep=None, engine="python")
def f05(P, R): return 0 if P + R == 0 else 1.25 * P * R / (0.25 * P + R)
def front_idx(pts): return NonDominatedSorting().do(np.asarray(pts, float), only_non_dominated_front=True)

# ===== θ (валідація) =====
ann = read(V3 + "annotation_main_human.csv"); ann["label"] = ann["label"].astype(str).str.strip().str.upper()
vs = pd.read_csv(V3 + "val_scores_cross.csv").merge(ann[ann["label"].isin(["0", "1"])][["pair_id", "label"]], on="pair_id")
yv, sv_ = vs["label"].astype(int).values, vs["крос-дотр"].values
def theta_m(th):
    pr = sv_ >= th; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum(); fn = (~pr & (yv == 1)).sum()
    if tp + fp == 0 or tp + fn == 0: return None
    P, R = tp / (tp + fp), tp / (tp + fn); return 1 - P, 1 - R

# ===== δ (налаштування курсів) =====
def nz(x): return str(x).strip().upper()
k1 = pd.read_csv(S4 + "course_labeling_key.csv").merge(pd.read_csv(S4 + "course_labeling_human.csv")[["№", "label"]], on="№")
k2 = pd.read_csv(S4 + "course_labeling_r2_key.csv").merge(pd.read_csv(S4 + "course_labeling_r2_human.csv")[["№", "label"]], on="№")
c = pd.concat([k1, k2], ignore_index=True); c["label"] = c["label"].map(nz)
c = c.drop_duplicates(["split", "skill"]); c = c[(c["split"] == "tuning") & c["label"].isin(["1", "0", "N"])].copy()
cp = pd.read_csv(S4 + "course_pool_sims.csv"); cp = cp[cp["split"] == "tuning"].sort_values("sim", ascending=False).drop_duplicates("skill")
bandf = lambda s: np.where(s < 0.5, "<0.50", np.where(s < 0.6, "0.50-0.60", "0.60+"))
cp["band"] = bandf(cp["sim"].values); c["band"] = bandf(c["sim"].values)
c = c.join(cp.groupby(["freq", "band"]).size().rename("N"), on=["freq", "band"]).dropna(subset=["N"])
c["w"] = c["N"] / c.groupby(["freq", "band"])["N"].transform("size")
cs, cw, cl = c["sim"].values, c["w"].values, c["label"].values; NT = len(cp)
def delta_m(de):
    sh = cs >= de; rel = (cw * sh * (cl == "1")).sum(); den = (cw * sh * np.isin(cl, ["1", "0"])).sum()
    if den == 0: return None
    return 1 - rel / den, -rel / NT                      # f3 і мінус покриття (обидва мінімізуємо)

# ===== α (твої оцінки, 14 значень) =====
G = json.load(open(S4 + "vacancy_alpha_grid.json"))
AL = sorted(float(k) for k in G if k != "scenario_ids")
gk = lambda a: f"{a:g}" if f"{a:g}" in G else str(a)
FIT = np.array([np.mean(G[gk(a)]["fit"]) for a in AL]); REA = np.array([np.mean(G[gk(a)]["reach"]) for a in AL])
ai = lambda x: int(np.clip(round(x * (len(AL) - 1)), 0, len(AL) - 1))

# ===== Точні фронти перебором =====
snap = lambda x: round(float(np.round(x / 0.005) * 0.005), 3)
TH = [(snap(t), theta_m(snap(t))) for t in np.arange(0.30, 0.9501, 0.005)]; TH = [(k, m) for k, m in TH if m]
DE = [(snap(d), delta_m(snap(d))) for d in np.arange(0.30, 0.8001, 0.005)]; DE = [(k, m) for k, m in DE if m]
exact = {
    "θ": {TH[i][0] for i in front_idx([m for _, m in TH])},
    "δ": {DE[i][0] for i in front_idx([m for _, m in DE])},
    "α": {ai_ for ai_ in front_idx(np.column_stack([-FIT, -REA]))},
}
print("точні фронти (перебір): θ", len(exact["θ"]), "| δ", len(exact["δ"]), "| α", len(exact["α"]))

# ===== NSGA-II окремо для кожного кроку (2 цілі) =====
class P2(ElementwiseProblem):
    def __init__(self, fn, xl, xu): super().__init__(n_var=1, n_obj=2, xl=np.array([xl]), xu=np.array([xu])); self.fn = fn
    def _evaluate(self, x, out, *a, **k):
        m = self.fn(x[0]); out["F"] = [9.0, 9.0] if m is None else list(m)
steps = {
    "θ": (lambda x: theta_m(snap(x)), 0.30, 0.95, lambda x: snap(x)),
    "δ": (lambda x: delta_m(snap(x)), 0.30, 0.80, lambda x: snap(x)),
    "α": (lambda x: (-FIT[ai(x)], -REA[ai(x)]), 0.0, 1.0, lambda x: ai(x)),
}
summary = {}
print("\nкрок | seed | унікальних розв'язків NSGA | частка на точному фронті | частка точного фронту знайдена")
for name, (fn, xl, xu, key) in steps.items():
    for sd in [1, 2, 3]:
        res = minimize(P2(fn, xl, xu), NSGA2(pop_size=100), ("n_gen", 100), seed=sd, verbose=False)
        keys = {key(x[0]) for x in res.X}
        prec = len(keys & exact[name]) / len(keys); rec = len(keys & exact[name]) / len(exact[name])
        print(f"{name} | {sd} | {len(keys)} | {prec:.0%} | {rec:.0%}")
        summary[f"{name}_{sd}"] = {"unique": len(keys), "precision": prec, "recall": rec}
json.dump(summary, open(S4 + "nsga2_per_step_check.json", "w"), indent=2)
print("\nЗбережено: nsga2_per_step_check.json")

# %%
import subprocess, sys
try: import pymoo
except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymoo"])
import numpy as np, pandas as pd, json, os, matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
plt.switch_backend("module://matplotlib_inline.backend_inline"); plt.close("all")

ROOT = "../data/"; V3, S4 = ROOT + "v3/", ROOT + "step4/"
START  = {"alpha": 0.70, "theta": 0.70,  "delta": 0.45}
CHOSEN = {"alpha": 0.50, "theta": 0.627, "delta": 0.590}
GREY, BLUE, RED, INK, ORANGE = "#B8BEC4", "#255C99", "#C0392B", "#333333", "#E69F00"
read = lambda p: pd.read_csv(p, sep=None, engine="python")
nz = lambda x: str(x).strip().upper()
nearest = lambda arr, v: int(np.argmin(np.abs(np.asarray(arr) - v)))
snap = lambda x: round(float(np.round(x / 0.005) * 0.005), 3)
def front_idx(pts):                                   # недоміновані точки, усі критерії мінімізуємо
    P = np.asarray(pts, float)
    return [i for i in range(len(P)) if not np.any(np.all(P <= P[i] + 1e-12, axis=1) & np.any(P < P[i] - 1e-12, axis=1))]

# ===== θ: валідація (209 пар) =====
ann = read(V3 + "annotation_main_human.csv"); ann["label"] = ann["label"].map(nz)
vs = pd.read_csv(V3 + "val_scores_cross.csv").merge(ann[ann["label"].isin(["0", "1"])][["pair_id", "label"]], on="pair_id")
yv, sv_ = vs["label"].astype(int).values, vs["крос-дотр"].values
print("валідаційних пар:", len(vs))
def theta_pr(th):
    pr = sv_ >= th; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum(); fn = (~pr & (yv == 1)).sum()
    return None if tp + fp == 0 or tp + fn == 0 else (tp / (tp + fp), tp / (tp + fn))      # точність, повнота

# ===== δ: налаштувальна частина курсів, ваги за комірками =====
k1 = pd.read_csv(S4 + "course_labeling_key.csv").merge(pd.read_csv(S4 + "course_labeling_human.csv")[["№", "label"]], on="№")
k2 = pd.read_csv(S4 + "course_labeling_r2_key.csv").merge(pd.read_csv(S4 + "course_labeling_r2_human.csv")[["№", "label"]], on="№")
c = pd.concat([k1, k2], ignore_index=True); c["label"] = c["label"].map(nz)
c = c.drop_duplicates(["split", "skill"]); c = c[(c["split"] == "tuning") & c["label"].isin(["1", "0", "N"])].copy()
cp = pd.read_csv(S4 + "course_pool_sims.csv"); cp = cp[cp["split"] == "tuning"].sort_values("sim", ascending=False).drop_duplicates("skill")
bandf = lambda s: np.where(s < 0.5, "<0.50", np.where(s < 0.6, "0.50-0.60", "0.60+"))
cp["band"] = bandf(cp["sim"].values); c["band"] = bandf(c["sim"].values)
c = c.join(cp.groupby(["freq", "band"]).size().rename("N"), on=["freq", "band"]).dropna(subset=["N"])
c["w"] = c["N"] / c.groupby(["freq", "band"])["N"].transform("size")
cs, cw, cl = c["sim"].values, c["w"].values, c["label"].values; NT = len(cp)
print("розмічених навичок для δ:", len(c))
def delta_pc(de):
    sh = cs >= de; rel = (cw * sh * (cl == "1")).sum(); den = (cw * sh * np.isin(cl, ["1", "0"])).sum()
    return None if den == 0 else (rel / den, rel / NT)                                     # точність, покриття

# ===== α: fit і reach (14 значень) =====
G = json.load(open(S4 + "vacancy_alpha_grid.json"))
AL = sorted(float(k) for k in G if k != "scenario_ids")
gk = lambda a: f"{a:g}" if f"{a:g}" in G else str(a)
FIT = np.array([np.mean(G[gk(a)]["fit"]) for a in AL]); REA = np.array([np.mean(G[gk(a)]["reach"]) for a in AL])
ai = lambda x: int(np.clip(round(x * (len(AL) - 1)), 0, len(AL) - 1))

TH = [(t, theta_pr(t)) for t in np.arange(0.30, 0.9501, 0.005)]; TH = [(t, m) for t, m in TH if m]
DE = [(d, delta_pc(d)) for d in np.arange(0.30, 0.8001, 0.005)]; DE = [(d, m) for d, m in DE if m]
th_v = np.array([t for t, _ in TH]); th_y = np.array([m[0] for _, m in TH]); th_x = np.array([m[1] for _, m in TH])
de_v = np.array([d for d, _ in DE]); de_y = np.array([m[0] for _, m in DE]); de_x = np.array([m[1] for _, m in DE])
al_v, al_y, al_x = np.array(AL), FIT, REA
fth = front_idx(np.column_stack([-th_y, -th_x])); fde = front_idx(np.column_stack([-de_y, -de_x])); fal = front_idx(np.column_stack([-al_y, -al_x]))
print(f"на фронті: θ {len(fth)} з {len(TH)} | δ {len(fde)} з {len(DE)} | α {len(fal)} з {len(AL)}")

STEPS = [
    dict(name="α", title="а) α: ранжування вакансій", x=al_x, y=al_y, v=al_v, front=sorted(fal),
         xl="Досяжність (reach), середня оцінка 0–2", yl="Відповідність (fit), середня оцінка 0–2", key="alpha"),
    dict(name="θ", title="б) θ: зіставлення вимог з навичками", x=th_x, y=th_y, v=th_v, front=sorted(fth),
         xl="Повнота", yl="Точність", key="theta"),
    dict(name="δ", title="в) δ: підбір курсів", x=de_x, y=de_y, v=de_v, front=sorted(fde),
         xl="Покриття навичок курсами", yl="Точність показаних курсів", key="delta"),
]

# ===== NSGA-II окремо для кожного кроку (3 запуски) =====
class P2(ElementwiseProblem):
    def __init__(self, fn, xl, xu): super().__init__(n_var=1, n_obj=2, xl=np.array([xl]), xu=np.array([xu])); self.fn = fn
    def _evaluate(self, x, out, *a, **k):
        m = self.fn(x[0]); out["F"] = [9.0, 9.0] if m is None else list(m)
def fn_theta(x): m = theta_pr(snap(x)); return None if m is None else (1 - m[0], 1 - m[1])
def fn_delta(x): m = delta_pc(snap(x)); return None if m is None else (1 - m[0], -m[1])
def fn_alpha(x): i = ai(x); return (-FIT[i], -REA[i])
NS = {"α": (fn_alpha, 0.0, 1.0, lambda x: ai(x)),
      "θ": (fn_theta, 0.30, 0.95, lambda x: nearest(th_v, snap(x))),
      "δ": (fn_delta, 0.30, 0.80, lambda x: nearest(de_v, snap(x)))}
found = {}
for name, (fn, xl, xu, idx) in NS.items():
    allk = set()
    for sd in (1, 2, 3):
        res = minimize(P2(fn, xl, xu), NSGA2(pop_size=100), ("n_gen", 100), seed=sd, verbose=False)
        allk |= {idx(x[0]) for x in res.X}
    found[name] = allk

def exact(key, v):                                    # точні значення початкової й обраної точок
    if key == "alpha":
        i = nearest(al_v, v); return al_x[i], al_y[i]
    m = theta_pr(v) if key == "theta" else delta_pc(v)
    return m[1], m[0]

# ===== Рисунок =====
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
for ax, s in zip(axes, STEPS):
    big = s["name"] == "α"
    f = np.array(s["front"])
    fo = f[np.argsort(s["x"][f])]
    ax.scatter(
        s["x"],
        s["y"],
        s=40 if big else 12,
        color=GREY,
        zorder=2,
        label="Усі значення",
    )
    ax.plot(s["x"][fo], s["y"][fo], color=BLUE, lw=1.4, zorder=3)
    ax.scatter(
        s["x"][f],
        s["y"][f],
        s=50 if big else 26,
        color=BLUE,
        zorder=4,
        label="Точний фронт (перебір)",
    )
    k = np.array(sorted(found[s["name"]]))
    ax.scatter(
        s["x"][k],
        s["y"][k],
        s=26 if big else 12,
        marker="D",
        color=ORANGE,
        edgecolors="white",
        linewidths=0.5,
        zorder=5,
        label="Знайдено NSGA-II",
    )
    sx, sy = exact(s["key"], START[s["key"]])
    cx, cy = exact(s["key"], CHOSEN[s["key"]])
    h1 = ax.scatter(
        cx, cy, s=80, color=RED, edgecolors="white", linewidths=1.0, zorder=7
    )
    h0 = ax.scatter(
        sx,
        sy,
        s=155,
        facecolors="none",
        edgecolors="#333333",
        linewidths=2.0,
        zorder=8,
    )
    leg_loc = "lower left" if s["name"] == "θ" else "upper right"
    ax.legend(
        [h0, h1],
        [
            f'Початкове: {s["name"]} = {START[s["key"]]:g}',
            f'Обране: {s["name"]} = {CHOSEN[s["key"]]:g}',
        ],
        loc=leg_loc,
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
        handletextpad=0.4,
        borderpad=0.6,
    )
    ax.set_title(s["title"], fontsize=11, fontweight="bold")
    ax.set_xlabel(s["xl"], fontsize=9.5)
    ax.set_ylabel(s["yl"], fontsize=9.5)
    ax.margins(0.12)
    ax.grid(alpha=0.25)
    [ax.spines[q].set_visible(False) for q in ("top", "right")]
h, l = axes[0].get_legend_handles_labels()
fig.legend(
    h,
    l,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9.5,
    bbox_to_anchor=(0.5, -0.03),
)
fig.tight_layout()
fig.subplots_adjust(bottom=0.2)
os.makedirs(S4 + "figures", exist_ok=True)
fig.savefig(
    S4 + "figures/fig_fronts_nsga_3_3.png",
    dpi=220,
    bbox_inches="tight",
    facecolor="white",
)
plt.show()

# %% [markdown]
# ## 3. Контрольне порівняння конфігурацій A–D та критерій Вілкоксона

# %%
import pandas as pd, numpy as np, json, shutil, os
from sentence_transformers import SentenceTransformer

ROOT = "../data/"
S4 = ROOT + "step4/"
A_NEW, TH_NEW, DE_NEW = 0.50, 0.627, 0.598

# ---------- 1. Оновлюємо версії B і D ----------
p = S4 + "system_versions.json"
ver = json.load(open(p))
bak = S4 + "system_versions_before_nsga.json"
if not os.path.exists(bak):
    shutil.copy(p, bak)
print("резервна копія старих версій:", "збережена" if os.path.exists(bak) else "?")
print("було B, D:", json.dumps({k: ver[k] for k in "BD"}, ensure_ascii=False))
for v in ["B", "D"]:
    ver[v]["alpha"] = A_NEW; ver[v]["delta"] = DE_NEW
ver["D"]["theta"] = TH_NEW
json.dump(ver, open(p, "w"), indent=2)
print("стало B, D:", json.dumps({k: ver[k] for k in "BD"}, ensure_ascii=False))
print("A:", json.dumps(ver["A"], ensure_ascii=False), "| C:", json.dumps(ver["C"], ensure_ascii=False))

# ---------- 2. Контрольні сценарії: вакансії при α = 0.50 ----------
jobs = pd.read_parquet(ROOT + "step1/jobs_30k.parquet").reset_index(drop=True)
J = np.load(ROOT + "step1/job_embeddings.npy")
prof = pd.read_csv(S4 + "profiles_v3.csv")
key_c = pd.read_csv(S4 + "vacancy_labeling_key.csv")
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
def enc(t): return nrm(mini.encode(list(t), batch_size=64, show_progress_bar=False))
def skills_of(r): return [s.strip() for s in str(r).split(";") if s.strip()]
def profile_vec(row):
    sv = enc([", ".join(skills_of(row["skills"]))])[0]; tv = enc([row["current_role"]])[0]
    return nrm(2.0 * sv + 0.5 * tv)
def target_vec(role):
    return nrm(enc([f"Job title: {role}", f"Position: {role}", f"I am looking for a job as {role}"]).mean(0))
src_sk = dict(zip(jobs["job_link"], jobs["job_skills"]))
def topk(p_, q_, alpha, link, k=3):
    sc = alpha * (J @ q_) + (1 - alpha) * (J @ p_); out, seen = [], set()
    for j in np.argsort(-sc)[:400]:
        r = jobs.iloc[j]
        if r["job_link"] == link or str(r["job_skills"]) == str(src_sk.get(link)) or r["job_text"] in seen: continue
        seen.add(r["job_text"]); out.append(int(j))
        if len(out) == k: break
    return out

ctrl_ids = key_c["scenario_id"].unique()
pc = prof[prof["scenario_id"].isin(ctrl_ids)]
labelled = set(zip(key_c["scenario_id"], key_c["job"].astype(int)))
hit = tot = 0; rec = {}; same = 0
for _, r in pc.iterrows():
    p_, q_ = profile_vec(r), target_vec(r["target_role"])
    got7 = set(topk(p_, q_, 0.7, r["source_job_link"]))
    exp7 = set(key_c[(key_c.scenario_id == r["scenario_id"]) & (key_c.rank_a07 > 0)]["job"].astype(int))
    hit += len(got7 & exp7); tot += len(exp7)
    rec[r["scenario_id"]] = topk(p_, q_, A_NEW, r["source_job_link"])
    same += len(set(rec[r["scenario_id"]]) & got7)
print(f"\nвідтворення старих рекомендацій α=0.7: {hit/tot:.1%}")
assert hit / tot >= 0.98, "Не відтворюється, покажи мені цей вивід"

rows, have, total = [], 0, 0
for sid, js in rec.items():
    for rk, j in enumerate(js, 1):
        total += 1
        if (sid, j) in labelled: have += 1
        else: rows.append((sid, j, rk))
print(f"сценаріїв: {len(rec)} | вакансій при α=0.50: {total} | збігаються з α=0.7: {same} "
      f"| вже розмічено: {have} | НОВИХ для розмітки: {len(rows)}")

if rows:
    rng = np.random.default_rng(50)
    df = pd.DataFrame(rows, columns=["scenario_id", "job", "rank_a050"])
    order = rng.permutation(df["scenario_id"].unique())
    df["o"] = df["scenario_id"].map({s: i for i, s in enumerate(order)}); df["r"] = rng.random(len(df))
    df = df.sort_values(["o", "r"]).reset_index(drop=True); df["n"] = np.arange(1, len(df) + 1)
    pcx = pc.set_index("scenario_id"); jj = df["job"].astype(int).values
    blind = pd.DataFrame({"n": df["n"], "current_role": df["scenario_id"].map(pcx["current_role"]),
                          "profile_skills": df["scenario_id"].map(pcx["skills"]),
                          "target_role": df["scenario_id"].map(pcx["target_role"]),
                          "vacancy_title": jobs["job_title"].values[jj],
                          "vacancy_requirements": jobs["job_skills"].values[jj],
                          "fit": "", "reach": "", "comment": ""})
    blind.to_csv(S4 + "vacancy_labeling_c050.csv", index=False)
    df[["n", "scenario_id", "job", "rank_a050"]].to_csv(S4 + "vacancy_labeling_c050_key.csv", index=False)
    print(f"\nфайл для розмітки: step4/vacancy_labeling_c050.csv ({len(df)} рядків у {df['scenario_id'].nunique()} сценаріях)")
else:
    print("\nнових вакансій немає, розмітка не потрібна")

# %%
import pandas as pd, numpy as np, json
from sentence_transformers import SentenceTransformer
from scipy.stats import wilcoxon

ROOT = "../data/"
S4 = ROOT + "step4/"
ver = json.load(open(S4 + "system_versions.json"))
A_ALPHA, D_ALPHA = ver["A"]["alpha"], ver["D"]["alpha"]
print("A: α =", A_ALPHA, "| D: α =", D_ALPHA)
jobs = pd.read_parquet(ROOT + "step1/jobs_30k.parquet").reset_index(drop=True)
J = np.load(ROOT + "step1/job_embeddings.npy")
prof = pd.read_csv(S4 + "profiles_v3.csv")

# ---------- 1. Мітки контрольних сценаріїв: старі + 17 нових ----------
def load(key, hum):
    k = pd.read_csv(S4 + key); h = pd.read_csv(S4 + hum)
    h.columns = [c.strip().lower() for c in h.columns]
    h["fit"] = pd.to_numeric(h["fit"], errors="coerce"); h["reach"] = pd.to_numeric(h["reach"], errors="coerce")
    return k[["n", "scenario_id", "job"]].merge(h[["n", "fit", "reach"]], on="n", how="left")
L = pd.concat([load("vacancy_labeling_key.csv", "vacancy_labeling_human.csv"),
               load("vacancy_labeling_c050_key.csv", "vacancy_labeling_c050_human.csv")], ignore_index=True)
L["job"] = L["job"].astype(int)
print("рядків міток:", len(L), "| порожніх/нечислових fit чи reach:", int(L[["fit", "reach"]].isna().any(axis=1).sum()))
print("значення fit:", L["fit"].value_counts(dropna=False).to_dict(), "| reach:", L["reach"].value_counts(dropna=False).to_dict())
dups = L.duplicated(["scenario_id", "job"], keep=False)
if dups.any():
    print("УВАГА: повтори пар (сценарій, вакансія):", int(dups.sum()), "- беру середнє")
L = L.groupby(["scenario_id", "job"], as_index=False)[["fit", "reach"]].mean()
lab = {(r.scenario_id, r.job): (r.fit, r.reach) for r in L.itertuples()}

# ---------- 2. Top-3 для A і D у контрольних сценаріях ----------
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
def enc(t): return nrm(mini.encode(list(t), batch_size=64, show_progress_bar=False))
def skills_of(r): return [s.strip() for s in str(r).split(";") if s.strip()]
def profile_vec(row):
    sv = enc([", ".join(skills_of(row["skills"]))])[0]; tv = enc([row["current_role"]])[0]
    return nrm(2.0 * sv + 0.5 * tv)
def target_vec(role):
    return nrm(enc([f"Job title: {role}", f"Position: {role}", f"I am looking for a job as {role}"]).mean(0))
src_sk = dict(zip(jobs["job_link"], jobs["job_skills"]))
def topk(p_, q_, alpha, link, k=3):
    sc = alpha * (J @ q_) + (1 - alpha) * (J @ p_); out, seen = [], set()
    for j in np.argsort(-sc)[:400]:
        r = jobs.iloc[j]
        if r["job_link"] == link or str(r["job_skills"]) == str(src_sk.get(link)) or r["job_text"] in seen: continue
        seen.add(r["job_text"]); out.append(int(j))
        if len(out) == k: break
    return out

ctrl = pd.read_csv(S4 + "vacancy_labeling_key.csv")["scenario_id"].unique()
pc = prof[prof["scenario_id"].isin(ctrl)]
M = {"A": {"fit": [], "reach": [], "good": []}, "D": {"fit": [], "reach": [], "good": []}}
missing = 0; ident = 0; sids = []
for _, r in pc.iterrows():
    p_, q_ = profile_vec(r), target_vec(r["target_role"])
    lists = {"A": topk(p_, q_, A_ALPHA, r["source_job_link"]), "D": topk(p_, q_, D_ALPHA, r["source_job_link"])}
    ident += set(lists["A"]) == set(lists["D"]); sids.append(r["scenario_id"])
    for v, js in lists.items():
        vals = [lab.get((r["scenario_id"], j), (np.nan, np.nan)) for j in js]
        missing += sum(np.isnan(x[0]) or np.isnan(x[1]) for x in vals)
        fits = np.array([x[0] for x in vals]); rea = np.array([x[1] for x in vals])
        M[v]["fit"].append(np.nanmean(fits)); M[v]["reach"].append(np.nanmean(rea))
        M[v]["good"].append(np.nanmean((fits >= 1) & (rea >= 1)))
print(f"сценаріїв: {len(sids)} | вакансій без оцінки (пропущено): {missing} | сценаріїв з однаковим Top-3 у A і D: {ident}")
assert missing == 0, "Не всі вакансії мають оцінки: покажи мені цей вивід"

# ---------- 3. Порівняння, бутстреп по сценаріях ----------
rng = np.random.default_rng(2026); B = 2000; n = len(sids)
W = rng.integers(0, n, size=(B, n))
arr = {v: {m: np.array(M[v][m]) for m in M[v]} for v in M}
print("\n===== ВАКАНСІЇ (контрольні сценарії, твої оцінки) =====")
names = {"fit": "fit (0-2)", "reach": "reach (0-2)", "good": "частка придатних (fit≥1 і reach≥1)"}
for m in ["fit", "reach", "good"]:
    a, d = arr["A"][m], arr["D"][m]
    ba, bd = a[W].mean(1), d[W].mean(1); diff = bd - ba
    lo, hi = np.percentile(diff, [2.5, 97.5])
    nz = (d - a)[(d - a) != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")
    print(f"{names[m]}: A {a.mean():.3f} [{np.percentile(ba,2.5):.2f}; {np.percentile(ba,97.5):.2f}] | "
          f"D {d.mean():.3f} [{np.percentile(bd,2.5):.2f}; {np.percentile(bd,97.5):.2f}] | "
          f"D−A {d.mean()-a.mean():+.3f} [{lo:+.3f}; {hi:+.3f}] | Вілкоксон p={p:.3f} (сценаріїв із різницею: {len(nz)})")

json.dump({"scenario_ids": sids, "A": {m: [float(x) for x in arr["A"][m]] for m in arr["A"]},
           "D": {m: [float(x) for x in arr["D"][m]] for m in arr["D"]}},
          open(S4 + "vacancy_control_AD.json", "w"), ensure_ascii=False)
print("\nЗбережено: vacancy_control_AD.json")

# %%
import pandas as pd, numpy as np, json, os
from scipy.stats import wilcoxon

ROOT = "../data/"
V3, S4 = ROOT + "v3/", ROOT + "step4/"

# ---- виправлення початкового θ у версіях A і C: 0.75 -> 0.70 (з резервною копією) ----
_p = S4 + "system_versions.json"
_v = json.load(open(_p))
print("θ у файлі до виправлення:", {k: _v[k]["theta"] for k in "ABCD"})
_bak = S4 + "system_versions_theta075.json"
if not os.path.exists(_bak): json.dump(_v, open(_bak, "w"), indent=2)
for k in ["A", "C"]: _v[k]["theta"] = 0.70
json.dump(_v, open(_p, "w"), indent=2)

rng = np.random.default_rng(2026)
B = 2000
ver = json.load(open(S4 + "system_versions.json"))
SCORE_COL = {"MiniLM": "cos_minilm", "cross_ft": "крос-дотр"}
print("версії:", json.dumps(ver, ensure_ascii=False))

# =============== ЧАСТИНА 1. Навички (пари, тест) ===============
ts = pd.read_csv(V3 + "test_scores.csv")
pool = pd.read_csv(V3 + "pool_v3_split.csv")[["pair_id", "family"]]
ts = ts.merge(pool, on="pair_id", how="left")
assert ts["family"].notna().all()
print("тестових пар:", len(ts), "| груп вимог:", ts["family"].nunique())

def f05(p, r): return 0 if p + r == 0 else 1.25 * p * r / (0.25 * p + r)
def counts(score, thr, y):
    pred = score >= thr
    return np.array([(pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum(),
                     (pred == (y == 1)).sum()])
def metrics(c):
    tp, fp, fn = c[0], c[1], c[2]
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    return dict(F05=f05(P, R), f1=1 - P, f2=1 - R, P=P, R=R)

y = ts["label"].values
chk = [("cos_minilm", 0.839, 0.680, 0.776, 0.455), ("крос-дотр", 0.707, 0.721, 0.739, 0.657),
       ("cos_minilm", 0.70, 0.587, 0.546, 0.838)]
for col, thr, f_, p_, r_ in chk:
    m = metrics(counts(ts[col].values, thr, y))
    print(f"перевірка {col} θ={thr}: F0.5={m['F05']:.3f} (було {f_}) P={m['P']:.3f} ({p_}) R={m['R']:.3f} ({r_})")
    assert abs(m["F05"] - f_) < 0.012, "Не відтворюється крок 1: покажи мені цей вивід"

fams = ts["family"].values
ufam, inv = np.unique(fams, return_inverse=True)
nf = len(ufam)
PC = {}
for v, cfg in ver.items():
    pred = ts[SCORE_COL[cfg["model"]]].values >= cfg["theta"]
    M = np.zeros((nf, 4)); sz = np.bincount(inv, minlength=nf)
    for j, a in enumerate([(pred & (y == 1)), (pred & (y == 0)), (~pred & (y == 1)), (pred == (y == 1))]):
        M[:, j] = np.bincount(inv, weights=a.astype(float), minlength=nf)
    PC[v] = (M, sz)

W = rng.multinomial(nf, np.ones(nf) / nf, size=B)
boot = {v: [metrics(W[b] @ PC[v][0]) for b in range(B)] for v in PC}
point = {v: metrics(PC[v][0].sum(0)) for v in PC}
def ci(v, m):
    a = np.array([x[m] for x in boot[v]]); return np.percentile(a, [2.5, 97.5])
def dci(v1, v2, m):
    a = np.array([x[m] for x in boot[v1]]) - np.array([x[m] for x in boot[v2]])
    return point[v1][m] - point[v2][m], np.percentile(a, [2.5, 97.5])

print("\n===== НАВИЧКИ: ПОКАЗНИКИ ВЕРСІЙ (тест, рівень пар) =====")
rows = []
for v in "ABCD":
    r = {"версія": v, "модель": ver[v]["model"], "θ": ver[v]["theta"]}
    for m, nm in [("F05", "F0.5"), ("f1", "f1 пропущені прогалини"), ("f2", "f2 хибні прогалини")]:
        lo, hi = ci(v, m); r[nm] = f"{point[v][m]:.3f} [{lo:.2f}; {hi:.2f}]"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

print("\n===== НАВИЧКИ: РІЗНИЦІ (перша мінус друга) =====")
contr = [("D", "A", "ОСНОВНЕ: усе разом"), ("C", "A", "лише нова модель"),
         ("B", "A", "лише нові θ"), ("D", "C", "θ при новій моделі"), ("D", "B", "модель при нових θ")]
corr = {v: PC[v][0][:, 3] / np.maximum(PC[v][1], 1) for v in PC}
for v1, v2, nm in contr:
    line = f"{v1}-{v2} ({nm}): "
    for m in ["F05", "f1", "f2"]:
        d, (lo, hi) = dci(v1, v2, m); line += f"Δ{m}={d:+.3f} [{lo:+.3f}; {hi:+.3f}]  "
    diff = corr[v1] - corr[v2]; diff = diff[diff != 0]
    p = wilcoxon(diff).pvalue if len(diff) > 5 else float("nan")
    print(line + f"| Вілкоксон (по групах вимог) p={p:.3f}, груп із різницею: {len(diff)}")

# =============== ЧАСТИНА 2. Курси (мітки, контрольна частина) ===============
def nz(x): return str(x).strip().upper()
k1 = pd.read_csv(S4 + "course_labeling_key.csv").merge(pd.read_csv(S4 + "course_labeling_human.csv")[["№", "label"]], on="№")
k2 = pd.read_csv(S4 + "course_labeling_r2_key.csv").merge(pd.read_csv(S4 + "course_labeling_r2_human.csv")[["№", "label"]], on="№")
c = pd.concat([k1.assign(stage=1), k2.assign(stage=2)], ignore_index=True)
c["label"] = c["label"].map(nz)
print("\nподілів у мітках курсів:", c["split"].value_counts().to_dict(), "| значення міток:", c["label"].value_counts().to_dict())
dup = c.duplicated(["split", "skill"], keep="first").sum()
c = c.drop_duplicates(["split", "skill"], keep="first")
print("повторів навичок між етапами (видалено):", int(dup))
splits = list(c["split"].unique())
EVAL = "control" if "control" in splits else ("test" if "test" in splits else None)
assert EVAL, f"Не знаю, яка частина контрольна: {splits}"
print("контрольна частина курсів:", EVAL)

cp = pd.read_csv(S4 + "course_pool_sims.csv")
cp = cp[cp["split"] == EVAL].sort_values("sim", ascending=False).drop_duplicates("skill")
def band(s): return np.where(s < 0.5, "<0.50", np.where(s < 0.6, "0.50-0.60", "0.60+"))
cp["band"] = band(cp["sim"].values)
Ncell = cp.groupby(["freq", "band"]).size().rename("N")
e = c[(c["split"] == EVAL) & c["label"].isin(["1", "0", "N"])].copy()
e["band"] = band(e["sim"].values)
e = e.join(Ncell, on=["freq", "band"])
e["nl"] = e.groupby(["freq", "band"])["N"].transform("size")
miss = e["N"].isna().sum()
e = e.dropna(subset=["N"]).copy(); e["w"] = e["N"] / e["nl"]
print(f"пул навичок контрольної частини: {len(cp)} | розмічено: {len(e)} (без клітини в пулі: {miss})")
Ntot = len(cp)
print("розмічено навичок у зоні схожості 0.45-0.60:", int(((e.sim >= 0.45) & (e.sim < 0.60)).sum()),
      "| 0.60+:", int((e.sim >= 0.60).sum()))

def cmetrics(df, delta):
    sh = df["sim"].values >= delta; w = df["w"].values; l = df["label"].values
    rel = (w * sh * (l == "1")).sum(); den = (w * sh * np.isin(l, ["1", "0"])).sum()
    return dict(f3=1 - rel / den if den else np.nan, cov=rel / Ntot, shown=(w * sh).sum() / Ntot)

dA, dB = ver["A"]["delta"], ver["B"]["delta"]
pA, pB = cmetrics(e, dA), cmetrics(e, dB)
cells = e.groupby(["freq", "band"]).indices
bsA, bsB = [], []
for _ in range(B):
    idx = np.concatenate([rng.choice(ix, len(ix)) for ix in cells.values()])
    bs = e.iloc[idx]; bsA.append(cmetrics(bs, dA)); bsB.append(cmetrics(bs, dB))
def cc(bsl, m): return np.nanpercentile([x[m] for x in bsl], [2.5, 97.5])

print(f"\n===== КУРСИ (контрольна частина; A=C: δ={dA:.2f}, B=D: δ={dB:.3f}) =====")
for m, nm in [("f3", "f3 нерелевантні серед показаних"), ("cov", "покриття (релевантний курс знайдено)"),
              ("shown", "частка навичок із показаним курсом")]:
    a1, a2 = cc(bsA, m); b1, b2 = cc(bsB, m)
    dd = np.array([x[m] for x in bsB]) - np.array([x[m] for x in bsA])
    l, h = np.nanpercentile(dd, [2.5, 97.5])
    print(f"{nm}: δ базове {pA[m]:.3f} [{a1:.2f}; {a2:.2f}] | δ підібране {pB[m]:.3f} [{b1:.2f}; {b2:.2f}] "
          f"| різниця {pB[m]-pA[m]:+.3f} [{l:+.3f}; {h:+.3f}]")

out = {"skills": {v: {m: float(point[v][m]) for m in ["F05", "f1", "f2"]} for v in point},
       "courses": {"delta_base": pA, "delta_tuned": pB}}
json.dump(out, open(S4 + "final_table_skills_courses.json", "w"), ensure_ascii=False, indent=2, default=float)
print("\nЗбережено: final_table_skills_courses.json")

# %% [markdown]
# # 01. Підготовка даних та формування експериментальних вибірок
# 
# Відповідає підрозділам **1.3** та **3.1.1** магістерської роботи:
# - обробка вихідних датасетів LinkedIn (30 000 вакансій та 10%-ва вибірка) і Coursera (3 416 курсів);
# - формування 92 позицій та 184 профілів переходів для етапу підбору вакансій;
# - побудова пулу 4 186 пар «вимога – навичка» та розбиття за алгоритмом Union-Find;
# - формування вибірки з 310 пар «навичка – курс».

# %% [markdown]
# ## 1. Очищення бази вакансій LinkedIn та формування словника вимог

# %%
import re, json, collections
from IPython.display import display

JOBS_PATH   = os.path.join(dataset_path, "linkedin_job_postings.csv")
SKILLS_PATH = os.path.join(dataset_path, "job_skills.csv")
SAMPLE_FRAC = 0.10

pd.set_option("display.max_colwidth", 80); pd.set_option("display.width", 200)

# читаємо навички шматками й беремо вибірку
parts = []
for ch in pd.read_csv(SKILLS_PATH, chunksize=200_000):
    parts.append(ch.sample(frac=SAMPLE_FRAC, random_state=SEED))
sk = pd.concat(parts, ignore_index=True)

# з вакансій беремо лише ті, що є у вибірці
keep = set(sk["job_link"]); parts = []
for ch in pd.read_csv(JOBS_PATH, chunksize=200_000):
    parts.append(ch[ch["job_link"].isin(keep)])
jobs = pd.concat(parts, ignore_index=True)

df = sk.merge(jobs, on="job_link", how="inner")
print("sk:", sk.shape, "| jobs:", jobs.shape, "| df:", df.shape)
print("унікальних job_link:", df["job_link"].nunique())
print("пропуски, %:\n", (df.isna().mean()*100).round(1).to_string())

# розподіли
for col in ["job_level", "job_type", "search_country"]:
    print(f"\n== {col} ==\n", df[col].value_counts(dropna=False).head(10).to_string())
print("\n== search_position (топ-10) ==\n", df["search_position"].value_counts().head(10).to_string())
print("\nдублікати (job_title, company):", df.duplicated(["job_title","company"]).sum())

# навички
def parse_skills(s):
    return [x.strip() for x in s.split(",") if x.strip()] if isinstance(s, str) else []
df["skills_list"] = df["job_skills"].apply(parse_skills)
df["n_skills"] = df["skills_list"].apply(len)
print("\nвакансій без навичок:", f"{(df['n_skills']==0).mean():.1%}")
print(df["n_skills"].quantile([.05,.25,.5,.75,.95,.99]).to_string())

cnt = collections.Counter(s for l in df["skills_list"] for s in l)
vocab = pd.DataFrame(cnt.items(), columns=["skill","count"]).sort_values("count", ascending=False).reset_index(drop=True)
print("\nунікальних навичок:", len(vocab), "| згадок:", int(vocab['count'].sum()))
print(f"навичок, що зустрілись 1 раз: {(vocab['count']==1).mean():.1%}")
for k in (100, 500, 1000, 5000):
    print(f"топ-{k} покриває {vocab['count'].head(k).sum()/vocab['count'].sum():.1%} згадок")
display(vocab.head(25))
display(vocab[vocab["count"]==1].sample(25, random_state=SEED))

# %%
display = lambda x: print(x.to_string())

def norm(s): return re.sub(r"[^a-z0-9+#]+", " ", s.lower()).strip()
NOISE = re.compile(r"\b(?:ontario|california|texas|florida|new york|london|canada|united states|remote|onsite|on-site|hybrid|full[- ]?time|part[- ]?time|contract|temporary|position|office|years?|experience)\b", re.I)

vocab["norm"] = vocab["skill"].map(norm)
vocab["noise_words"] = vocab["skill"].str.contains(NOISE)
vocab["too_long"]    = vocab["skill"].str.len() > 60
vocab["too_short"]   = vocab["skill"].str.len() < 2
vocab["many_words"]  = vocab["skill"].str.split().str.len() > 6
vocab["non_ascii"]   = vocab["skill"].apply(lambda x: any(ord(c) > 127 for c in x))
flags = ["noise_words","too_long","too_short","many_words","non_ascii"]

print("== Шум за евристиками ==")
print(pd.DataFrame([{"ознака": f, "унікальних": int(vocab[f].sum()),
                     "згадок": int(vocab.loc[vocab[f],'count'].sum())} for f in flags]).to_string(index=False))
for f in flags:
    print(f"\n== {f}: найчастіші приклади ==")
    print(vocab[vocab[f]].head(12)[["skill","count"]].to_string(index=False))

# --- варіанти запису ---
g = (vocab.groupby("norm").agg(variants=("skill","nunique"), total=("count","sum"),
      examples=("skill", lambda x: list(x)[:4])).sort_values("total", ascending=False))
print("\n== Після простої нормалізації:", len(g), "проти", len(vocab), "сирих ==")
display(g[g["variants"]>1].head(15))

# --- суміжні навички ---
for p in [r"\bexcel\b", r"\bsql\b", r"project management", r"\bpython\b"]:
    m = vocab[vocab["skill"].str.contains(p, case=False)]
    print(f"\n== {p}: {len(m)} варіантів ==")
    display(m.head(12)[["skill","count"]])

# --- грубі галузі за назвою вакансії ---
DOMAINS = {
 "IT / дані": r"software|developer|data|devops|cloud|security|network|machine learning|python|java|programmer|\bit\b",
 "Охорона здоров'я": r"nurse|\brn\b|clinical|medical|patient|health|therapist|pharmac|physician|dental",
 "Фінанси / облік": r"account|financ|audit|\btax\b|bank|loan|credit|payroll|insurance",
 "Продажі / маркетинг": r"sales|marketing|business development|brand|\bseo\b|social media",
 "Освіта": r"teacher|tutor|instructor|professor|education|school",
 "Право / HR": r"legal|attorney|paralegal|counsel|recruit|human resources|\bhr\b",
 "Робочі професії / логістика": r"driver|technician|mechanic|warehouse|electrician|welder|maintenance|logistics|operator",
 "Сервіс / торгівля": r"cook|server|chef|barista|cashier|retail|store|restaurant|hotel",
 "Управління / адміністрування": r"manager|director|supervisor|administrat|coordinator|assistant|office"}
def bucket(t):
    t = str(t).lower()
    for n, p in DOMAINS.items():
        if re.search(p, t): return n
    return "Інше"
df["domain"] = df["job_title"].map(bucket)
print("\n== Галузі (груба оцінка за job_title) ==")
print(df["domain"].value_counts().to_string())

# --- АУДИТ: випадкові навички для ручної оцінки шуму ---
# (1) унікальні навички: показує «хвіст»
a1 = vocab.sample(100, random_state=SEED)[["skill","count"]].copy()
a1["вибірка"] = "унікальні"
# (2) згадки: частіші навички потрапляють частіше, це те, що реально бачить модель
a2 = vocab.sample(100, weights="count", random_state=SEED)[["skill","count"]].copy()
a2["вибірка"] = "згадки"
audit = pd.concat([a1, a2], ignore_index=True)
audit["label"] = ""   # заповнити вручну: S = навичка, N = шум/сміття, ? = сумнів
audit.to_csv(f"{V3_DIR}/audit_skills_sample.csv", index=False)

print("\n== АУДИТ 1: 100 випадкових УНІКАЛЬНИХ навичок ==")
print(a1[["skill","count"]].to_string(index=False))
print("\n== АУДИТ 2: 100 випадкових ЗГАДОК (з вагою за частотою) ==")
print(a2[["skill","count"]].to_string(index=False))

# --- збереження і підсумок ---
vocab[["skill","norm","count"]].to_csv(f"{V3_DIR}/skills_vocab_raw.csv", index=False)

summary = {
 "rows": len(df), "unique_job_link": int(df["job_link"].nunique()),
 "jobs_without_skills": round(float((df["n_skills"]==0).mean()),4),
 "skills_per_job_median": float(df["n_skills"].median()),
 "skills_per_job_p95": float(df["n_skills"].quantile(.95)),
 "unique_raw_skills": len(vocab), "unique_after_simple_norm": len(g),
 "skills_seen_once_share": round(float((vocab["count"]==1).mean()),4),
 "top1000_coverage": round(float(vocab["count"].head(1000).sum()/vocab["count"].sum()),4),
 "noise_words_unique": int(vocab["noise_words"].sum()),
 "too_long_unique": int(vocab["too_long"].sum()),
 "non_ascii_unique_share": round(float(vocab["non_ascii"].mean()),4),
 "job_level": df["job_level"].value_counts().to_dict(),
 "job_type": df["job_type"].value_counts().to_dict()}
print("\n== ПІДСУМОК ==")
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))

# %%
display = lambda x: print(x.to_string())

# 1. Виправлені правила (v1)
PAT["degree"]  = re.compile(r"\b(?:bachelor'?s?|master'?s?|doctorate|phd|degree|diploma|high school|ged)\b|\bassociate'?s?\s+(?:degree|in|of)\b")
PAT["benefit"] = re.compile(r"\b(?:dental|vision|401\(?k\)?|health insurance|life insurance|disability insurance|stipend|bonus|pto|paid time off|holidays?|vacation|employee benefits|medical benefits|retirement|tuition|referral|sign[- ]on|coverage|savings plan|accommodations?|equal opportunity|eeo|salary|compensation|discounts?)\b|^benefits?$")
PAT["years"]   = re.compile(PAT["years"].pattern + r"|^experience\s+(?:in|with|of|working|using)\b")
PAT["legal"]   = re.compile(r"work authorization|authorized to work|citizenship|background check|drug (?:screen|test)")
PAT["role"]    = re.compile(r"\b(?:associate|manager|supervisor|director|coordinator|representative|assistant|technician|specialist|administrator)$")
PAT = {"llm_artifact": re.compile(r"\b(?:the context|i cannot|cannot extract|provided context|as an ai)\b"), **PAT}

vocab["kind"] = vocab["clean"].map(kind)   # kind() використовує оновлений PAT
rep = vocab.groupby("kind").agg(unique=("skill", "size"), mentions=("count", "sum"))
rep["unique_%"] = (rep["unique"] / rep["unique"].sum() * 100).round(1)
rep["mentions_%"] = (rep["mentions"] / rep["mentions"].sum() * 100).round(1)
print("== Розподіл за типами (v1) ==")
display(rep.sort_values("mentions", ascending=False))

for k in ["role", "legal", "llm_artifact"]:
    sub = vocab[vocab["kind"] == k]
    print(f"\n== {k}: 15 прикладів ==")
    print(sub.sample(min(15, len(sub)), weights="count", random_state=SEED)[["clean", "count"]].to_string(index=False))

# 2. Групи за ключем (лише skill_like)
sl = vocab[(vocab["kind"] == "skill_like") & (vocab["key"] != "")]
grp = (sl.sort_values("count", ascending=False)
         .groupby("key").agg(surface=("clean", "first"), variants=("clean", "nunique"), count=("count", "sum"))
         .reset_index().sort_values("count", ascending=False).reset_index(drop=True))
grp["tier"] = pd.cut(grp["count"], bins=[0, 1, 4, 9, 49, 99, 999, 10**9],
                     labels=["1", "2-4", "5-9", "10-49", "50-99", "100-999", "1000+"])
t = grp.groupby("tier", observed=True).agg(груп=("key", "size"), згадок=("count", "sum"))
t["груп_%"] = (t["груп"] / t["груп"].sum() * 100).round(1)
print("\n== Групи за частотою ==")
display(t)
print("всього груп:", len(grp))

# 3. Складені записи: абревіатура чи список
def paren_kind(s):
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", s)
    if not m: return None
    a, b = m.group(1).strip(), m.group(2).strip()
    is_acr = lambda x: bool(re.fullmatch(r"[A-Z][A-Z0-9/&\.\-]{1,9}", x))
    return "abbrev" if (is_acr(a) or is_acr(b)) else "list_or_note"

grp["paren"] = grp["surface"].map(paren_kind)
print("\n== Складені записи ==")
print(grp["paren"].value_counts(dropna=False).to_string())
for k in ["abbrev", "list_or_note"]:
    print(f"\n-- {k}: 12 прикладів --")
    sub = grp[grp["paren"] == k]
    print(sub.head(12)[["surface", "count"]].to_string(index=False))

# 4. Придатне ядро: групи з >=10 згадками, 40 випадкових
core = grp[grp["count"] >= 10]
print(f"\n== Ядро (>=10 згадок): {len(core)} груп ==")
print(core.sample(40, random_state=SEED)[["surface", "count"]].to_string(index=False))

# 5. Зберігаємо
vocab.to_csv(f"{V3_DIR}/skills_vocab_typed_v1.csv", index=False)
grp.to_csv(f"{V3_DIR}/skills_groups_v1.csv", index=False)
print("\nзбережено на Диск: skills_vocab_typed_v1.csv, skills_groups_v1.csv")

# %% [markdown]
# ## 2. Формування пулу пар «вимога – навичка» та групування Union-Find

# %%
import re, time
import numpy as np, pandas as pd, torch
from collections import defaultdict

SEED = 42
N_PER_STRATUM = 300
TOPK = 3
rng = np.random.default_rng(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

# ---------- 1. дані й тип кожної навички ----------
g = pd.read_csv(f"{V3_DIR}/skills_groups_v1.csv", dtype={"tier": str}, low_memory=False)
t = pd.read_csv(f"{V3_DIR}/skills_vocab_typed_v1.csv", usecols=["key", "count", "kind"], low_memory=False)
kind = t.sort_values("count", ascending=False).drop_duplicates("key").set_index("key")["kind"]
g["kind"] = g["key"].map(kind)
print(g["kind"].value_counts(dropna=False).to_string())

ok = g["kind"].eq("skill_like").values
assert ok.sum() > 1000, "значення kind не 'skill_like' — дивись список вище"
uni_idx = np.where(ok)[0]
print("навичок-кандидатів (skill_like):", len(uni_idx), "з", len(g))

def norm(s):
    return re.sub(r"[\W_]+", "", str(s).lower())

# ---------- 2. пілот: його вимоги й пари виключаємо ----------
pilot = pd.read_csv(f"{V3_DIR}/annotation_pilot_50.csv")
for c in pilot.columns:
    lc = c.lower()
    if "requirement" in lc or "вимога" in lc: pilot = pilot.rename(columns={c: "requirement"})
    elif "skill" in lc or "навичка" in lc:    pilot = pilot.rename(columns={c: "skill"})
pilot_pairs = {(norm(a), norm(b)) for a, b in zip(pilot["requirement"], pilot["skill"])}
pilot_req_keys = {norm(a) for a in pilot["requirement"]}

# ---------- 3. вибір вимог: рівномірно по навичках у кожній страті ----------
cnt = g["count"].values
req_pool_ok = ok & ~g["key"].isin(pilot_req_keys).values
frequent = np.where(req_pool_ok & (cnt >= 10))[0]
rare     = np.where(req_pool_ok & (cnt < 10))[0]
req_f = rng.choice(frequent, N_PER_STRATUM, replace=False)
req_r = rng.choice(rare, N_PER_STRATUM, replace=False)
req_idx = np.concatenate([req_f, req_r])
stratum = np.array(["часта"] * N_PER_STRATUM + ["рідкісна"] * N_PER_STRATUM)
print("вимог:", len(req_idx), "| часта:", len(req_f), "| рідкісна:", len(req_r))

cands = defaultdict(set)   # (req_idx, skill_idx) -> {джерела}

# ---------- 4. джерела на основі моделей ----------
uni_t = torch.tensor(uni_idx, device=dev)
E = {}
for name in ["minilm", "bge", "e5", "gte"]:
    e = torch.from_numpy(np.load(f"{V3_DIR}/emb_{name}.npy")).to(dev)
    E[name] = e if dev == "cuda" else e.float()

for name, e in E.items():
    q = e[torch.tensor(req_idx, device=dev)]
    sims = q @ e[uni_t].T                       # [600, |universe|]
    top = sims.topk(TOPK + 8, dim=1).indices.cpu().numpy()
    for i, r in enumerate(req_idx):
        taken = 0
        for j in top[i]:
            s = uni_idx[j]
            if s == r:                          # сама із собою
                continue
            cands[(r, s)].add(name)
            taken += 1
            if taken == TOPK:
                break
    del sims
    if dev == "cuda": torch.cuda.empty_cache()
    print(name, "готово")

# ---------- 5. лексичний збіг (Jaccard) ----------
STOP = {"and","or","of","the","a","an","to","in","for","with","on","at","by",
        "skills","skill","experience","knowledge","ability","abilities","proficiency","strong","good"}
def toks(s):
    return frozenset(w for w in re.findall(r"[a-z0-9+#]+", str(s).lower()) if w not in STOP)

surf = g["surface"].astype(str).values
tok = {i: toks(surf[i]) for i in uni_idx}
post = defaultdict(list)
for i, ts in tok.items():
    for w in ts:
        post[w].append(i)

for r in req_idx:
    tr = toks(surf[r])
    if not tr:
        continue
    seen = set()
    for w in tr:
        if len(post[w]) <= 3000:
            seen.update(post[w])
    seen.discard(r)
    scored = sorted(((len(tr & tok[s]) / len(tr | tok[s]), cnt[s], s) for s in seen), reverse=True)[:TOPK]
    for _, _, s in scored:
        cands[(r, s)].add("lex")
print("lex готово")

# ---------- 6. один випадковий контроль ----------
for r in req_idx:
    s = int(rng.choice(uni_idx))
    while s == r:
        s = int(rng.choice(uni_idx))
    cands[(r, s)].add("random")

# ---------- 7. збираємо таблицю ----------
rows = []
strat_of = dict(zip(req_idx, stratum))
for (r, s), src in cands.items():
    if (norm(surf[r]), norm(surf[s])) in pilot_pairs or (norm(surf[s]), norm(surf[r])) in pilot_pairs:
        continue
    rows.append(dict(req_idx=r, skill_idx=s, requirement=surf[r], skill=surf[s],
                     stratum_r=strat_of[r], count_r=cnt[r], count_s=cnt[s],
                     sources="+".join(sorted(src)), origin="основна"))
pool = pd.DataFrame(rows)

for name, e in E.items():
    a = e[torch.tensor(pool["req_idx"].values, device=dev)].float()
    b = e[torch.tensor(pool["skill_idx"].values, device=dev)].float()
    pool[f"cos_{name}"] = (a * b).sum(1).cpu().numpy()

pool.insert(0, "pair_id", np.arange(10001, 10001 + len(pool)))
pool.to_csv(f"{V3_DIR}/pairs_pool_v2_core.csv", index=False)

print("\nпар усього:", len(pool), "| у середньому на вимогу:", round(len(pool) / len(req_idx), 1))
print(pool["stratum_r"].value_counts().to_string())
print("\nскільки пар дало кожне джерело (пара може мати кілька):")
print(pool["sources"].str.split("+").explode().value_counts().to_string())
print("\nпар з одним джерелом / з кількома:",
      (~pool["sources"].str.contains(r"\+")).sum(), "/", pool["sources"].str.contains(r"\+").sum())

# %%
import re, numpy as np, pandas as pd, torch
from collections import defaultdict

SEED = 42
rng = np.random.default_rng(SEED + 3)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ["minilm", "bge", "e5", "gte"]
BANDS = [("1_10", 0, 10, 2), ("11_50", 10, 50, 2), ("51_200", 50, 200, 1)]   # (назва, від, до, скільки)

g = pd.read_csv(f"{V3_DIR}/skills_groups_v1.csv", dtype={"tier": str}, low_memory=False)
t = pd.read_csv(f"{V3_DIR}/skills_vocab_typed_v1.csv", usecols=["key", "count", "kind"], low_memory=False)
g["kind"] = g["key"].map(t.sort_values("count", ascending=False).drop_duplicates("key").set_index("key")["kind"])
uni_idx = np.where(g["kind"].eq("skill_like").values)[0]
surf = g["surface"].astype(str).values
cnt = g["count"].values
def norm(s): return re.sub(r"[\W_]+", "", str(s).lower())

# ті самі 600 вимог, що й раніше
old = pd.read_csv(f"{V3_DIR}/pairs_pool_v2_core.csv")
reqs = old.drop_duplicates("req_idx")[["req_idx", "stratum_r"]].reset_index(drop=True)
req_idx = reqs["req_idx"].values
strat_of = dict(zip(reqs["req_idx"], reqs["stratum_r"]))

# яка модель задає ранги для якої вимоги: порівну всередині кожної частотної групи
assign = np.empty(len(req_idx), dtype=object)
for st in reqs["stratum_r"].unique():
    pos = np.where(reqs["stratum_r"].values == st)[0]
    a = np.array([MODELS[i % 4] for i in range(len(pos))], dtype=object)
    rng.shuffle(a)
    assign[pos] = a
print(pd.crosstab(reqs["stratum_r"], assign).to_string())

# виключення: пілот
pilot = pd.read_csv(f"{V3_DIR}/annotation_pilot_50.csv")
for c in pilot.columns:
    lc = c.lower()
    if "requirement" in lc or "вимога" in lc: pilot = pilot.rename(columns={c: "requirement"})
    elif "skill" in lc or "навичка" in lc:    pilot = pilot.rename(columns={c: "skill"})
pilot_pairs = {(norm(a), norm(b)) for a, b in zip(pilot["requirement"], pilot["skill"])}

have, rows = set(), []
def add(r, s, source, depth, incl=None):
    s = int(s)
    if s == r or (r, s) in have: return
    if (norm(surf[r]), norm(surf[s])) in pilot_pairs or (norm(surf[s]), norm(surf[r])) in pilot_pairs: return
    have.add((r, s))
    rows.append(dict(req_idx=int(r), skill_idx=s, requirement=surf[r], skill=surf[s],
                     stratum_r=strat_of[r], count_r=cnt[r], count_s=cnt[s],
                     sources=source, origin="основна", depth=depth, incl=incl))

# ---- вектори ----
E = {}
for name in MODELS:
    e = torch.from_numpy(np.load(f"{V3_DIR}/emb_{name}.npy")).to(dev)
    E[name] = e if dev == "cuda" else e.float()
uni_t = torch.tensor(uni_idx, device=dev)

# ---- смуги глибини за призначеною моделлю ----
for m in MODELS:
    pos = np.where(assign == m)[0]
    rr = req_idx[pos]
    sims = E[m][torch.tensor(rr, device=dev)] @ E[m][uni_t].T
    top = sims.topk(201, dim=1).indices.cpu().numpy()
    del sims
    for k_, r in enumerate(rr):
        order = [uni_idx[j] for j in top[k_] if uni_idx[j] != r]
        for band, lo, hi, k in BANDS:
            cand = [s for s in order[lo:hi] if (r, int(s)) not in have]
            n_c = len(cand)
            if n_c == 0: continue
            for s in rng.choice(cand, size=min(k, n_c), replace=False):
                add(r, s, f"{m}_{band}", band, incl=min(k, n_c) / n_c)
    print(m, "готово")

# ---- лексичний збіг: 1 випадкова з топ-10 ----
STOP = {"and","or","of","the","a","an","to","in","for","with","on","at","by",
        "skills","skill","experience","knowledge","ability","abilities","proficiency","strong","good"}
def toks(s): return frozenset(w for w in re.findall(r"[a-z0-9+#]+", str(s).lower()) if w not in STOP)
tok = {i: toks(surf[i]) for i in uni_idx}
post = defaultdict(list)
for i, ts in tok.items():
    for w in ts: post[w].append(i)
for r in req_idx:
    tr = toks(surf[r])
    if not tr: continue
    seen = set()
    for w in tr:
        if len(post[w]) <= 3000: seen.update(post[w])
    seen.discard(r)
    best = sorted(((len(tr & tok[s]) / len(tr | tok[s]), cnt[s], s) for s in seen), reverse=True)[:10]
    best = [s for _, _, s in best if (r, int(s)) not in have]
    if best: add(r, rng.choice(best), "lex", "lex", incl=1 / len(best))

# ---- 1 випадковий контроль ----
for r in req_idx:
    add(r, rng.choice(uni_idx), "random", "random", incl=1 / len(uni_idx))

pool = pd.DataFrame(rows)
for name, e in E.items():
    a = e[torch.tensor(pool["req_idx"].values, device=dev)].float()
    b = e[torch.tensor(pool["skill_idx"].values, device=dev)].float()
    pool[f"cos_{name}"] = (a * b).sum(1).cpu().numpy()
pool.insert(0, "pair_id", np.arange(10001, 10001 + len(pool)))
pool.to_csv(f"{V3_DIR}/pairs_pool_v3.csv", index=False)

print("\nпар усього:", len(pool), "| на вимогу:", round(len(pool) / len(req_idx), 1))
print(pool["depth"].value_counts().to_string())
print("\nмедіана схожості MiniLM за смугою:")
print(pool.groupby("depth")["cos_minilm"].median().round(2).to_string())
print("\nпар у зоні схожості MiniLM:")
print(pd.cut(pool["cos_minilm"], [-1, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]).value_counts().sort_index().to_string())
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 55)
print("\nприклади (без схожостей):")
print(pool.groupby("depth").head(6)[["depth", "requirement", "skill"]].to_string(index=False))

# %%
import numpy as np, pandas as pd, re, os

V3_DIR = "../data/v3"
SPLIT_FILE = f"{V3_DIR}/pool_v3_split.csv"
ANN_FILE   = f"{V3_DIR}/annotation_main.csv"
rng = np.random.default_rng(42)

pool = pd.read_csv(f"{V3_DIR}/pairs_pool_v3.csv")
lab = pd.read_csv(f"{V3_DIR}/llm_labels_pool_v4batch.csv").drop_duplicates("pair_id", keep="last")
lab["llm_label"] = lab["llm_label"].astype(str)
df = pool.merge(lab[["pair_id", "llm_label", "llm_reason"]], on="pair_id", how="left")
assert df["llm_label"].isin(["1", "0", "X"]).all(), "не всі пари мають мітку LLM"

# 1. ненадійні мітки «1»: пояснення суперечить мітці або це випадкова пара
neg = r"\bbroader\b|unrelated|distinct|different domain|not a skill|not related|completely different"
df["llm_flag"] = ((df["llm_label"] == "1") &
                  (df["llm_reason"].str.contains(neg, case=False, na=False) | (df["depth"] == "random"))).astype(int)

# 2. схожість написання (для зрізів)
def tri(s):
    s = "  " + re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip() + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}
def lexsim(a, b):
    A, B = tri(a), tri(b)
    return len(A & B) / max(1, len(A | B))
df["lexsim"] = [lexsim(a, b) for a, b in zip(df["requirement"], df["skill"])]

# 3. родини: спільні навички + дуже схожі вимоги
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra

for r, s in zip(df["req_idx"], df["skill_idx"]):
    union(int(r), int(s))

reqs = df[["req_idx", "stratum_r"]].drop_duplicates("req_idx").reset_index(drop=True)
E = np.load(f"{V3_DIR}/emb_minilm.npy", mmap_mode="r")
R = np.asarray(E[reqs["req_idx"].values], dtype=np.float32)
S = R @ R.T
for i, j in np.argwhere(np.triu(S >= 0.80, 1)):
    union(int(reqs["req_idx"][i]), int(reqs["req_idx"][j]))
reqs["family"] = [find(int(x)) for x in reqs["req_idx"]]

# 4. поділ родин: test 210, val 130, решта train; порівну за частотою
strata = list(reqs["stratum_r"].unique())
need = {"test": {s: 105 for s in strata}, "val": {s: 65 for s in strata}}
fam_split = {}
fams = reqs.groupby("family")["stratum_r"].apply(list)
for f in rng.permutation(fams.index.values):
    cnt = pd.Series(fams[f]).value_counts().to_dict()
    target = "train"
    if len(fams[f]) <= 6:
        for sp in ["test", "val"]:
            if all(need[sp][s] >= c for s, c in cnt.items()):
                target = sp
                for s, c in cnt.items(): need[sp][s] -= c
                break
    fam_split[f] = target
reqs["split"] = reqs["family"].map(fam_split)
df = df.merge(reqs[["req_idx", "family", "split"]], on="req_idx")

seen = {}                                   # перевірка: жодна навичка не в двох частинах
for r, s, sp in zip(df["req_idx"], df["skill_idx"], df["split"]):
    for n in (int(r), int(s)):
        assert seen.setdefault(n, sp) == sp, "витік між частинами"

# 5. відбір пар для ручної розмітки: до 2 на вимогу, з різних смуг
SHARE = {"1_10": 0.275, "11_50": 0.275, "51_200": 0.175, "lex": 0.175, "random": 0.10}
def select(split):
    sub = df[(df["split"] == split) & (df["llm_label"] != "X")]
    req_list = rng.permutation(sub["req_idx"].unique())
    target = {b: SHARE[b] * 2 * len(req_list) for b in SHARE}
    got = {b: 0 for b in SHARE}
    chosen = []
    for r in req_list:
        g = sub[sub["req_idx"] == r]
        avail = [b for b in SHARE if (g["depth"] == b).any()]
        avail.sort(key=lambda b: (got[b] / target[b], rng.random()))
        for b in avail[:2]:
            ids = g.loc[g["depth"] == b, "pair_id"].values
            chosen.append(int(rng.choice(ids))); got[b] += 1
    return chosen

sel = set(select("test")) | set(select("val"))
df["human"] = df["pair_id"].isin(sel).astype(int)
df["use_train"] = ((df["split"] == "train") & (df["llm_label"] != "X") & (df["llm_flag"] == 0)).astype(int)
df.to_csv(SPLIT_FILE, index=False)

# 6. файл для розмітки наосліп
ann = df[df["human"] == 1].sample(frac=1, random_state=42)[["pair_id", "requirement", "skill"]].copy()
ann.insert(0, "№", range(1, len(ann) + 1)); ann["label"] = ""; ann["comment"] = ""
if os.path.exists(ANN_FILE):
    print("УВАГА: файл для розмітки вже існує, НЕ перезаписую:", ANN_FILE)
else:
    ann.to_csv(ANN_FILE, index=False); print("файл для розмітки збережено:", ANN_FILE)

# 7. діагностика
print("\nродин:", reqs["family"].nunique(), "| найбільша родина (вимог):", reqs["family"].value_counts().max())
print("\nвимог у частинах:"); print(pd.crosstab(reqs["split"], reqs["stratum_r"], margins=True))
print("\nпар у частинах:"); print(df["split"].value_counts())
h = df[df["human"] == 1]
print("\nдля ручної розмітки:", len(h)); print(pd.crosstab(h["split"], h["depth"], margins=True))
print(pd.crosstab(h["split"], h["stratum_r"]))
print("\nчернеткові мітки LLM серед відібраних:"); print(pd.crosstab(h["split"], h["llm_label"]))
print("частка майже однакових за написанням (lexsim ≥ 0.8):", round((h["lexsim"] >= 0.8).mean(), 3))
t = df[df["use_train"] == 1]
print("\ntrain придатних пар:", len(t), "| ненадійних виключено:", int(df.loc[df["split"] == "train", "llm_flag"].sum()))
print(t["llm_label"].value_counts())
sp = reqs["split"].values
cross = S[np.ix_(sp == "train", sp != "train")]
print("\nнайбільша схожість вимоги з train і вимоги з val/test:", round(float(cross.max()), 3), "(має бути < 0.80)")

# %% [markdown]
# ## 3. Сценарії переходів (92 позиції, 184 профілі)

# %%
import numpy as np, pandas as pd, os, torch
from sentence_transformers import SentenceTransformer
ROOT = "../data"; OUT = f"{ROOT}/step4"; os.makedirs(OUT, exist_ok=True)
jobs = pd.read_parquet(f"{ROOT}/step1/jobs_30k.parquet"); title_l = jobs["job_title"].str.lower()
rng = np.random.default_rng(42); dev = "cuda" if torch.cuda.is_available() else "cpu"

ROLES = [r.strip() for r in """registered nurse; nurse practitioner; nurse manager; case manager; mental health counselor; family therapist;
ct technologist; mri technologist; surgical technologist; radiology technologist; medical technologist; ultrasound technologist;
athletic trainer; personal trainer; accountant; accounting manager; tax professional; tax manager; financial analyst; business analyst;
systems analyst; data analyst; account manager; account executive; sales associate; sales manager; sales consultant; sales representative;
sales executive; business development manager; marketing manager; program manager; project manager; executive assistant;
administrative assistant; office manager; human resources generalist; paralegal; buyer; property manager; branch manager; district manager;
store manager; assistant manager; general manager; operations manager; department manager; shift manager; restaurant manager;
kitchen manager; sous chef; line cook; host; retail associate; customer service representative; service advisor; service manager;
software engineer; data engineer; systems engineer; network engineer; test engineer; electrical engineer; mechanical engineer;
civil engineer; structural engineer; design engineer; project engineer; process engineer; manufacturing engineer; quality engineer;
automation engineer; engineering manager; quality manager; quality inspector; safety manager; maintenance technician;
maintenance supervisor; maintenance manager; service technician; field technician; production supervisor; production manager;
plant manager; warehouse manager; operations supervisor; construction manager; superintendent; site manager; construction inspector;
quantity surveyor; teacher""".replace("\n", " ").split(";")]

def parse_skills(s):
    out, seen = [], set()
    for x in str(s).split(","):
        x = x.strip()
        if 2 <= len(x) <= 40 and x.lower() not in seen:
            seen.add(x.lower()); out.append(x)
    return out

# 1) перевірка ролей: >= 30 вакансій і >= 2 придатні вакансії-джерела (5–30 вимог)
src, dropped = {}, []
for role in ROLES:
    m = title_l.str.contains(role, regex=False)
    c = jobs[m].drop_duplicates("job_skills").copy(); c["sk"] = c["job_skills"].map(parse_skills)
    c = c[c["sk"].map(len).between(5, 30)]
    if m.sum() >= 30 and len(c) >= 2: src[role] = c
    else: dropped.append((role, int(m.sum()), len(c)))
roles = list(src); print("ролей:", len(roles), "| відкинуто:", dropped)

# 2) спершу ділимо ролі, потім будуємо сценарії всередині кожної частини
perm = rng.permutation(roles); half = len(perm) // 2
sides = {"tuning": list(perm[:half]), "control": list(perm[half:])}
gte = SentenceTransformer("thenlper/gte-small", device=dev); bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=dev)
enc = lambda m, x: m.encode(list(x), normalize_embeddings=True, show_progress_bar=False)
scen, agree = [], []
for side, names in sides.items():
    S = enc(gte, names) @ enc(gte, names).T; S2 = enc(bge, names) @ enc(bge, names).T
    for i, cur in enumerate(names):
        order = [j for j in np.argsort(-S[i]) if j != i]; order2 = [j for j in np.argsort(-S2[i]) if j != i]
        near = order[0]; far = int(rng.choice(order[len(order) // 2:]))
        scen.append((side, "близька", cur, names[near], float(S[i, near]))); scen.append((side, "далека", cur, names[far], float(S[i, far])))
        agree.append((near in order2[:5], far in order2[len(order2) // 2:]))
SC = pd.DataFrame(scen, columns=["split", "type", "current_role", "target_role", "role_sim"]); SC.insert(0, "scenario_id", [f"s{i:03d}" for i in range(len(SC))])

# 3) профілі: одна вакансія-джерело на сценарій, різні для двох сценаріїв однієї ролі
rows = []
for cur, g in SC.groupby("current_role", sort=False):
    c = src[cur]; pick = rng.choice(len(c), size=len(g), replace=False)
    for (_, s), ix in zip(g.iterrows(), pick):
        r = c.iloc[ix]; sk = r["sk"]; k = max(3, int(np.floor(0.6 * len(sk) + 0.5)))
        rows.append(dict(scenario_id=s["scenario_id"], skills="; ".join(str(x) for x in rng.choice(sk, size=k, replace=False)),
                         n_source=len(sk), n_taken=k, source_title=r["job_title"], source_job_link=r["job_link"]))
P = SC.merge(pd.DataFrame(rows), on="scenario_id")
assert not (set(P.loc[P.split == "tuning", ["current_role", "target_role"]].values.ravel()) &
            set(P.loc[P.split == "control", ["current_role", "target_role"]].values.ravel())), "роль в обох частинах"
P.to_csv(f"{OUT}/profiles_v3.csv", index=False)

print("сценаріїв:", len(P)); print(pd.crosstab(P["split"], P["type"]).to_string())
print("схожість ролей (медіана): близькі", round(P[P.type == "близька"].role_sim.median(), 3), "| далекі", round(P[P.type == "далека"].role_sim.median(), 3))
a = np.array(agree); print(f"збіг з іншою моделлю (bge): близькі {a[:, 0].mean():.0%}, далекі {a[:, 1].mean():.0%}")
print("навичок у профілі: від", P.n_taken.min(), "до", P.n_taken.max(), "| медіана", P.n_taken.median())
print(P[["scenario_id", "split", "type", "current_role", "target_role", "role_sim"]].sample(30, random_state=1).sort_values("scenario_id").to_string(index=False))

# %% [markdown]
# ## 4. Вибірка пар «навичка – курс» (310 пар)

# %%
import os, numpy as np, pandas as pd, torch
from collections import Counter
from sentence_transformers import SentenceTransformer
ROOT = "../data"; OUT = f"{ROOT}/step4"
dev = "cuda" if torch.cuda.is_available() else "cpu"

jobs = pd.read_parquet(f"{ROOT}/step1/jobs_30k.parquet"); title_l = jobs["job_title"].str.lower()
courses = pd.read_parquet(f"{ROOT}/step3/courses.parquet"); CE = np.load(f"{ROOT}/step3/course_embeddings.npy")
P = pd.read_csv(f"{OUT}/profiles_v3.csv")
mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
enc = lambda x: mini.encode([str(t) for t in x], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
print("перевірка векторів курсів (має бути близько 1):", (enc(courses["course_text"][:3]) * CE[:3]).sum(1).round(3))

def parse_skills(s):
    out, seen = [], set()
    for x in str(s).split(","):
        x = x.strip()
        if 2 <= len(x) <= 40 and x.lower() not in seen:
            seen.add(x.lower()); out.append(x)
    return out
def pool_for(side):
    S = P[P["split"] == side]; cnt, form = Counter(), {}
    for role in set(S["current_role"]) | set(S["target_role"]):
        for t in jobs.loc[title_l.str.contains(role, regex=False), "job_skills"].drop_duplicates():
            for x in parse_skills(t):
                if 3 <= len(x) <= 40 and not x.isdigit():
                    cnt[x.lower()] += 1; form.setdefault(x.lower(), x)
    return pd.DataFrame([(form[k], k, v) for k, v in cnt.items() if v >= 3], columns=["skill", "key", "n"]).sort_values("key").reset_index(drop=True)

N_FREQ, N_RARE, TOP_N = 40, 40, 1          # TOP_N: скільки курсів на прогалину показує система
taken, key = set(), []
for side in ["tuning", "control"]:
    D = pool_for(side); D = D[~D["key"].isin(taken)]; q = D["n"].quantile(0.75)
    pick = pd.concat([D[D["n"] >= q].sample(N_FREQ, random_state=1).assign(freq="часта"),
                      D[D["n"] < q].sample(N_RARE, random_state=2).assign(freq="рідкісна")])
    taken |= set(pick["key"]); sims = enc(pick["skill"]) @ CE.T
    for (_, r), sv in zip(pick.iterrows(), sims):
        for rk, c in enumerate(np.argsort(-sv)[:TOP_N], 1):
            key.append(dict(split=side, freq=r["freq"], skill=r["skill"], n_vac=int(r["n"]), course_idx=int(c), rank=rk, sim=float(sv[c])))
K = pd.DataFrame(key); assert not (set(K[K.split == "tuning"].skill.str.lower()) & set(K[K.split == "control"].skill.str.lower()))
B = K.sample(frac=1, random_state=11).reset_index(drop=True); B.insert(0, "№", np.arange(1, len(B) + 1))
for col, src in [("course", "course_name"), ("university", "university")]: B[col] = courses.loc[B["course_idx"], src].values
B["description"] = courses.loc[B["course_idx"], "course_description"].astype(str).str.replace(r"\s+", " ", regex=True).str[:350].values
B["course_skills"] = courses.loc[B["course_idx"], "skills"].astype(str).str.replace(r"\s+", " ", regex=True).str[:200].values
B["label"] = ""; B["comment"] = ""
B[["№", "skill", "course", "university", "description", "course_skills", "label", "comment"]].to_csv(f"{OUT}/course_labeling.csv", index=False)
B[["№", "split", "freq", "skill", "n_vac", "course_idx", "rank", "sim"]].to_csv(f"{OUT}/course_labeling_key.csv", index=False)

print("рядків:", len(B), "| навичок:", B["skill"].nunique()); print(pd.crosstab(K["split"], K["freq"]).to_string())
print("схожість першого курсу: мінімум", round(K.sim.min(), 2), "| медіана", round(K.sim.median(), 2), "| максимум", round(K.sim.max(), 2))
print("приклади частих:", list(K[K.freq == "часта"].skill.head(8))); print("приклади рідкісних:", list(K[K.freq == "рідкісна"].skill.head(8)))

# %%
import numpy as np, pandas as pd
ROOT = "../data"; OUT = f"{ROOT}/step4"
courses = pd.read_parquet(f"{ROOT}/step3/courses.parquet")
PL = pd.read_csv(f"{OUT}/course_pool_sims.csv", keep_default_na=False); K1 = pd.read_csv(f"{OUT}/course_labeling_key.csv", keep_default_na=False)

done, picks = set(K1["skill"].str.lower()), []
for side in ["tuning", "control"]:
    F = PL[PL["split"] == side]; D = F[~F["key"].isin(done)]
    lo = D[(D["sim"] >= 0.50) & (D["sim"] < 0.60)]; hi = D[D["sim"] >= 0.60]
    pick = pd.concat([lo.sample(15, random_state=3).assign(band="0.50-0.60"), hi.sample(60, random_state=4).assign(band="0.60+")])
    done |= set(pick["key"]); picks.append(pick)
    print(f"{side}: частка пулу зі схожістю від 0,60: {(F['sim'] >= 0.60).mean():.0%} | від 0,64: {(F['sim'] >= 0.64).mean():.0%} | "
          f"взято {len(pick)}, з них від 0,64: {int((pick['sim'] >= 0.64).sum())}")

K2 = pd.concat(picks).rename(columns={"n": "n_vac"}); K2["rank"] = 1
B = K2.sample(frac=1, random_state=12).reset_index(drop=True); B.insert(0, "№", np.arange(161, 161 + len(B)))
for col, src in [("course", "course_name"), ("university", "university")]: B[col] = courses.loc[B["course_idx"], src].values
B["description"] = courses.loc[B["course_idx"], "course_description"].astype(str).str.replace(r"\s+", " ", regex=True).str[:350].values
B["course_skills"] = courses.loc[B["course_idx"], "skills"].astype(str).str.replace(r"\s+", " ", regex=True).str[:200].values
B["label"] = ""; B["comment"] = ""
B[["№", "skill", "course", "university", "description", "course_skills", "label", "comment"]].to_csv(f"{OUT}/course_labeling_r2.csv", index=False)
B[["№", "split", "freq", "band", "skill", "n_vac", "course_idx", "rank", "sim"]].to_csv(f"{OUT}/course_labeling_r2_key.csv", index=False)
print("рядків для розмітки:", len(B))

# %% [markdown]
# ## 5. Графіки характеристик вихідних даних і вибірок

# %%
import pandas as pd, numpy as np, textwrap, os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = '../data/'
OUT = BASE + 'step4/figures/'; os.makedirs(OUT, exist_ok=True)
df = pd.read_parquet(BASE + 'step1/jobs_30k.parquet')
print('Колонки:', df.columns.tolist(), '| рядків:', len(df))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})
C1, C2 = '#2b5d9b', '#9bb7d4'

# кількість вимог у вакансії
df['n_req'] = df['job_skills'].fillna('').apply(lambda s: len([x for x in s.split(',') if x.strip()]))

# ---------- Рисунок 3.1: структура та розподіл ----------
panels = []
if 'job_level' in df: panels.append('level')
panels.append('nreq')
if 'search_country' in df: panels.append('country')
panels.append('top_titles')

fig, axs = plt.subplots(1, len(panels), figsize=(5.2*len(panels), 4.6))
axs = np.atleast_1d(axs)
for ax, p in zip(axs, panels):
    if p == 'level':
        v = df['job_level'].value_counts()
        ax.bar(v.index, v.values, color=C1, width=0.55)
        for i, x in enumerate(v.values):
            ax.text(i, x, f'{x:,}\n({x/len(df):.0%})'.replace(',', ' '), ha='center', va='bottom', fontsize=10)
        ax.set_ylim(0, v.max()*1.22); ax.set_title('Рівень посади'); ax.set_ylabel('Кількість вакансій')
    elif p == 'nreq':
        ax.hist(df['n_req'].clip(upper=60), bins=30, color=C1, edgecolor='white')
        med = df['n_req'].median()
        ax.axvline(med, color='#c0392b', lw=1.5, ls='--')
        ax.text(med+1, ax.get_ylim()[1]*0.92, f'медіана = {med:.0f}', color='#c0392b')
        ax.set_title('Кількість вимог у вакансії'); ax.set_xlabel('Вимог на вакансію (понад 60 об’єднано)')
    elif p == 'country':
        v = df['search_country'].value_counts().head(5)[::-1]
        ax.barh(v.index, v.values/len(df)*100, color=C1, height=0.55)
        for i, x in enumerate(v.values/len(df)*100): ax.text(x+0.5, i, f'{x:.0f}%', va='center')
        ax.set_title('Країни (топ-5)'); ax.set_xlabel('Частка вакансій, %'); ax.set_xlim(0, 105)
    elif p == 'top_titles':
        v = df['job_title'].str.title().value_counts().head(8)[::-1]
        ax.barh([t[:28] for t in v.index], v.values, color=C1, height=0.6)
        ax.set_title('Найчастіші назви посад'); ax.set_xlabel('Кількість вакансій')
fig.suptitle(f'Робоча вибірка вакансій LinkedIn'.replace(',', ' '), y=1.02, fontsize=13)
fig.tight_layout()
fig.savefig(OUT + 'linkedin_structure.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.show()

# ---------- Рисунок 3.2: приклад записів (без зайвих полів) ----------
ex = df.sample(4, random_state=7)
cols = {'job_title': 'Назва посади', 'job_location': 'Локація', 'job_level': 'Рівень',
        'job_type': 'Формат', 'job_skills': 'Вимоги (перелік, скорочено)'}
cols = {k: v for k, v in cols.items() if k in ex}
W    = {'job_title': 0.19, 'job_location': 0.16, 'job_level': 0.10, 'job_type': 0.09, 'job_skills': 0.46}
WRAP = {'job_title': 22, 'job_location': 18, 'job_level': 11, 'job_type': 10, 'job_skills': 62}

def cut(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n].rsplit(',', 1)[0] + ', …'

cell, nlines = [], []
for _, r in ex.iterrows():
    row = [textwrap.fill(cut(r[k], 150) if k == 'job_skills' else str(r[k]), WRAP[k]) for k in cols]
    cell.append(row); nlines.append(max(x.count('\n') + 1 for x in row))

# одиниці висоти: заголовок + рядки за кількістю рядків тексту
units = [1.0] + [0.9 + 0.55 * n for n in nlines]
total = sum(units)
fig = plt.figure(figsize=(13.5, total * 0.42))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
tb = ax.table(cellText=cell, colLabels=list(cols.values()), cellLoc='center',
              colWidths=[W[k] for k in cols], bbox=[0, 0, 1, 1])
tb.auto_set_font_size(False); tb.set_fontsize(10.5)

for (r, c), cl in tb.get_celld().items():
    cl.set_height(units[r] / total)
    cl.set_edgecolor('#cfd8e3'); cl.set_linewidth(0.8)
    cl.get_text().set_ha('center'); cl.get_text().set_va('center')
    if r == 0:
        cl.set_facecolor(C1); cl.get_text().set_color('white'); cl.get_text().set_weight('bold')
    else:
        cl.set_facecolor('#f5f8fb' if r % 2 else 'white')

fig.savefig(OUT + 'linkedin_example.png', dpi=220, facecolor='white')   # без bbox_inches='tight'
plt.show()

# %%
import pandas as pd, numpy as np, textwrap, os, re
import matplotlib.pyplot as plt

BASE = '../data/'
OUT = BASE + 'step4/figures/'; os.makedirs(OUT, exist_ok=True)
cd = pd.read_parquet(BASE + 'step3/courses.parquet')
C1 = '#2b5d9b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

# ---------- Рисунок 3.3: структура каталогу ----------
rate_all = pd.to_numeric(cd['course_rating'], errors='coerce').dropna()
zero = int((rate_all == 0).sum()); rate = rate_all[rate_all > 0]
print('курсів без оцінки (0):', zero, '| з оцінкою:', len(rate), '| медіана:', round(rate.median(), 2))

fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={'width_ratios': [1, 1, 1.25]})

# рівень складності
order = ['Beginner', 'Conversant', 'Intermediate', 'Advanced', 'Not Calibrated']
lv = cd['difficulty_level'].fillna('Not Calibrated').astype(str).value_counts()
lv = lv.reindex([o for o in order if o in lv.index] + [i for i in lv.index if i not in order])
ax = axs[0]; y = np.arange(len(lv))[::-1]
ax.barh(y, lv.values, color=C1, height=0.6)
ax.set_yticks(y); ax.set_yticklabels([textwrap.fill(t, 14) for t in lv.index])
for yi, x in zip(y, lv.values):
    ax.text(x + lv.max() * 0.02, yi, f'{x} ({x/len(cd):.0%})', va='center', fontsize=10)
ax.set_xlim(0, lv.max() * 1.3); ax.set_title('Рівень складності'); ax.set_xlabel('Кількість курсів')

# оцінки
ax = axs[1]
ax.hist(rate.clip(lower=3.0), bins=np.arange(3.0, 5.05, 0.1), color=C1, edgecolor='white')
med = rate.median(); ax.axvline(med, color='#c0392b', lw=1.5, ls='--')
ax.text(0.03, 0.80, f'медіана = {med:.2f}', transform=ax.transAxes, color='#c0392b')
ax.text(0.03, 0.93, f'без оцінки: {zero} курсів\nоцінка нижче 3,0: {(rate < 3).sum()}',
        transform=ax.transAxes, va='top', fontsize=9, color='#555')
ax.set_xlim(3.0, 5.05); ax.set_title('Оцінки курсів')
ax.set_xlabel('Середня оцінка (із 5)'); ax.set_ylabel('Кількість курсів')

# організації
ax = axs[2]
org = cd['university'].astype(str).value_counts().head(8)[::-1]
ax.barh([textwrap.fill(t, 26) for t in org.index], org.values, color=C1, height=0.62)
for i, x in enumerate(org.values): ax.text(x + org.max() * 0.01, i, str(x), va='center', fontsize=10)
ax.set_xlim(0, org.max() * 1.12); ax.set_title('Найчастіші організації'); ax.set_xlabel('Кількість курсів')

fig.suptitle(f'Каталог курсів Coursera ({len(cd):,} курсів)'.replace(',', ' '), fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT + 'coursera_structure.png', dpi=220, bbox_inches='tight', pad_inches=0.2, facecolor='white')
plt.show()

# ---------- Рисунок 3.4: приклади записів ----------
def skills_list(v):
    if isinstance(v, (list, tuple, np.ndarray)): return [str(x).strip() for x in v if str(x).strip()]
    s = str(v) if pd.notna(v) else ''
    best = [s] if s.strip() else []
    for sep in ['\n', ';', '|', ',', ' · ', '  ']:
        parts = [t.strip() for t in s.split(sep) if t.strip()]
        if len(parts) > len(best): best = parts
    return best
def cut(s, n): return s if len(s) <= n else s[:n].rsplit(' ', 1)[0] + ' …'

# приклади без пошкоджених символів, з різними рівнями складності
BAD = '\ufffd'
shown = ['course_name', 'difficulty_level', 'skills', 'course_description']
has_bad = cd[shown].astype(str).apply(lambda s: s.str.contains(BAD)).any(axis=1)
print('курсів із пошкодженими символами:', int(has_bad.sum()), 'із', len(cd), f'({has_bad.mean():.1%})')
ex = (cd[~has_bad].groupby('difficulty_level', group_keys=False)
        .apply(lambda g: g.sample(1, random_state=7)).head(4))

cols = {'course_name': 'Назва курсу', 'difficulty_level': 'Рівень',
        'skills': 'Навички (перші 6)', 'course_description': 'Опис (початок)'}
W    = {'course_name': 0.19, 'difficulty_level': 0.12, 'skills': 0.31, 'course_description': 0.38}
WRAP = {'course_name': 24, 'difficulty_level': 20, 'skills': 38, 'course_description': 46}
cell, nlines = [], []
for _, r in ex.iterrows():
    vals = {'course_name': cut(str(r['course_name']), 90),
            'difficulty_level': str(r['difficulty_level']),
            'skills': ', '.join(skills_list(r['skills'])[:6]) + ' …',
            'course_description': cut(str(r['course_description']).replace('\n', ' '), 160)}
    row = [textwrap.fill(vals[k], WRAP[k]) for k in cols]
    cell.append(row); nlines.append(max(x.count('\n') + 1 for x in row))
units = [1.0] + [0.9 + 0.55 * n for n in nlines]; total = sum(units)
fig = plt.figure(figsize=(13.5, total * 0.42)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
tb = ax.table(cellText=cell, colLabels=list(cols.values()), cellLoc='center',
              colWidths=[W[k] for k in cols], bbox=[0, 0, 1, 1])
tb.auto_set_font_size(False); tb.set_fontsize(10.5)
for (r, c), cl in tb.get_celld().items():
    cl.set_height(units[r] / total); cl.set_edgecolor('#cfd8e3'); cl.set_linewidth(0.8)
    cl.get_text().set_ha('center'); cl.get_text().set_va('center')
    if r == 0: cl.set_facecolor(C1); cl.get_text().set_color('white'); cl.get_text().set_weight('bold')
    else: cl.set_facecolor('#f5f8fb' if r % 2 else 'white')
fig.savefig(OUT + 'coursera_example.png', dpi=220, facecolor='white')
plt.show()
print('Збережено в', OUT)

# %%
import os, textwrap
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = "../data"
OUT = f"{ROOT}/step4/figures"; os.makedirs(OUT, exist_ok=True)
SHOW_TRANSITIONS = False        # True: додати третю панель із 25 + 30 переходами

plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': '#555555', 'axes.linewidth': 0.8})
BLUE, LIGHT, RED, HEAD = '#255C99', '#6B9AC4', '#C0392B', '#2b5d9b'

# ======================= Рисунок: характеристики вибірки переходів =======================
P = pd.read_csv(f"{ROOT}/step4/profiles_v3.csv")
jobs = pd.read_parquet(f"{ROOT}/step1/jobs_30k.parquet")
title_l = jobs["job_title"].str.lower()

positions = sorted(P["current_role"].unique())                       # 92 посади
vac = np.array([int(title_l.str.contains(p, regex=False).sum()) for p in positions])
skills = P["n_taken"].value_counts().sort_index()
med_vac, med_sk = int(np.median(vac)), int(P["n_taken"].median())

n = 3 if SHOW_TRANSITIONS else 2
fig, axs = plt.subplots(1, n, figsize=(5.6 * n, 4.2))

def clean(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

# 1) вакансій на посаду
ax, CAP = axs[0], 300
ax.hist(np.clip(vac, 30, CAP), bins=np.linspace(30, CAP, 21), color=BLUE, edgecolor='white')
ax.axvline(med_vac, color=RED, ls='--', lw=1.5)
ax.text(0.97, 0.95, f'медіана = {med_vac}\nмінімум = {vac.min()}', transform=ax.transAxes,
        ha='right', va='top', color=RED, fontsize=9.5)
ticks = [50, 100, 150, 200, 250, 300]
ax.set_xticks(ticks); ax.set_xticklabels([str(t) if t < CAP else f'{CAP}+' for t in ticks])
ax.set_title(f'Вакансій на посаду ({len(positions)} посади)', fontsize=11)
ax.set_xlabel('Кількість вакансій у базі'); ax.set_ylabel('Кількість посад'); clean(ax)

# 2) розмір профілю
ax = axs[1]
ax.bar(skills.index, skills.values, color=BLUE, edgecolor='white', width=0.82)
ax.axvline(med_sk, color=RED, ls='--', lw=1.5)
ax.text(0.97, 0.95, f'медіана = {med_sk}', transform=ax.transAxes, ha='right', va='top', color=RED, fontsize=9.5)
ax.set_xticks(range(int(skills.index.min()), int(skills.index.max()) + 1))
ax.set_title('Профіль людини: кількість навичок', fontsize=11)
ax.set_xlabel('Навичок у профілі (60% вимог вакансії-джерела)')
ax.set_ylabel(f'Кількість переходів (із {len(P)})'); clean(ax)

# 3) за бажанням: переходи для ручної оцінки
if SHOW_TRANSITIONS:
    ax = axs[2]; cats = ['Вибірка для підбору\n(25 переходів)', 'Вибірка для перевірки\n(30 переходів)']
    close, far = [12, 15], [13, 15]; x = np.arange(2); w = 0.34
    b1 = ax.bar(x - w/2, close, w, color=BLUE, label='Близький перехід')
    b2 = ax.bar(x + w/2, far, w, color=LIGHT, label='Далекий перехід')
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3, f'{int(b.get_height())}', ha='center', fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(0, 20)
    ax.set_title('Переходи для ручної оцінки', fontsize=11); ax.set_ylabel('Кількість переходів')
    ax.legend(frameon=False, fontsize=9, loc='upper right'); clean(ax)

fig.tight_layout()
fig.savefig(f"{OUT}/fig_transitions_stats.png", dpi=220, bbox_inches='tight', pad_inches=0.2, facecolor='white')
plt.show()

# ======================= Таблиця-приклад: перехід і оцінені вакансії =======================
def cut(s, k):
    s = str(s); return s if len(s) <= k else s[:k].rsplit(' ', 1)[0] + ' …'

def render(df, headers, widths, wraps, fname, title=None, subtitle=None, fs=10.5):
    cell, nl = [], []
    for _, r in df.iterrows():
        row = [textwrap.fill(str(r[c]), wraps[i]) for i, c in enumerate(df.columns)]
        cell.append(row); nl.append(max(x.count('\n') + 1 for x in row))
    units = [1.0] + [0.9 + 0.55 * k for k in nl]; total = sum(units)
    head = (0.9 if title else 0) + (0.7 if subtitle else 0)
    fig = plt.figure(figsize=(13.5, (total + head) * 0.42))
    ax = fig.add_axes([0, 0, 1, total / (total + head)]); ax.axis('off')
    if title:    fig.text(0.005, 0.985, title, va='top', fontsize=12, weight='bold')
    if subtitle: fig.text(0.005, 0.985 - 0.9 / (total + head), subtitle, va='top', fontsize=10, color='#444')
    tb = ax.table(cellText=cell, colLabels=headers, cellLoc='center', colWidths=widths, bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(fs)
    for (r, c), cl in tb.get_celld().items():
        cl.set_height(units[r] / total); cl.set_edgecolor('#cfd8e3'); cl.set_linewidth(0.8)
        cl.get_text().set_ha('center'); cl.get_text().set_va('center')
        if r == 0: cl.set_facecolor(HEAD); cl.get_text().set_color('white'); cl.get_text().set_weight('bold')
        else: cl.set_facecolor('#f5f8fb' if r % 2 else 'white')
    fig.savefig(f"{OUT}/{fname}", dpi=220, facecolor='white', bbox_inches='tight', pad_inches=0.15)
    plt.show()

v = pd.read_csv(f"{ROOT}/step4/vacancy_labeling_tun_human.csv")
sc = v.groupby(['current_role', 'target_role']).size().reset_index(name='k').query('k >= 3').sample(1, random_state=3)
cur, tgt = sc.iloc[0]['current_role'], sc.iloc[0]['target_role']
ex = v[(v.current_role == cur) & (v.target_role == tgt)].head(3).copy()
ex['vacancy_requirements'] = ex['vacancy_requirements'].map(lambda s: cut(s, 100))
render(ex[['vacancy_title', 'vacancy_requirements', 'fit', 'reach']],
       ['Оцінена вакансія', 'Вимоги вакансії (скорочено)', 'Відповідність цілі (fit)', 'Досяжність (reach)'],
       [0.25, 0.51, 0.12, 0.12], [28, 62, 12, 12], 'example_transition.png',
       title=f'Перехід: поточна посада {cur} → цільова посада {tgt}',
       subtitle='Профіль людини (навички): ' + cut(ex.iloc[0]['profile_skills'], 120))

# %%
import pandas as pd
import textwrap
import matplotlib.pyplot as plt

ROOT = "../data"
P = pd.read_csv(f"{ROOT}/step4/profiles_v3.csv")

# Виключаємо s002 та s095
P = P[~P["scenario_id"].isin(["s002", "s095"])]

# Відбираємо по 2 реальні приклади (близький і далекий) з налаштувальної та контрольної частин
samples = pd.concat([
    P[(P["split"] == "tuning")  & (P["type"] == "близька")].head(2),
    P[(P["split"] == "tuning")  & (P["type"] == "далека")].head(2),
    P[(P["split"] == "control") & (P["type"] == "близька")].head(2),
    P[(P["split"] == "control") & (P["type"] == "далека")].head(2),
], ignore_index=True)

def short_skills(s, n=5):
    items = [x.strip() for x in str(s).split(";") if x.strip()]
    txt = ", ".join(items[:n]) + (" ..." if len(items) > n else "")
    return "\n".join(textwrap.wrap(txt, width=46))

split_map = {"tuning": "Налаштувальна", "control": "Контрольна"}
type_map  = {"близька": "Близький\n(суміжна посада)", "далека": "Далекий\n(інша галузь)"}

rows_data = []
for _, r in samples.iterrows():
    rows_data.append([
        split_map.get(r["split"], r["split"]),
        type_map.get(r["type"], r["type"]),
        "\n".join(textwrap.wrap(str(r["current_role"]), 22)),
        "\n".join(textwrap.wrap(str(r["target_role"]), 22)),
        str(int(r["n_taken"])),
        short_skills(r["skills"], n=5)
    ])

cols = [
    "Частина\nвибірки",
    "Тип\nпереходу",
    "Поточна\nпосада",
    "Бажана\nпосада",
    "Навичок\nу профілі",
    "Наявні навички користувача\n(перші 5 із профілю)"
]

fig, ax = plt.subplots(figsize=(13.5, 6.2))
ax.axis("off")

tbl = ax.table(
    cellText=rows_data,
    colLabels=cols,
    cellLoc="center",
    loc="center",
    colWidths=[0.13, 0.15, 0.16, 0.16, 0.08, 0.32]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.3)
tbl.scale(1, 2.35)

HEADER_BLUE = "#255C99"
ROW_ALT     = "#F5F8FC"
BORDER_GRAY = "#D5DCE6"

for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor(BORDER_GRAY)
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor(HEADER_BLUE)
        cell.set_text_props(color="white", weight="bold", fontsize=9.5)
    else:
        cell.set_facecolor(ROW_ALT if row % 2 == 1 else "white")

plt.tight_layout()
plt.savefig(f"{ROOT}/v3/figures/fig_scenarios_examples.png", dpi=200, bbox_inches="tight")
plt.show()

# %%
import pandas as pd
import textwrap
import matplotlib.pyplot as plt

V3_DIR = "../data/v3"
df = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")

# Беремо по 1–2 показові реальні пари з кожної смуги глибини
# (значення "часта"/"рідкісна" лишаємо як у даних, змінюємо лише підписи)
samples = pd.concat([
    df[(df["depth"] == "1_10")   & (df["stratum_r"] == "часта")].head(2),
    df[(df["depth"] == "11_50")  & (df["stratum_r"] == "часта")].head(2),
    df[(df["depth"] == "51_200") & (df["stratum_r"] == "рідкісна")].head(1),
    df[(df["depth"] == "lex")    & (df["stratum_r"] == "часта")].head(2),
    df[(df["depth"] == "random") & (df["stratum_r"] == "рідкісна")].head(1),
], ignore_index=True)

depth_map = {
    "1_10":   "Позиції 1–10\n(найближчі)",
    "11_50":  "Позиції 11–50\n(помірно близькі)",
    "51_200": "Позиції 51–200\n(віддалені)",
    "lex":    "Лексичний\nзбіг",
    "random": "Випадкові\n(контроль)"
}
split_map = {"train": "Навчальна", "val": "Валідаційна", "test": "Тестова"}
freq_map  = {"часта": "Поширена", "рідкісна": "Рідкісна"}

rows_data = []
for _, r in samples.iterrows():
    rows_data.append([
        split_map.get(r["split"], r["split"]),
        freq_map.get(r["stratum_r"], r["stratum_r"]),
        depth_map.get(r["depth"], r["depth"]),
        "\n".join(textwrap.wrap(str(r["requirement"]), 30)),
        "\n".join(textwrap.wrap(str(r["skill"]), 30)),
        f"{r['cos_minilm']:.2f}"
    ])

cols = [
    "Частина\nвибірки",
    "Поширеність\nвимоги",
    "Смуга / джерело",
    "Вимога вакансії",
    "Навичка",
    "Схожість\nMiniLM"
]

fig, ax = plt.subplots(figsize=(13.2, 5.8))
ax.axis("off")

tbl = ax.table(
    cellText=rows_data,
    colLabels=cols,
    cellLoc="center",
    loc="center",
    colWidths=[0.12, 0.12, 0.17, 0.25, 0.25, 0.09]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.2)
tbl.scale(1, 2.25)

HEADER_BLUE = "#255C99"
ROW_ALT     = "#F5F8FC"
BORDER_GRAY = "#D5DCE6"

for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor(BORDER_GRAY)
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor(HEADER_BLUE)
        cell.set_text_props(color="white", weight="bold", fontsize=9.5)
    else:
        cell.set_facecolor(ROW_ALT if row % 2 == 1 else "white")

plt.tight_layout()
plt.savefig(f"{V3_DIR}/figures/fig_skills_pool_examples.png", dpi=200, bbox_inches="tight")
plt.show()

# %%
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

V3_DIR = "../data/v3"
os.makedirs(f"{V3_DIR}/figures", exist_ok=True)
df = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#555555'
plt.rcParams['axes.linewidth'] = 0.8

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
BLUE = '#255C99'
LIGHT_BLUE = '#6B9AC4'
RED = '#C0392B'

order = ["1_10", "11_50", "51_200", "lex", "random"]
labels = ["Позиції\n1–10\n(найближчі)",
          "Позиції\n11–50\n(помірно\nблизькі)",
          "Позиції\n51–200\n(віддалені)",
          "Лексичний\nзбіг",
          "Випадкові\n(контроль)"]

# ---------- Лівий графік: розподіл косинусної схожості за смугами ----------
data = [df.loc[df["depth"] == d, "cos_minilm"].values for d in order]
bp = axes[0].boxplot(
    data, tick_labels=labels, patch_artist=True, widths=0.5,
    boxprops=dict(facecolor=LIGHT_BLUE, edgecolor=BLUE, linewidth=1.2, alpha=0.85),
    medianprops=dict(color=RED, linewidth=2.0),
    whiskerprops=dict(color=BLUE, linewidth=1.1),
    capprops=dict(color=BLUE, linewidth=1.1),
    flierprops=dict(marker='o', markersize=2.5, alpha=0.35,
                    markerfacecolor=BLUE, markeredgecolor='none')
)
# медіани підписуємо праворуч від ящика, щоб не накладатись на лінії
for i, d in enumerate(data, 1):
    med = np.median(d)
    axes[0].text(i + 0.30, med, f'{med:.2f}', ha='left', va='center',
                 fontsize=9, color=RED, weight='bold',
                 bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))

axes[0].set_title(f'Косинусна схожість за смугами ({len(df):,} пар)'.replace(',', ' '), fontsize=11)
axes[0].set_ylabel('Косинусна схожість (all-MiniLM-L6-v2)')
axes[0].set_ylim(-0.15, 1.05)
axes[0].yaxis.grid(True, color='#DDDDDD', linewidth=0.6)
axes[0].set_axisbelow(True)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# ---------- Правий графік: обсяг пулу ----------
full_cnt  = [int((df["depth"] == d).sum()) for d in order]
human_cnt = [int(((df["depth"] == d) & (df["human"] == 1)).sum()) for d in order]
x = np.arange(len(order))
w = 0.36
b1 = axes[1].bar(x - w/2, full_cnt, width=w, color=BLUE,
                 label=f'Увесь пул ({sum(full_cnt):,} пар)'.replace(',', ' '))
b2 = axes[1].bar(x + w/2, human_cnt, width=w, color=LIGHT_BLUE,
                 label=f'Розмічено людиною ({sum(human_cnt):,} пар)'.replace(',', ' '))
for b in list(b1) + list(b2):
    h = b.get_height()
    axes[1].text(b.get_x() + b.get_width()/2, h + 18, f'{int(h)}',
                 ha='center', va='bottom', fontsize=8.5)

axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_ylim(0, max(full_cnt) * 1.18)
axes[1].set_title('Обсяг пулу за смугами та джерелами', fontsize=11)
axes[1].set_ylabel('Кількість пар «вимога – навичка»')
axes[1].yaxis.grid(True, color='#DDDDDD', linewidth=0.6)
axes[1].set_axisbelow(True)
axes[1].legend(frameon=False, fontsize=8.8, loc='upper right')
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

for ax in axes:
    ax.tick_params(axis='x', labelsize=8.5)

plt.tight_layout()
plt.savefig(f'{V3_DIR}/figures/fig_skills_pool_stats.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
import textwrap
courses = pd.read_parquet(f"{ROOT}/step3/courses.parquet")
K1["етап"] = "1"; K2["етап"] = "2"
A = pd.concat([K1, K2], ignore_index=True)
A["course"] = courses.loc[A["course_idx"], "course_name"].values
sel = pd.concat([A[(A["етап"] == "1") & (A["split"] == s) & (A["freq"] == f)].sample(1, random_state=3)
                 for s in ["tuning", "control"] for f in ["часта", "рідкісна"]] +
                [A[(A["етап"] == "2") & (A["split"] == s)].sample(2, random_state=4) for s in ["tuning", "control"]])
rows = [[part[r["split"]].capitalize(), r["етап"], "\n".join(textwrap.wrap(str(r["skill"]), 28)),
         "\n".join(textwrap.wrap(str(r["course"]), 38)), f"{r['sim']:.2f}"] for _, r in sel.iterrows()]
cols = ["Частина\nвибірки", "Етап", "Навичка", "Найближчий курс", "Схожість\nMiniLM"]
fig, ax = plt.subplots(figsize=(13.2, 5.6)); ax.axis("off")
tbl = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center", colWidths=[0.14, 0.07, 0.26, 0.40, 0.10])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.2); tbl.scale(1, 2.2)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#D5DCE6"); cell.set_linewidth(0.8)
    if r == 0: cell.set_facecolor("#255C99"); cell.set_text_props(color="white", weight="bold", fontsize=9.5)
    else: cell.set_facecolor("#F5F8FC" if r % 2 == 1 else "white")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_course_sample_examples.png", dpi=200, bbox_inches="tight"); plt.show()

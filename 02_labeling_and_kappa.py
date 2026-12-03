# %% [markdown]
# # 02. Автоматична розмітка Gemini та перевірка узгодженості (каппа Коена)
# 
# Відповідає підрозділу **3.1.2** магістерської роботи:
# - фінальний запит (`v3`) для моделі Gemini (`GEMINI_API_KEY` зчитується зі змінних середовища);
# - перевірка узгодженості автоматичної та ручної розмітки за коефіцієнтом $\kappa$ Коена;
# - зведена статистика розмічених вибірок.

# %% [markdown]
# ## 1. Налаштування запиту Gemini (v3) на пілотній вибірці (50 пар)

# %%
import os, json, time, hashlib, datetime
import pandas as pd
from google import genai
from google.genai import types

MODEL = "models/gemini-3.1-flash-lite"
IN_CSV   = f"{V3_DIR}/annotation_pilot_50.csv"
OUT_CSV  = f"{V3_DIR}/llm_labels_pilot_50_v3.csv"
OUT_JSON = f"{V3_DIR}/llm_run_pilot_50_v3.json"

PROMPT = """You are labeling pairs of a job REQUIREMENT and a candidate SKILL.
The requirement is a string from a job posting; the skill is a string from a candidate's resume.

Step 1. Decide whether EACH string is clearly NOT a skill. Only these are NOT skills: benefits and compensation plans, degrees, years of experience, licenses, job titles, company names or types, organizational units, events, work formats (hybrid, remote), records or objects (dates, files), vague adjectives alone (highly skilled, industrial), generic phrases without any concrete content (industry practices). Anything else counts as a skill for this task, including topics, domains, equipment, programs, laws and acronyms: when in doubt, treat the string as a skill and go to Step 2.
Step 2. If both are skills, decide whether the skill satisfies the requirement without any follow-up question from a recruiter.

Labels:
1 = yes. The same skill in a different form (plural, word order, case, abbreviation vs. full name, filler words such as "skills"), or the skill is a MORE SPECIFIC kind of the requirement.
0 = no. The skill is BROADER than the requirement; a different level, object or subject; similar words with a different meaning; the requirement has a part the skill does not cover; a related but separate activity (presentation vs. communication); an ambiguous term that needs a follow-up question.
X = at least one string is clearly not a skill (Step 1), or you cannot understand a string.

Examples:
Requirement: Audit Reporting | Skill: Audit Reports -> 1
Requirement: Registered Nurse | Skill: RN -> 1
Requirement: Chromatography | Skill: Liquid Chromatography -> 1
Requirement: Liquid Chromatography | Skill: Chromatography -> 0
Requirement: Black Belt | Skill: Green Belt -> 0
Requirement: Men's Health | Skill: Women's Health -> 0
Requirement: Customer communication | Skill: Customer presentations -> 0
Requirement: Two or more years of college | Skill: Power PCBs -> X
Requirement: Sales Manager skills | Skill: Sales Manager -> X
Requirement: 401(k) Match | Skill: 401(k) -> X

Answer with JSON only: {"requirement_is_skill": true, "skill_is_skill": true, "label": "1", "reason": "one short sentence"}
If either string is not a skill, the label must be "X".

Requirement: {requirement}
Skill: {skill}"""

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY", ""),
    http_options=types.HttpOptions(timeout=30000),
)

def ask(req, skill, attempts=3):
    prompt = PROMPT.replace("{requirement}", str(req)).replace("{skill}", str(skill))
    last_err = None
    for a in range(attempts):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            raw = r.text
            d = json.loads(raw)
            label = str(d.get("label", "")).strip().upper()
            # якщо хоч один рядок не навичка — примусово X
            if d.get("requirement_is_skill") is False or d.get("skill_is_skill") is False:
                label = "X"
            if label not in {"1", "0", "X"}:
                raise ValueError(f"bad label: {label!r}")
            return label, str(d.get("reason", "")), raw
        except Exception as e:
            last_err = e
            time.sleep(2 * (a + 1))
    return "ERR", f"{type(last_err).__name__}: {last_err}", ""

df = pd.read_csv(IN_CSV)
for c in df.columns:
    lc = c.lower()
    if "requirement" in lc or "вимога" in lc:
        df = df.rename(columns={c: "requirement"})
    elif "skill" in lc or "навичка" in lc:
        df = df.rename(columns={c: "skill"})
print("колонки:", list(df.columns), "| пар:", len(df))

t0 = time.time()
print("тест:", ask(df.loc[0, "requirement"], df.loc[0, "skill"])[:2], f"{time.time()-t0:.1f}s")

run_date = datetime.datetime.now().isoformat(timespec="seconds")
rows, errors_in_row = [], 0
for i, row in df.iterrows():
    t0 = time.time()
    label, reason, raw = ask(row["requirement"], row["skill"])
    rows.append(dict(pair_id=row["pair_id"], llm_label=label, llm_reason=reason,
                     raw=raw, model=MODEL, temperature=0, run_date=run_date))
    print(f"{i+1} / {len(df)}  {label}  {time.time()-t0:.1f}s")
    errors_in_row = errors_in_row + 1 if label == "ERR" else 0
    if errors_in_row >= 3:
        print("3 помилки підряд — зупиняюсь")
        break

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)
json.dump(dict(model=MODEL, temperature=0, run_date=run_date, prompt=PROMPT,
               prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest()),
          open(OUT_JSON, "w"), ensure_ascii=False, indent=2)
print(out["llm_label"].value_counts())

# %%
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HUMAN = f"{V3_DIR}/annotation_pilot_50_human.csv"
LLM   = f"{V3_DIR}/llm_labels_pilot_50_v3.csv"

h = pd.read_csv(HUMAN)
for c in h.columns:
    lc = c.lower()
    if "requirement" in lc or "вимога" in lc:
        h = h.rename(columns={c: "requirement"})
    elif "skill" in lc or "навичка" in lc:
        h = h.rename(columns={c: "skill"})
    elif "comment" in lc or "пояснення" in lc:
        h = h.rename(columns={c: "comment"})
h["label"] = h["label"].astype(str).str.strip().str.upper()

l = pd.read_csv(LLM)
l["llm_label"] = l["llm_label"].astype(str).str.strip().str.upper()

m = h.merge(l[["pair_id", "llm_label", "llm_reason"]], on="pair_id", how="inner")

both = m[m["label"].isin(["1", "0"]) & m["llm_label"].isin(["1", "0"])]
print("пар для κ:", len(both), "з", len(m))
print("κ Коена:", round(cohen_kappa_score(both["label"], both["llm_label"]), 3))
print("частка збігів:", round((both["label"] == both["llm_label"]).mean(), 3))

print("\nТаблиця збігів (рядки — людина, стовпці — LLM):")
print(pd.crosstab(m["label"], m["llm_label"]))

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 250)

print("\nLLM поставила X, а людина ні:")
print(m[(m["llm_label"] == "X") & (m["label"] != "X")][
    ["requirement", "skill", "label", "llm_reason"]].to_string(index=False))

print("\nІнші розбіжності:")
print(m[(m["label"] != m["llm_label"]) & (m["llm_label"] != "X")][
    ["requirement", "skill", "label", "llm_label", "llm_reason"]].to_string(index=False))

# %% [markdown]
# ## 2. Пакетна розмітка основного пулу пар «вимога – навичка» та перевірка κ Коена

# %%
import json, re, time, datetime, hashlib, os
import pandas as pd
from google import genai
from google.genai import types

V3_DIR = "../data/v3"
OUT = f"{V3_DIR}/llm_labels_pool_v4batch.csv"
MODEL = "models/gemini-3.5-flash-lite"
BATCH, PAUSE = 10, 5

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""),
                      http_options=types.HttpOptions(timeout=60_000))

PROMPT = """You are labeling pairs of a job REQUIREMENT and a candidate SKILL.
The requirement is a string from a job posting; the skill is a string from a candidate's resume. Label every pair independently of the other pairs.

Step 1. Decide whether EACH string is clearly NOT a skill. Only these are NOT skills: benefits and compensation plans, degrees, years of experience, licenses and certificates, job titles, company names or types, organizational units, events, work formats (hybrid, remote), records or objects (dates, files), vague adjectives alone (highly skilled, industrial), generic phrases without any concrete content (industry practices). Anything else counts as a skill for this task, including topics, domains, equipment, programs, laws, acronyms, and activities or functions a person performs (documentation, liaison, staff education, hiring): when in doubt, treat the string as a skill and go to Step 2.
Step 2. If both are skills, decide whether the skill satisfies the requirement without any follow-up question from a recruiter.

Labels:
1 = yes. The SAME skill in a different form (plural, word order, case, abbreviation vs. full name, filler words such as "skills"), or the skill is a SUBTYPE of the requirement: every case of the skill is also a case of the requirement (Chromatography -> Liquid Chromatography).
0 = no. The skill is BROADER than the requirement (Supervision of Nurses -> Personnel Supervision); only a part, step, tool, application or related activity of the requirement (Project Management -> Project Scheduling); covers only one half of a compound requirement; a different level, object or subject; similar words with a different meaning; or an ambiguous term that needs a follow-up question. If you hesitate between 1 and 0, answer 0.
X = at least one string is clearly not a skill (Step 1), or you cannot understand a string.

Return ONLY a JSON list with one object per pair, in the same order: [{"id": 1, "label": "1", "reason": "at most 10 words"}, ...]
If either string is not a skill, the label must be "X".

Pairs:
{pairs}"""

pool = pd.read_csv(f"{V3_DIR}/pairs_pool_v3.csv")
cols = ["pair_id","llm_label","llm_reason","model","batch","prompt_sha256","run_date"]
done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=cols)
done = done[done["llm_label"].astype(str).isin(["1","0","X"])]
todo = pool[~pool["pair_id"].isin(set(done["pair_id"]))].sample(frac=1, random_state=42)
sha = hashlib.sha256(PROMPT.encode()).hexdigest()[:16]
print(f"є {len(done)} | лишилось {len(todo)} | запитів ~{-(-len(todo)//BATCH)}")
if len(done) and str(done["prompt_sha256"].iloc[0]) != sha:
    print("увага: текст промпту відрізняється від того, яким розмічено перші пари")

rows = done.to_dict("records")
def save(): pd.DataFrame(rows, columns=cols).to_csv(OUT, index=False)

def ask(chunk):
    lines = [f"{i}. Requirement: {r} | Skill: {s}" for i, (_, r, s) in enumerate(chunk, 1)]
    return client.models.generate_content(
        model=MODEL, contents=PROMPT.replace("{pairs}", "\n".join(lines)),
        config=types.GenerateContentConfig(temperature=0)).text

def parse(text, chunk):
    data = json.loads(text[text.find("["): text.rfind("]") + 1])
    out = {}
    for d in data:
        i = int(d["id"])
        if 1 <= i <= len(chunk):
            out[chunk[i - 1][0]] = (str(d["label"]).strip(), str(d.get("reason", "")))
    return out

items = list(todo[["pair_id","requirement","skill"]].itertuples(index=False, name=None))
chunks = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
bad, skipped, stop = 0, 0, False
for k, c in enumerate(chunks, 1):
    text = None
    for attempt in range(3):                      # повтор лише для лімітів і мережі
        try:
            text = ask(c); break
        except Exception as e:
            s = str(e)
            if "PerDay" in s:
                print("денний ліміт вичерпано, продовжимо після скидання"); stop = True; break
            m_ = re.search(r"retry in ([\d.]+)s", s)
            wait = float(m_.group(1)) + 5 if m_ else 30
            print(f"запит {k}: {s[:110]} | чекаю {wait:.0f} с")
            time.sleep(wait)
    if stop: break
    if text is None:
        bad += 1
        if bad >= 5: print("5 пакетів підряд не пройшли, зупиняюсь, щоб не палити квоту"); break
        continue
    bad = 0
    try:
        res = parse(text, c)                      # помилку формату не повторюємо
    except Exception as e:
        skipped += 1
        print(f"запит {k}: відповідь не розібрано, пакет пропущено ({type(e).__name__})")
        time.sleep(PAUSE); continue
    for pid, (lab, why) in res.items():
        if lab in ("1", "0", "X"):
            rows.append(dict(pair_id=pid, llm_label=lab, llm_reason=why, model=MODEL, batch=k,
                             prompt_sha256=sha, run_date=datetime.date.today().isoformat()))
    save()
    if k % 10 == 0: print(f"{k}/{len(chunks)} запитів | міток {len(rows)}")
    time.sleep(PAUSE)

save()
lab = pd.DataFrame(rows)
m = pool.merge(lab[["pair_id", "llm_label"]], on="pair_id")
print("\nготово:", len(lab), "із", len(pool), "| пропущено пакетів:", skipped)
print(lab["llm_label"].value_counts())
print(pd.crosstab(m["depth"], m["llm_label"]))
print(pd.crosstab(m["stratum_r"], m["llm_label"]))

# %%
import pandas as pd
from sklearn.metrics import cohen_kappa_score
V3_DIR = "../data/v3"

h = pd.read_csv(f"{V3_DIR}/annotation_main_human.csv")
h["label"] = h["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
print("усього пар:", len(h))
print(h["label"].value_counts(dropna=False))

s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv")
s["llm_label"] = s["llm_label"].astype(str)
m = h.merge(s[["pair_id", "split", "depth", "stratum_r", "llm_label"]], on="pair_id")
ok = m[m["label"].isin(["1", "0", "X"])]
print("\nпар із міткою 1/0/X:", len(ok), "із", len(m))

print("\nти проти LLM (усі мітки):")
print(pd.crosstab(ok["label"], ok["llm_label"], rownames=["ти"], colnames=["LLM"]))
b = ok[ok["label"].isin(["1", "0"])]
print("\nзбіг на парах 1/0:", round((b["label"] == b["llm_label"]).mean(), 3),
      "| κ:", round(cohen_kappa_score(b["label"], b["llm_label"]), 3), "| пар:", len(b))
print("\nчастка твоїх «1» за смугами:")
print(b.assign(one=(b["label"] == "1").astype(int)).groupby("depth")["one"].agg(["mean", "count"]).round(2))

# %%
import json, re, time
import pandas as pd

assert "PROMPT" in globals() and "client" in globals(), "спершу запусти велику клітинку розмітки (вона вже не робить запитів)"
V3_DIR = "../data/v3"
MODEL2 = "models/gemini-3.1-flash-lite"

REL_PROMPT = """You are checking pairs of a job REQUIREMENT and a candidate SKILL. For each pair, name the relation of the SKILL to the REQUIREMENT. Choose exactly one:
SAME = the same skill in another form (plural, word order, case, abbreviation vs. full name, filler words such as "skills").
SUBTYPE = the skill is a narrower kind of the requirement: every case of the skill is also a case of the requirement (Requirement: Chromatography, Skill: Liquid Chromatography).
BROADER = the skill is more general than the requirement (Requirement: Liquid Chromatography, Skill: Chromatography).
PART = the skill covers only a part, one half of a compound requirement, a step, a tool or an application of the requirement (Requirement: Organizational and time management, Skill: Time management).
RELATED = same field or shared words, but a different activity, object, level or meaning.
UNRELATED = different fields.
NOT_SKILL = at least one string is not a skill (benefit, degree, years of experience, license or certificate, job title, company, organizational unit, event, work format, vague adjective, generic phrase).
If you hesitate between SAME/SUBTYPE and any other relation, choose the other relation.

Return ONLY a JSON list with one object per pair, in the same order: [{"id": 1, "relation": "SAME", "reason": "at most 10 words"}, ...]

Pairs:
{pairs}"""

def run(model, prompt, items, field, batch=10, pause=5):
    out = {}
    for k in range(0, len(items), batch):
        c = items[k:k + batch]
        lines = [f"{i}. Requirement: {r} | Skill: {s}" for i, (_, r, s) in enumerate(c, 1)]
        for attempt in range(3):
            try:
                t = client.models.generate_content(
                    model=model, contents=prompt.replace("{pairs}", "\n".join(lines)),
                    config=types.GenerateContentConfig(temperature=0)).text
                for x in json.loads(t[t.find("["): t.rfind("]") + 1]):
                    i = int(x["id"])
                    if 1 <= i <= len(c): out[c[i - 1][0]] = str(x[field]).strip().upper()
                break
            except Exception as e:
                s_ = str(e)
                if "PerDay" in s_: print("денний ліміт вичерпано"); return out
                m_ = re.search(r"retry in ([\d.]+)s", s_)
                w = float(m_.group(1)) + 5 if m_ else 30
                print(f"збій: {s_[:100]} | чекаю {w:.0f} с"); time.sleep(w)
        time.sleep(pause)
    return out

h = pd.read_csv(f"{V3_DIR}/annotation_main_human.csv")
h["label"] = h["label"].astype(str).str.strip().str.upper().str.replace(".0", "", regex=False)
s = pd.read_csv(f"{V3_DIR}/pool_v3_split.csv"); s["llm_label"] = s["llm_label"].astype(str)
d = s.merge(h[["pair_id", "label"]], on="pair_id")
vp = d[(d["split"] == "val") & (d["llm_label"] == "1")].reset_index(drop=True)
items = list(vp[["pair_id", "requirement", "skill"]].itertuples(index=False, name=None))
print("пар validation з «так» від Gemini:", len(vp), "| з них твоїх «1»:", int((vp["label"] == "1").sum()))

a = run(MODEL2, PROMPT, items, "label")
b = run(MODEL2, REL_PROMPT, items, "relation")
vp["A"] = vp["pair_id"].map(a); vp["B"] = vp["pair_id"].map(b)
vp.to_csv(f"{V3_DIR}/llm_verify_val.csv", index=False)

truth = vp["label"] == "1"
def report(name, keep):
    kept = int(keep.sum())
    prec = truth[keep].mean() if kept else 0
    rec = keep[truth].mean()
    print(f"{name:28s} залишено {kept:3d} | точність {prec:.2f} | збережено справжніх {rec:.2f}")

print()
report("без перевірки", pd.Series(True, index=vp.index))
report("А: згода двох моделей", vp["A"] == "1")
report("Б: тип зв'язку", vp["B"].isin(["SAME", "SUBTYPE"]))
report("А і Б разом", (vp["A"] == "1") & vp["B"].isin(["SAME", "SUBTYPE"]))
print("\nвідповіді способу Б проти твоїх міток:")
print(pd.crosstab(vp["B"], vp["label"]))

# %% [markdown]
# ## 3. Розмітка та перевірка κ Коена для пар «навичка – курс»

# %%
import json, re, time, os, pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import cohen_kappa_score
OUT = "../data/step4"; RES = f"{OUT}/course_labels_llm.csv"
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""), http_options=types.HttpOptions(timeout=60_000))
MODEL, BATCH, PAUSE = "models/gemini-3.5-flash-lite", 10, 5

PROMPT = """You are labeling pairs of a SKILL (a requirement string from a job posting) and a COURSE recommended for it.
Step 1. Is the skill something a person can learn in a course? If it is a benefit, working condition, background check, personality trait, required years of experience, license or certificate, answer N.
Step 2. If it is a real skill: does the course teach it?
1 = the skill is the topic of the course or one of its main parts.
0 = the course is about something else, only mentions the skill, is merely related, is much narrower (one tool or step) or much broader (the skill is a minor mention), or the skill is ambiguous and the course may be about another meaning. If you hesitate between 1 and 0, answer 0.
X = the skill string cannot be understood, or the course description is empty or corrupted.
Do not judge course quality or level. Return ONLY a JSON list, one object per pair, same order: [{"id": 1, "label": "1"}, ...]

Pairs:
{pairs}"""

rd = lambda f: pd.read_csv(f"{OUT}/{f}", keep_default_na=False)
A = pd.concat([rd("course_labeling_human.csv"), rd("course_labeling_r2_human.csv")], ignore_index=True)
done = rd("course_labels_llm.csv") if os.path.exists(RES) else pd.DataFrame(columns=["№", "llm"])
rows = done.to_dict("records"); todo = A[~A["№"].isin(set(done["№"]))]
print(f"уже є {len(done)} | лишилось {len(todo)} | запитів близько {-(-len(todo) // BATCH)}")
for i in range(0, len(todo), BATCH):
    ch = todo.iloc[i:i + BATCH]; out = None
    lines = [f"{k}. Skill: {r.skill} | Course: {r.course} | Course skills: {r.course_skills} | Description: {r.description}" for k, r in enumerate(ch.itertuples(), 1)]
    for attempt in range(3):
        try:
            txt = client.models.generate_content(model=MODEL, contents=PROMPT.replace("{pairs}", "\n".join(lines)),
                                                 config=types.GenerateContentConfig(temperature=0)).text
            out = json.loads(re.search(r"\[.*\]", txt, re.S).group(0)); assert len(out) == len(ch); break
        except Exception as e:
            print(f"пакет {i // BATCH + 1}: {type(e).__name__}, спроба {attempt + 1}"); out = None; time.sleep(20)
    if out is None: print("зупинка: пакет не вдалось розмітити, запусти клітинку ще раз пізніше"); break
    rows += [{"№": n, "llm": str(o["label"]).strip().upper()} for n, o in zip(ch["№"], out)]
    pd.DataFrame(rows).to_csv(RES, index=False); time.sleep(PAUSE)

norm = lambda s: s.astype(str).str.strip().str.upper().str.replace(".0", "", regex=False).replace({"Х": "X", "Н": "N"})
M = A.assign(human=norm(A["label"])).merge(pd.DataFrame(rows), on="№"); M["llm"] = norm(M["llm"])
print("\nрозмічено Gemini:", len(M), "з", len(A)); print(pd.crosstab(M["human"], M["llm"], margins=True).to_string())
print(f"\nкаппа за всіма мітками: {cohen_kappa_score(M['human'], M['llm']):.2f} | "
      f"каппа «доречний чи ні»: {cohen_kappa_score(M['human'] == '1', M['llm'] == '1'):.2f} | збіг: {(M['human'] == M['llm']).mean():.0%}")
M[M["human"] != M["llm"]][["№", "skill", "course", "human", "llm"]].to_csv(f"{OUT}/course_label_disagreements.csv", index=False)
print("розбіжності збережено у course_label_disagreements.csv")

# %%
LL = pd.read_csv(f"{OUT}/course_labels_llm.csv", keep_default_na=False); LL["llm"] = norm(LL["llm"])
G = D.merge(LL, on="№"); G["label"] = G["llm"]; G = G[G["label"].isin(["1", "0", "N"])].copy()
ncg = G.groupby(["split", "cell"]).size(); G["w"] = [Nc[(s, c)] / ncg[(s, c)] for s, c in zip(G["split"], G["cell"])]
Tg, Cg = G[G["split"] == "tuning"], G[G["split"] == "control"]; dg = choose(Tg)
for name, d, dl in [("твої мітки, твоє δ", C, delta), ("мітки Gemini, твоє δ", Cg, delta), ("мітки Gemini, δ за Gemini", Cg, dg)]:
    a, b = metrics(d, 0.0), metrics(d, dl)
    print(f"{name} (δ = {dl:.2f}): точність {a[0]:.2f} → {b[0]:.2f} | покриття {a[2]:.2f} → {b[2]:.2f} | F0,5 {a[3]:.2f} → {b[3]:.2f}")

# %% [markdown]
# ## 4. Підсумковий обсяг розмічених вибірок

# %%
import pandas as pd
V = '../data/'
S = '../data/'
h = pd.read_csv(V + 'annotation_main_human.csv')
print('розмітка вручну:', h.shape, h.columns.tolist())
h['label'] = h['label'].astype(str).str.strip().str.upper().str.replace('.0', '', regex=False)
sp = pd.read_csv(V + 'pool_v3_split.csv')
m = sp.merge(h[['pair_id', 'label']], on='pair_id', how='left')
print(pd.crosstab(m['split'], m['label'].fillna('немає'), margins=True))
for f in ['course_labeling_human.csv', 'course_labeling_r2_human.csv']:
    d = pd.read_csv(S + f); print(f, d['label'].astype(str).str.upper().value_counts().to_dict())

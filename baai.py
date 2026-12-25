# pip install -U sentence-transformers scikit-learn pandas numpy scipy
import hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- НАСТРОЙКИ ----------
DATA = "final_dataset.csv"
DEMAND = "demand.csv"   # необязательный файл, создавать не нужно
LABELS = "trend_labels.csv"            
OUT, REPORT = "data_scored.csv", "report.md"
NICHE = "Предприниматели понимают идею «Честного знака» — наладить учёт и убрать серые схемы, — но на практике сталкиваются с резким ростом операционной нагрузки: рутина отнимает заметно больше времени и сил, чем раньше, а прибыль от этой дополнительной работы никто не увеличивает."
KEEP = 0.5    
MAX_H = 4     # тренд сохраняет не менее 50% прежнего уровня
MAX_WINDOW = 8     # максимум недель в окне сравнения
MIN_N, P_SIGNAL, PRIOR, SEED = 5, 0.90, 4, 42
PEOPLE = {"пользователь", "предприниматель"}
STOP = """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну ли если уже или ни быть
был него до вас вам для при это этот эта эти также которые который которая чтобы их мы они
может могут будет будут более после через свои свой том году года год об этом этого""".split()

# ---------- 1. ДАННЫЕ ----------
df = pd.read_csv(DATA)
assert df["id"].is_unique, "id должны быть уникальными"
n_raw = len(df)
df["dt"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(None)
df["text"] = df["text"].fillna("").astype(str).str.strip()
df = df[df["dt"].notna() & df["text"].ne("")].reset_index(drop=True)
for c in ["source_type", "signal_type", "author_type"]:
    df[c] = df[c].fillna("unknown").astype(str).str.lower().str.strip()
df["source"] = df["source"].fillna("unknown").astype(str)
df["subtopic"] = df["subtopic"].fillna("").astype(str)
for c in ["anxiety", "impact", "rule_ref", "source_week_total"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["week"] = df["dt"].dt.to_period("W").dt.start_time
uid = "id_" + df["id"].astype(str)
df["dup"] = df["duplicate_group"].astype("string").fillna(uid).astype(str)
df["author"] = df["author_hash"].astype("string").fillna(uid).astype(str)
df["src"] = df[["source", "source_type", "signal_type"]].agg("|".join, axis=1)

weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="7D")
if df["dt"].max().weekday() < 6:
    weeks = weeks[:-1]                    # последняя неделя неполная
T = len(weeks)
assert T >= 6, "Нужно минимум 6 полных недель наблюдений"
H, WIN = min(MAX_H, T // 3), min(MAX_WINDOW, T // 2)
df["t"] = ((df["week"] - weeks[0]).dt.days // 7).clip(upper=T - 1)

# ---------- 2. ЭМБЕДДИНГИ BGE-M3 ----------
_model = None
def embed(texts, name):
    global _model
    texts = list(texts)
    key = hashlib.md5("\x00".join(texts).encode()).hexdigest()[:12]
    path = Path(f"emb_{name}_{key}.npy")
    if path.exists():
        return np.load(path)
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("BAAI/bge-m3")
        _model.max_seq_length = 2048      # уменьшите при нехватке памяти
    e = _model.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=True)
    np.save(path, e)
    return e

X = embed(df["text"], "text")
S = embed(df["subtopic"].where(df["subtopic"].ne(""), df["text"].str[:500]), "subtopic")

# ---------- 3. ТЕМЫ ----------
Z = X + S
Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)

def cluster(k):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)

ks = range(4, max(5, min(20, len(df) // 8)) + 1)
best_k = max(ks, key=lambda k: silhouette_score(Z, cluster(k), metric="cosine"))
df["unit"] = cluster(best_k)
sil = silhouette_score(Z, df["unit"], metric="cosine")
units = sorted(df["unit"].unique())

vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP, sublinear_tf=True,
                      token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
W = vec.fit_transform([" ".join(df.loc[df.unit == u, "text"]) for u in units]).toarray()
terms = vec.get_feature_names_out()
df["centrality"], info, centers = 0.0, {}, []
for i, u in enumerate(units):
    mask = (df["unit"] == u).to_numpy()
    c = Z[mask].mean(0)
    c = c / np.linalg.norm(c)
    centers.append(c)
    df.loc[mask, "centrality"] = Z[mask] @ c
    top = df[mask].sort_values("centrality", ascending=False).iloc[0]
    info[u] = {"name": top["subtopic"] or top["text"][:100],
               "keys": ", ".join(terms[W[i].argsort()[::-1][:6]])}

# ---------- 4. ДИНАМИКА ----------
E = (df.assign(source_week_total=df["source_week_total"].where(df["source_week_total"] > 0))
       .groupby(["src", "week"])["source_week_total"].median().unstack().reindex(columns=weeks))
imputed = float(E.isna().to_numpy().mean())
use_sample = imputed > 0.5    # данных о площадках нет: берём объём самой выборки
if use_sample:
    E = pd.crosstab(df["src"], df["week"]).reindex(columns=weeks, fill_value=0) + 0.5
else:
    E = E.apply(lambda r: r.fillna(r.median()), axis=1).fillna(1.0)
sources, E = E.index, E.to_numpy(float)


media = df[df.source_type == "media"].sort_values("dt").drop_duplicates(["unit", "dup"])
social = df[df.source_type == "social"]
people = social[social.author_type.isin(PEOPLE)].drop_duplicates(["unit", "author", "week"])
other_src = df[~df.source_type.isin(["media", "social"])]
channels = {"all": pd.concat([media, social, other_src]), "media": media,
            "discussion": social, "people": people}

def matrix(d, u):
    d = d[d["unit"] == u]
    return (pd.crosstab(d["src"], d["week"])
              .reindex(index=sources, columns=weeks, fill_value=0).to_numpy(float))

def compare(C, new, old):
    """Рост с поправкой на общее число публикаций площадки."""
    if len(new) == 0 or len(old) == 0:
        return None
    kn, ko = C[:, new].sum(1), C[:, old].sum(1)
    en, eo = E[:, new].sum(1), E[:, old].sum(1)
    n = (kn + ko).sum()
    if n == 0:
        return None
    p0 = ((kn + ko) * en / (en + eo)).sum() / n
    a, b = PRIOR * p0 + kn.sum(), PRIOR * (1 - p0) + ko.sum()
    q = beta.ppf([.1, .5, .9], a, b)
    lo, rr, hi = q / (1 - q) * (1 - p0) / p0
    return dict(n=int(n), new=int(kn.sum()), old=int(ko.sum()),
                rr=rr, lo=lo, hi=hi, p_up=1 - beta.cdf(p0, a, b))

def status(r):
    if r is None or r["n"] < MIN_N: return "мало данных"
    if r["p_up"] >= P_SIGNAL: return "рост"
    if r["p_up"] <= 1 - P_SIGNAL: return "падение"
    return "нет явного изменения"

M = {u: matrix(channels["all"], u) for u in units}

# ---------- 5. ПРИЗНАКИ И ОТВЕТЫ ДЛЯ МОДЕЛИ ----------
def topic_features(u, t):
    """Состояние темы на неделю t; будущее не используется."""
    cur, old = np.arange(max(0, t - H + 1), t + 1), np.arange(max(0, t - 2*H + 1), max(0, t - H + 1))
    g = df[(df.unit == u) & df.t.between(cur[0], t)]
    wk, r = M[u][:, cur].sum(0), compare(M[u], cur, old)
    return {"возраст темы": t - df.loc[df.unit == u, "t"].min(),
            "объём темы": np.log1p(wk.sum()),
            "регулярность по неделям": (wk > 0).mean(),
            "концентрация в одном пике": wk.max() / max(1, wk.sum()),
            "темп роста": np.log(r["rr"]) if r else 0.0,
            "число источников": g["source"].nunique(),
            "число авторов": g["author"].nunique(),
            "доля соцсетей": (g["source_type"] == "social").mean(),
            "доля пользователей и предпринимателей": g["author_type"].isin(PEOPLE).mean(),
            "повторы одного сюжета": len(g) / max(1, g["dup"].nunique())}

def outcome(u, t):
    """1: тема удержалась в следующие H недель; 0: затухла; NaN: ещё неизвестно."""
    if t + H > T - 1:
        return np.nan
    fut, cur = np.arange(t + 1, t + H + 1), np.arange(max(0, t - H + 1), t + 1)
    r = compare(M[u], fut, cur)
    active = (M[u][:, fut].sum(0) > 0).sum()
    return float(r is not None and active >= max(2, H / 2) and r["rr"] >= KEEP)

pairs = {(u, t): (topic_features(u, t), outcome(u, t))
         for u, t in set(zip(df["unit"], df["t"]))}
rows = [pairs[k] for k in zip(df["unit"], df["t"])]
tab = pd.DataFrame([r[0] for r in rows])
tab["тревога"], tab["влияние"] = df["anxiety"], df["impact"]
tab["ссылка на норматив"] = df["rule_ref"]
tab["активность площадки"] = np.log1p(df["source_week_total"].clip(lower=0))
dummies = pd.get_dummies(df[["author_type", "source_type", "signal_type"]],
                         prefix=["автор", "площадка", "формат"], prefix_sep=": ")
tab = pd.concat([tab, dummies], axis=1).astype(float)
tab = tab.fillna(tab.median()).fillna(0)
df["trend_fact"] = [r[1] for r in rows]


if Path(LABELS).exists():                 # ручные ответы важнее автоматических
    lab = pd.read_csv(LABELS, sep=None, engine="python", encoding="utf-8-sig")
    manual = df["id"].map(lab.drop_duplicates("id").set_index("id")["label"])
    df["trend_fact"] = manual.fillna(df["trend_fact"])
    n_manual = int(manual.notna().sum())
else:
    n_manual = 0

m = df["trend_fact"].notna().to_numpy()
y, groups = df.loc[m, "trend_fact"].astype(int).to_numpy(), df.loc[m, "unit"].to_numpy()
per_class = [len(set(groups[y == c])) for c in (0, 1)]
if min(per_class) < 2 or m.sum() < 40:
    if not Path(LABELS).exists():
        t = df[["id", "unit", "subtopic", "text", "url"]].copy()
        t["label"] = df["trend_fact"]
        t.to_csv(LABELS, index=False, encoding="utf-8-sig")
    raise SystemExit(f"Не хватает примеров: тем с хайпом {per_class[0]}, с трендом {per_class[1]}, "
                     f"строк с ответом {m.sum()}. Дополните label (1/0) в {LABELS}.")

# ---------- 6. BGE-M3 + ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ ----------
D, XX = X.shape[1], np.hstack([X, tab.to_numpy()])

def make(kind):
    parts = []
    if kind != "tab":
        parts.append(("emb", PCA(10, whiten=True, random_state=SEED), slice(0, D)))
    if kind != "emb":
        parts.append(("tab", StandardScaler(), slice(D, XX.shape[1])))
    return make_pipeline(ColumnTransformer(parts),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))

def evaluate(kind):
    """Проверка на темах, которых модель не видела при обучении."""
    XL, preds, scores = XX[m], [], []
    for seed in range(5):
        p = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(min(5, *per_class), shuffle=True, random_state=seed)
        for tr, te in cv.split(XL, y, groups):
            if len(set(y[tr])) == 2 and len(tr) >= 15:
                p[te] = make(kind).fit(XL[tr], y[tr]).predict_proba(XL[te])[:, 1]
        ok = ~np.isnan(p)
        if ok.any() and len(set(y[ok])) == 2:
            scores.append((balanced_accuracy_score(y[ok], p[ok] >= .5),
                           average_precision_score(y[ok], p[ok])))
        preds.append(p)
    P = pd.DataFrame(preds).mean().to_numpy()
    return (np.mean(scores, axis=0) if scores else np.array([np.nan, np.nan])), P

quality, oof = {}, None
for kind, title in [("emb", "только bge-m3"), ("tab", "только колонки"),
                    ("both", "bge-m3 + колонки")]:
    quality[title], oof = evaluate(kind)  # в oof остаются оценки итоговой модели
bal = quality["bge-m3 + колонки"][0]
reliable = bool(bal >= 0.65)

clf = make("both").fit(XX[m], y)
proba = clf.predict_proba(XX)[:, 1]
idx = np.flatnonzero(m)
seen = ~np.isnan(oof)
proba[idx[seen]] = oof[seen]              # честные оценки для обучающих строк
df["trend_score"] = proba
df["is_relevant"] = (proba >= 0.5).astype(float)

contrib = clf[:-1].transform(XX) * clf[-1].coef_[0]
contrib = pd.DataFrame(np.column_stack([contrib[:, :10].sum(1), contrib[:, 10:]]),
                       columns=["содержание текста"] + list(tab.columns))

# ---------- 7. ВЫВОДЫ ПО ТЕМАМ ----------
recent, prev = np.arange(T - WIN, T), np.arange(T - 2 * WIN, T - WIN)

def robust(C, r):
    for s in np.flatnonzero(C[:, np.r_[prev, recent]].sum(1)):
        A = C.copy()
        A[s] = 0
        x = compare(A, recent, prev)
        if x is None or (x["rr"] > 1) != (r["rr"] > 1):
            return False
    return True

demand = {}
if Path(DEMAND).exists():
    d = pd.read_csv(DEMAND)
    d["week"] = pd.to_datetime(d["date"]).dt.to_period("W").dt.start_time
    phrases = d["phrase"].astype(str).unique()
    sim = embed(phrases, "demand") @ np.array(centers).T
    link = {p: units[s.argmax()] for p, s in zip(phrases, sim) if s.max() >= 0.5}
    d["unit"] = d["phrase"].astype(str).map(link)
    for u, g in d.dropna(subset=["unit"]).groupby("unit"):
        w = g.groupby("week")["value"].sum().reindex(weeks)
        a, b = w.iloc[recent].mean(), w.iloc[prev].mean()
        if pd.notna(a) and pd.notna(b) and b > 0:
            demand[int(u)] = a / b

def who_grows(st, dem):
    ppl = st["people"]
    if dem is not None:
        ppl = "рост" if dem >= 1.2 else "падение" if dem <= .8 else "нет явного изменения"
    out = []
    if ppl == "рост": out.append("интерес людей")
    if st["discussion"] == "рост": out.append("обсуждение")
    if st["media"] == "рост": out.append("освещение в СМИ")
    text = "растёт " + ", ".join(out) if out else "явного роста по каналам нет"
    return text + ("; интерес людей оценить нельзя" if ppl == "мало данных" else "")

results = []
for u in units:
    g = df[df.unit == u]
    last = g[g.t >= T - WIN]
    base = last if len(last) else g
    score = base["trend_score"].mean()
    sign = 1 if score >= .5 else -1
    why = (contrib.loc[base.index].mean() * sign).nlargest(3)
    r = compare(M[u], recent, prev)
    ch = {c: compare(matrix(channels[c], u), recent, prev)
          for c in ["people", "discussion", "media"]}
    st = {c: status(x) for c, x in ch.items()}
    results.append(dict(**info[u], total=r, status=status(r), ch=ch, st=st, score=score,
        real=score >= .5, share=base["is_relevant"].mean(), demand=demand.get(int(u)),
        why=", ".join(why[why > 0].index) or "явных признаков нет",
        who=who_grows(st, demand.get(int(u))), robust=robust(M[u], r) if r else False,
        anxiety=g["anxiety"].mean(), impact=g["impact"].mean(), rule=g["rule_ref"].mean(),
        links=base.nlargest(3, "centrality")[["subtopic", "url"]]))

# ---------- 8. ОТЧЁТ ----------
# ---------- 8. ОТЧЁТ ----------
import re
DOC = re.compile(r"№|\bакт|закон|постановлен|КоАП", re.I)

def cap(s):
    return s[:1].upper() + s[1:]

def parse_name(name):
    """Делит «документ; суть; отрасль» на понятные части."""
    p = [x.strip() for x in str(name).split(";") if x.strip()] or ["Без названия"]
    body = p[:-1] or p
    title = next((x for x in body if not DOC.search(x)), body[0])
    doc = next((x for x in body if "№" in x and x != title), "")
    return cap(title), doc, (p[-1] if len(p) > 1 else "")

def num(x):
    return f"{x:.1f}".replace(".", ",")

def pubs(n):
    if n % 10 == 1 and n % 100 != 11: return f"{n} публикация"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14): return f"{n} публикации"
    return f"{n} публикаций"

def level(x, limits, words):
    return words[sum(x >= b for b in limits)]

def confidence(r):
    t = r["total"]
    strong = t["lo"] >= 1.2 or t["hi"] <= 0.8
    if r["robust"] and t["n"] >= 20 and strong:
        return "высокая", "публикаций достаточно, и вывод не зависит от одного источника"
    if r["robust"] and t["n"] >= 8:
        return "средняя", "вывод не зависит от одного источника, но публикаций немного"
    if not r["robust"]:
        return "низкая", "вывод не подтверждается, если исключить один из источников"
    return "низкая", "публикаций пока слишком мало"

def channel_text(r):
    names = {"discussion": "в блогах и соцсетях", "media": "в СМИ"}
    out = []
    for c, where in names.items():
        s = r["st"][c]
        out.append({"рост": f"{where} публикаций стало больше",
                    "падение": f"{where} публикаций стало меньше",
                    "мало данных": f"{where} материалов слишком мало для вывода"}
                   .get(s, f"{where} явных изменений нет"))
    text = cap("; ".join(out)) + "."
    if r["st"]["people"] == "рост":
        text += " Пишет больше разных пользователей и предпринимателей: это признак интереса людей."
    if r["demand"] is not None:
        text += f" Поисковый спрос составил {num(r['demand'])} от прежнего уровня."
    return text

for u, r in zip(units, results):
    r["unit"] = u
    r["title"], r["doc"], r["sector"] = parse_name(r["name"])
    r["conf"], r["conf_why"] = confidence(r) if r["total"] else ("низкая", "нет данных")

up = sorted([r for r in results if r["status"] == "рост"], key=lambda r: -r["total"]["lo"])
down = sorted([r for r in results if r["status"] == "падение"], key=lambda r: r["total"]["hi"])
stable = [r for r in results if r["status"] == "нет явного изменения"]
few = [r for r in results if r["status"] == "мало данных"]
people_ok = any(r["st"]["people"] != "мало данных" for r in results)

def card(i, r):
    t, grow = r["total"], r["status"] == "рост"
    p1 = (f"За предыдущие {WIN} недель по теме вышло {pubs(t['old'])}, "
          f"за последние {WIN} недель: {t['new']}. ")
    if grow:
        p1 += (f"С учётом общего объёма публикаций внимание к теме выросло примерно "
               f"в {num(t['rr'])} раза, по осторожной оценке в {num(t['lo'])} раза.")
    else:
        p1 += f"С учётом общего объёма публикаций это примерно {t['rr']:.0%} прежнего уровня."
    impact = level(r["impact"], [.5, 1.5, 2.5], ["минимальное", "умеренное", "заметное", "сильное"])
    worry = level(r["anxiety"], [1.5, 2.3], ["спокойный", "умеренно тревожный", "тревожный"])
    p2 = f"Влияние на бизнес в текстах оценивается как {impact}, тон {worry}. "
    if r["rule"] >= .6:
        p2 += "Большинство авторов ссылается на конкретные нормативные документы. "
    elif r["rule"] <= .3:
        p2 += "Конкретные нормативные документы упоминаются редко. "
    if r["doc"]:
        p2 += f"В ключевой публикации упомянуты: {r['doc']}. "
    if r["sector"]:
        p2 += f"Кого касается: {r['sector']}."
    L = [f"### {i}. {r['title']}", "", p1, "", channel_text(r), "", p2, "",
         f"**Уверенность в выводе: {r['conf']}.** {cap(r['conf_why'])}."]
    if reliable and grow:
        L += ["", "**Прогноз:** " + (f"тема, вероятно, сохранится в ближайшие {H} нед."
              if r["real"] else "тема похожа на кратковременный инфоповод.")]
    L += ["", "Что почитать:", ""]
    L += [f"- [{parse_name(x.subtopic)[0]}]({x.url})" for x in r["links"].itertuples()]
    return "\n".join(L) + "\n"

def section(rows, empty):
    return "\n".join(card(i, r) for i, r in enumerate(rows, 1)) or empty + "\n"

def names(rows):
    return "\n".join(f"- {r['title']}" + (f" ({r['sector']})" if r["sector"] else "")
                     for r in rows) or "Таких тем нет."

def table(rows):
    if not rows:
        return ""
    L = ["| Место | Тема | Было | Стало | Уверенность |", "|---|---|---|---|---|"]
    L += [f"| {i} | {r['title']} | {r['total']['old']} | {r['total']['new']} | {r['conf']} |"
          for i, r in enumerate(rows, 1)]
    return "\n".join(L)

day = lambda i, add=0: (weeks[i] + pd.Timedelta(days=add)).strftime("%d.%m.%Y")
if up:
    summary = (f"Мы сравнили две половины периода по {WIN} недель и проверили {len(units)} тем. "
               f"Признаки роста есть у {len(up)}, признаки спада у {len(down)}. "
               f"Первое место среди растущих занимает тема «{up[0]['title']}».")
else:
    summary = (f"Мы проверили {len(units)} тем. Надёжных признаков роста не найдено; "
               f"признаки спада есть у {len(down)}.")
forecast = (f"Проверка подтвердила, что модель полезна для прогноза на {H} нед." if reliable else
            "Отчёт показывает, что уже изменилось, но не предсказывает, сохранится ли рост. "
            "Автоматическое деление на устойчивые тренды и хайп не прошло проверку, "
            "поэтому в выводах оно не используется.")
people_note = ("" if people_ok else
               "Интерес самих предпринимателей и покупателей по этим данным оценить нельзя: "
               "видно только, о чём пишут авторы и СМИ.")
volume_note = ("Данных об общем числе публикаций на площадках не хватило, поэтому рост измерен "
               "относительно остальных собранных статей." if use_sample else
               "Рост измерен с поправкой на общее число публикаций на площадках.")
tech = "\n".join(f"| {r['title']} | {r['total']['rr']:.2f} | {r['total']['lo']:.2f}–"
                 f"{r['total']['hi']:.2f} | {r['total']['p_up']:.0%} |" for r in up + down)
qual = "\n".join(f"| {k} | {v[0]:.2f} | {v[1]:.2f} |" for k, v in quality.items())
false_exp = sum(1 - r["total"]["p_up"] for r in up) + sum(r["total"]["p_up"] for r in down)

report = f"""# Что меняется в повестке: обзор трендов

## Главное
{summary}

{table(up)}

{forecast} {people_note}

## О чём этот отчёт
{NICHE}

Мы сравнили периоды {day(prev[0])}–{day(prev[-1], 6)} и {day(recent[0])}–{day(recent[-1], 6)}.
Растущей считается тема, которой во втором периоде уделяли заметно больше внимания.

## Темы на подъёме
Выше стоят темы, рост которых подтверждается увереннее.

{section(up, "Надёжных признаков роста не найдено.")}
## Темы на спаде
{section(down, "Надёжных признаков спада не найдено.")}
## Остальные темы
**Без явных изменений:**

{names(stable)}

**Слишком мало публикаций для вывода:**

{names(few)}

## Как пользоваться выводами
Используйте список как повод для разговора с клиентами и более глубокой проверки. Темы с низкой
уверенностью стоит сначала перепроверить по источникам. Для кредитных и инвестиционных решений
одного этого отчёта недостаточно.

## Откуда взяты выводы
**Данные.** Изучено {pubs(len(df))} из {df.source.nunique()} источников за {T} полных недель:
{(df.source_type == 'social').sum()} из блогов и соцсетей, {(df.source_type == 'media').sum()} из СМИ.

**Метод.** Программа объединила близкие по смыслу тексты в темы и сравнила внимание к ним
в двух периодах. Повторы одной новости в СМИ считались один раз. {volume_note}

**Ограничения.** Выборка небольшая, поэтому несколько новых статей могут изменить место темы.
Название темы взято из её самой типичной публикации и может не охватывать все материалы.
Рост числа публикаций не доказывает рост спроса. Часть оценок поставлена языковой моделью
и может содержать ошибки.

## Приложение для аналитика
| Тема | Изменение, раз | 80% интервал | Вероятность роста |
|---|---|---|---|
{tech}

Ожидаемое число ложных сигналов: {false_exp:.1f} из {len(up) + len(down)}.

**Проверка модели «тренд или хайп», горизонт {H} нед.** Тренд: тема активна минимум в
{int(np.ceil(max(2, H / 2)))} из следующих {H} недель и сохраняет от {KEEP:.0%} прежнего уровня.

| Модель (bge-m3, логистическая регрессия) | Сбалансированная точность | PR-AUC |
|---|---|---|
{qual}

Случайный уровень: 0.50 и {y.mean():.2f}. Порог допуска: точность 0.65.
Примеров: {m.sum()} из {len(set(groups))} тем, ручных меток: {n_manual}.
Силуэт кластеров: {sil:.2f}. Пропуски source_week_total: {imputed:.0%}.
"""
Path(REPORT).write_text(report, encoding="utf-8")
df.drop(columns=["dt", "week", "dup", "author", "src", "t", "centrality"]).to_csv(
    OUT, index=False, encoding="utf-8-sig")
print(f"Готово: {REPORT}, {OUT}. Сбалансированная точность: {bal:.2f}")

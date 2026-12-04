"""HARJ-K3: таблицы выходов в `docs/plany/harj/K3/` (STUPENI.csv, TIKERY.csv, GODA.csv, KOEF.csv, SKAN.csv) и сборка всех выходов. Все числа — из записанных рядов (`data/regen/gl3v/HARJ/K3/`), DEV.csv и FULL.csv;
`build()` — единственный путь от рядов к файлам: `--out` пишет его результат, `--check` сравнивает файлы с пересборкой и ничего не пишет."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.harj_h1 import metr

from . import k3_spec as S, k3_vybor as V

STATUS = "разработка; круг 3 (HAR-J по тикерам, обучение без дефектных пар); dev — дата цели ≤ 31.12.2021, full — 2017–2025 по дате прогноза, только ворота; выборка 2026 не открывалась"
YN = {True: "да", False: "нет"}
NAMES = ["b_d", "b_w", "b_m", "g1", "g2", "g3", "g4", "g5", "alpha"]


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def skan_csv(days: pd.DataFrame, rows: list) -> str:
    """SKAN.csv: вид «день» — найденные правилом дни; вид «пары» — исключаемых пар на (ступень, h) и сколько их среди строк оценки 2017–2025 (обязано быть 0)."""
    out = [{"вид": "день", "бумага": r.ticker, "дата": r.date.date(), "цена_пред": r.close_prev, "цена": r.close, "отношение": f6(r.ratio), "rv_дня": f6(r.rv)} for r in days.itertuples()]
    out += [{"вид": "пары", "ступень": r["ступень"], "h": r["h"], "пар": r["pairs"], "в_оценке": r["in_eval"]} for r in rows]
    cols = ["вид", "бумага", "дата", "цена_пред", "цена", "отношение", "rv_дня", "ступень", "h", "пар", "в_оценке"]
    return f"# правило: |ln(close_t / close_(t-1))| > ln 5 между соседними строками бумаги; панель до {S.LAST_DATE}\n" + pd.DataFrame(out, columns=cols).to_csv(index=False)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def frame(st: S.St, h: int, window: str) -> pd.DataFrame:
    d = pd.read_parquet(S.series_path(st, h, window))
    return d.assign(date=pd.to_datetime(d["date"]), tp=pd.to_datetime(d["tp"]))


def loaded() -> dict:
    """Все записанные ряды ступеней: {(id, h, окно): кадр}."""
    return {(s.id, h, w): frame(s, h, w) for s in S.STEPS for h in S.HORIZONS for w in ("dev", "full") if S.series_path(s, h, w).exists()}


def sel_table(dev: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Вход правила выбора `k3_vybor.select`: допуск ступени = допущены все её пары на dev и full; М17 dev и full по горизонтам."""
    t = {}
    for order, s in enumerate(S.CANDS):
        d, f = dev[dev["id"] == s.id].set_index("h"), full[full["id"] == s.id].set_index("h")
        adm = bool(d["adm"].all() and f["adm"].all() and len(d) == 3 and len(f) == 3)
        t[s.id] = {"adm": adm, "dev": {h: float(d.loc[h, "m17_dev"]) for h in S.HORIZONS if h in d.index and d.loc[h, "adm"]},
                   "full": {h: float(f.loc[h, "m17_full"]) for h in S.HORIZONS if h in f.index and f.loc[h, "adm"]}, "param": s.param, "order": order}
    return t


def years_window(s: S.St) -> str:
    if s.closed:
        return "расширяющееся, t⁺ ≤ 31.12.(Y−1)"
    return f"годы Y−{1 + s.window}…Y−2" if s.window else "расширяющееся, дата ≤ 31.12.(Y−2)"


def stupeni(dev, full, sel: dict, ser: dict) -> pd.DataFrame:
    t, chosen = sel_table(dev, full), selected_ids(sel)
    rows = []
    for s in S.STEPS:
        r = {"ступень": s.n, "id": s.id, "что_изменено": s.what, "параметров_на_тикер": s.param, "параметров_всего": s.param * 17, "оценок_dev": s.estimates("dev"),
             "оценок_full": s.estimates("full") if s.cand else "", "окно_обучения": years_window(s)}
        d = dev[dev["id"] == s.id].set_index("h")
        f = full[full["id"] == s.id].set_index("h") if s.cand else None
        r["допущена"] = YN[bool(d["adm"].all() and (f is None or (len(f) == 3 and f["adm"].all())))]
        for h in S.HORIZONS:
            qd = d.loc[h, "m17_dev"] if h in d.index and d.loc[h, "adm"] else None
            qf = f.loc[h, "m17_full"] if f is not None and h in f.index and f.loc[h, "adm"] else None
            r[f"h{h}_М17_dev"], r[f"h{h}_М17_full"] = f6(qd), f6(qf)
            r[f"h{h}_откл_от_цели_%"] = f6(100 * (qf - S.TARGET[h]) / S.TARGET[h]) if qf is not None else ""
            r[f"h{h}_в_коридоре"] = YN[V.in_corridor(h, qf)] if qf is not None else ""
            r[f"h{h}_среднее_9_годовых"] = f6(metr.by_year_tables(ser[(s.id, h, "full")], "full")["M17_mean_of_years"]) if (s.id, h, "full") in ser else ""
        r["в_коридоре_на_всех_трёх"] = YN[s.id in sel["A"]] if s.cand else ""
        r["ключ_dev_R"] = f6(sum(d.loc[h, "m17_dev"] / S.TARGET[h] for h in S.HORIZONS)) if all(h in d.index and d.loc[h, "adm"] for h in S.HORIZONS) else ""
        r["выбрана"] = ", ".join(x for x in chosen.get(s.id, []))
        r["n_train_min"] = int(d["n_min"].min()) if d["n_min"].notna().any() else ""
        r["исключено_пар_h1_h5_h22"] = "/".join(str(int(d.loc[h, "excl_pairs"])) if h in d.index and d.loc[h, "adm"] else "-" for h in S.HORIZONS)
        r["замен_фильтром"] = int(d["repl"].sum() + (f["repl"].sum() if f is not None else 0))
        rows.append(r)
    return pd.DataFrame(rows)


def selected_ids(sel: dict) -> dict:
    """{id: [метки]}: единая выбранная, либо лучшие по горизонтам (картина 1) и ступень картины 2."""
    out: dict = {}
    if sel["single"]:
        out[sel["single"]] = ["единая"]
        return out
    for h, v in sel["pic1"].items():
        if v["chosen"]:
            out.setdefault(v["chosen"], []).append(f"картина 1: h{h}")
    if sel["pic2"]["chosen"]:
        out.setdefault(sel["pic2"]["chosen"], []).append("картина 2")
    return out


def tikery(chosen: dict, ser: dict) -> pd.DataFrame:
    rows = []
    for sid, tags in chosen.items():
        st = next(s for s in S.STEPS if s.id == sid)
        for h in S.HORIZONS:
            q = {w: m17.per_ticker(metr.losses({"a": ser[(sid, h, w)]}, w), ["a"], metr.YEARS[w])["a"] for w in ("full", "dev")}
            for tk in S.TICKERS:
                rows.append({"выбор": "; ".join(tags), "ступень": st.n, "h": h, "бумага": tk, "QLIKE_full": f6(q["full"][tk]), "QLIKE_dev": f6(q["dev"][tk])})
    return pd.DataFrame(rows)


def goda(chosen: dict, ser: dict) -> pd.DataFrame:
    rows = []
    for sid, tags in chosen.items():
        st = next(s for s in S.STEPS if s.id == sid)
        for h in S.HORIZONS:
            tb = metr.by_year_tables(ser[(sid, h, "full")], "full")
            for y in S.FULL_YEARS:
                rows.append({"выбор": "; ".join(tags), "ступень": st.n, "h": h, "год": y, "М17_года_по_бумагам": f6(tb["M17_year"].get(y)), "пул_года_таблица_3_2": f6(tb["pooled_year"].get(y)),
                             "бумаг": int(tb["n_tickers"].get(y, 0)), "цель_2019": S.GOAL_2019[h] if y == 2019 else ""})
            rows.append({"выбор": "; ".join(tags), "ступень": st.n, "h": h, "год": "итог", "М17_года_по_бумагам": f6(tb["M17_window"]), "пул_года_таблица_3_2": f6(tb["D1"]), "бумаг": 17,
                         "цель_2019": f"среднее девяти годовых М17 {f6(tb['M17_mean_of_years'])}; строк {tb['n_rows']}"})
    return pd.DataFrame(rows)


def koef(chosen: dict) -> pd.DataFrame:
    rows = []
    for sid, tags in chosen.items():
        st = next(s for s in S.STEPS if s.id == sid)
        for h in S.HORIZONS:
            info = json.loads(S.info_path(st, h, "full").read_text(encoding="utf-8"))
            names = NAMES[:3 + st.nj] + ["alpha"]
            for a, per in info.items():
                for tk in S.TICKERS:
                    m = per[tk]
                    rows.append({"ступень": st.n, "h": h, "бумага": tk, "якорь": int(a), **{n: f6(c) for n, c in zip(names, m["coef"])}, "n_train": m["n"], "cond": f6(m["cond"])})
    return pd.DataFrame(rows, columns=["ступень", "h", "бумага", "якорь", *NAMES, "n_train", "cond"])


def csv_text(df: pd.DataFrame, sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n" + df.to_csv(index=False)


def build(sha_inputs: str | None = None) -> dict:
    """Все выходы как {имя файла: текст} (без VYBOR.md/REZULTAT.md, их собирает `k3_tekst`)."""
    from . import k3_tekst as T  # noqa: PLC0415

    dev, full = read_table("DEV.csv"), read_table("FULL.csv")
    ser = loaded()
    sel = V.select(sel_table(dev, full))
    chosen = selected_ids(sel)
    sha = {"code": S.code_sha(), "card": S.card_sha(), "inputs": sha_inputs or S.inputs_sha()}
    files = {"STUPENI.csv": csv_text(stupeni(dev, full, sel, ser), sha), "TIKERY.csv": csv_text(tikery(chosen, ser), sha), "GODA.csv": csv_text(goda(chosen, ser), sha), "KOEF.csv": csv_text(koef(chosen), sha)}
    return {"files": files, "sel": sel, "chosen": chosen, "text": T.rezultat(dev, full, sel, chosen, ser, files["STUPENI.csv"]), "t": sel_table(dev, full)}


def cmd_out() -> list:
    from . import k3_tekst as T  # noqa: PLC0415

    b = build()
    S.DOCS.mkdir(parents=True, exist_ok=True)
    if (S.DOCS / "VYBOR.md").exists():
        raise SystemExit("VYBOR.md уже записан (не перезаписывается)")
    (S.DOCS / "VYBOR.md").write_text(T.vybor(b["sel"], b["t"], T.now()), encoding="utf-8")  # выбор записывается раньше таблиц
    for n, text in b["files"].items():
        (S.DOCS / n).write_text(text, encoding="utf-8")
    (S.DOCS / "REZULTAT.md").write_text(b["text"], encoding="utf-8")
    return [b["text"].splitlines()[0]]


def check() -> list:
    """Только чтение: файлы выходов совпадают с пересборкой из рядов (VYBOR.md — кроме строки времени записи)."""
    from . import k3_tekst as T  # noqa: PLC0415

    if not (S.DOCS / "FULL.csv").exists() or not (S.DOCS / "VYBOR.md").exists():
        return []
    b, bad = build(), []
    for n, text in {**b["files"], "REZULTAT.md": b["text"]}.items():
        if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != text:
            bad.append(f"{n}: не совпадает с пересборкой")
    cur = (S.DOCS / "VYBOR.md").read_text(encoding="utf-8")
    if cur != T.vybor(b["sel"], b["t"], T.time_of(cur)):
        bad.append("VYBOR.md: не совпадает с пересборкой")
    return bad

"""HARJ H5: выходы в `docs/plany/harj/H5/`: STUPENI.csv, RAZLOZHENIE.csv, GODA.csv, ZAMENY.csv (таблицы), REZULTAT.md, MANIFEST.json. Все числа — из строк таблицы и кадров записанных рядов (`rows.rows_from`).
В шапке каждого csv — статус, версия кода, хэш входов (`proverka.md` п. 4); читатель — `pandas.read_csv(comment="#")`."""
from __future__ import annotations

import io

import pandas as pd

from models_v2.gl3v.stat import series as sser

from . import crit, metrics, rows as R, spec as S

STATUS = "разработка; dev (t⁺ ≤ 31.12.2021) — допуск, full (2017–2025 по дате прогноза) — только ворота «М17 ≤ 0,740», потом справочно; выборка 2026 не открывалась"
YN = {True: "да", False: "нет", None: "не считался"}
FIELD_RU = {"forma": "форма", "kal": "калибровка", "svob": "свободный член", "k": "k", "skachki": "скачки", "wm": "общий наклон w + m"}
ABOVE_FIX = "docs/otchety/gl3v/FIX/FIX_h5.json"


def header(sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n"


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def csv_text(df: pd.DataFrame, sha: dict) -> str:
    return header(sha) + df.to_csv(index=False)


def read_csv_text(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), comment="#")


def stupeni(rows: list, sel: str | None) -> pd.DataFrame:
    out = []
    for r in rows:
        st = r["st"]
        lo, hi, kind = S.expectation(st)
        hit = None if r["m17_full"] is None else S.in_expectation(st, r["m17_full"])
        out.append({"№": st.n, "ступень": st.name, "id": st.rid, "формула": S.FORMULA[st.n], "параметров": st.param, "оценок_dev": S.estimates(st, "dev"), "оценок_full": S.estimates(st, "full"),
                    "k": st.k, "форма": S.FORMA_RU[st.forma], "калибровка": S.KAL_RU[st.kal], "свободный_член": "по бумагам" if st.svob == "fe" else "общий", "допущена": YN[r["admitted"]],
                    "причина_отказа": "; ".join(r["why"]), "М17_dev": f6(r["m17_dev"]), "М17_full": f6(r["m17_full"]), "запас_к_цели_%": f6(metrics.reserve_pct(r["m17_full"])),
                    "в_коридоре": YN[metrics.in_corridor(r["m17_full"])], "выбрана": YN[st.n == sel], "роль_full": R.role(st, sel, r["admitted"]) if r["m17_full"] is not None else "не считался",
                    "замен_доля_dev_%": f6(r["repl_dev"]), "замен_доля_full_%": f6(r["repl_full"]), "ожидание_карточки": st.ozhid, "попало_в_ожидание": YN[hit]})
    return pd.DataFrame(out)


def diff_fields(a: S.Step, b: S.Step) -> str:
    return ", ".join(FIELD_RU[k] for k, x, y in zip(("forma", "kal", "svob", "k", "skachki", "wm"), a.fields, b.fields) if x != y)


def _row(window: str, block: str, step: str, one: str, a: float, b: float, n: int, src: str, path_total: float | None = None) -> dict:
    d = b - a
    return {"окно": window, "блок": block, "переход": step, "изменение": one, "до": f6(a), "после": f6(b), "Δ": f6(d), "Δ_%до": f6(100.0 * d / a), "доля_пути_%": f6(None if not path_total else 100.0 * d / path_total),
            "строк": n, "источник": src}


def raw_from_kl1(path) -> pd.DataFrame:
    """Сырой ряд = f / c из файла с КЛ1 (как `fix_h_s2`); окно 2017–2025 по дате прогноза."""
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(S.LAST_DATE))])
    d = d.assign(f=d["f"] / d["c"], date=pd.to_datetime(d["date"]))
    return d[d["date"].dt.year.between(2017, 2025)][["date", "ticker", "rv", "f"]].reset_index(drop=True)


def ref_frames() -> dict:
    """Записанные ряды пути 0,7621 → 0,6324 (full, читаются, не пересчитываются): прежняя точная без КЛ, Cjfe без КЛ, точная E1 без КЛ, S1."""
    return {"FINAL": sser.read_frame(S.R / "T1/T1-FULL-FINAL_h5.parquet"), "Cjfe": raw_from_kl1(S.R / "T1/T1s4.Cjfe.KL1.full.h5.parquet"),
            "E1raw": raw_from_kl1(S.EXACT_FILES["full"]), "S1": sser.read_frame(S.R / "UPR11/UPR11.HJ5.S1.full.parquet")}


def razlozhenie(lad, rows: list) -> pd.DataFrame:
    """Блок «лестница»: Δ каждого шага на общих строках (dev и full); блок «путь»: 0,7621 → 0,6324 (full, справочно) по разделу 4 карточки, доля пути — Δ / (S1 − прежняя точная без КЛ)."""
    out, have = [], {r["n"]: r for r in rows}
    for window in ("dev", "full"):
        ok = [s for s in S.LADDER if have[s.n]["admitted"] and lad.has(s, window)]
        q = metrics.m17_many({s.n: lad.final(s, window) for s in ok}, window)
        mark = "" if window == "dev" else " (справочно)"
        for a, b in zip(ok, ok[1:]):
            out.append(_row(window + mark, "лестница", f"{a.n} → {b.n}", diff_fields(a, b), q[a.n], q[b.n], q["_n"], f"ряды {a.rid}, {b.rid}"))
    fr = {n: lad.final(S.BY_N[n], "full") for n in ("2", "3", "4", "5", "6") if lad.has(S.BY_N[n], "full") and have[n]["admitted"]}
    if len(fr) == 5:
        fr = {**ref_frames(), **{f"L{n}": v for n, v in fr.items()}}
        q = metrics.m17_many(fr, "full")
        total = q["S1"] - q["FINAL"]
        chain = [("FINAL", "Cjfe", "скачки: 5 столбцов → 1", "прежняя точная T1-FULL-FINAL без КЛ → Cjfe без КЛ"), ("Cjfe", "E1raw", "общий наклон w + m", "Cjfe → точная E1 без КЛ"),
                 ("E1raw", "L6", "+ КЛ1", "E1 без КЛ → E1 + КЛ1 (ступень 6)"), ("L6", "L5", "k: 1 → 2", "ступень 6 → 5"), ("L5", "L4", "КЛ1 → σ̂²/2", "ступень 5 → 4"),
                 ("L4", "L3", "общий наклон w + m → раздельные", "ступень 4 → 3"), ("L3", "L2", "свободные члены бумаг → общий", "ступень 3 → 2"), ("L2", "S1", "общий наклон w + m (пул)", "ступень 2 → UPR11.HJ5.S1")]
        out += [_row("full (справочно)", "путь", f"{a} → {b}", one, q[a], q[b], q["_n"], src, total) for a, b, one, src in chain]
        out.append(_row("full (справочно)", "путь", "итого: FINAL → S1", "сумма шагов", q["FINAL"], q["S1"], q["_n"], "телескопическая сумма", total))
    return pd.DataFrame(out)


def goda(lad, sel: str | None) -> pd.DataFrame:
    """QLIKE по годам 2017–2025 в двух усреднениях для выбранной ступени и точной версии (6): «по годам, как в таблице 3.2» (пул строк года; итог D1) и «по бумагам» (год — среднее по 17 бумагам; итог М17)."""
    out = []
    for n in dict.fromkeys([sel, "6"]):
        st, fr = S.BY_N[n], lad.final(S.BY_N[n], "full")
        y, t = metrics.yearly(fr), metrics.totals(fr)
        for yr, r in y.iterrows():
            out.append({"версия": st.rid, "ступень": st.name, "год": int(yr), "по_годам_табл32": f6(r["pooled"]), "по_бумагам": f6(r["m17y"]), "строк": int(r["n_rows"]), "бумаг": int(r["n_tickers"])})
        out.append({"версия": st.rid, "ступень": st.name, "год": "итог", "по_годам_табл32": f6(t["d1"]), "по_бумагам": f6(t["mean_m17y"]), "строк": int(y["n_rows"].sum()), "бумаг": 17})
        out.append({"версия": st.rid, "ступень": st.name, "год": "М17 full (бумага → все годы)", "по_годам_табл32": "", "по_бумагам": f6(t["m17"]), "строк": int(y["n_rows"].sum()), "бумаг": 17})
    return pd.DataFrame(out)


def zameny(lad, rows: list) -> pd.DataFrame:
    """Число замен фильтра 1а / 1б по окну, году и бумаге (карточка 1.2)."""
    out = []
    for st in (s for s in S.LADDER if s.forma != "ln"):
        for w in ("dev", "full"):
            if not lad.has(st, w):
                continue
            fr = lad.final(st, w).assign(year=lambda d: d["date"].dt.year)
            g = fr.groupby(["year", "ticker"])["repl"].agg(["size", "sum"]).reset_index()
            out += [{"ступень": st.name, "окно": w, "год": int(r["year"]), "бумага": r["ticker"], "строк": int(r["size"]), "замен": int(r["sum"])} for _, r in g.iterrows()]
    return pd.DataFrame(out, columns=["ступень", "окно", "год", "бумага", "строк", "замен"])


def t2019_line(st: S.Step) -> str:
    """Число протокола t2019, если оно УЖЕ есть для этого id (не считается заново)."""
    d = pd.read_csv(S.T2019_CSV)
    d = d[(d["series_id"] == st.rid) & (d["h"] == S.H)]
    if not len(d):
        return f"для {st.rid} числа протокола t2019 в проекте нет; не считалось"
    r = d.iloc[0]
    return f"протокол t2019 ({r['id']}): QLIKE по пулу {r['qlike_pool']}, по бумагам {r['qlike_m17']}; обучение t⁺ ≤ 2018 (уже записано, заново не считалось)"


def neighbours_text(rows: list, sel: str | None, blockA: pd.DataFrame) -> list:
    full = {r["n"]: r["m17_full"] for r in rows}
    nb = crit.neighbours([r["n"] for r in rows], full, {r["n"]: r["admitted"] for r in rows})
    out = []
    if sel is not None and metrics.in_corridor(full[sel]):
        out.append(f"Выбранная ступень {S.BY_N[sel].name} в коридоре {S.CORRIDOR[0]:.3f}–{S.CORRIDOR[1]:.3f}.")
        return out
    out.append(f"Выбранная ступень {S.BY_N[sel].name if sel else '—'} не попала в коридор {S.CORRIDOR[0]:.3f}–{S.CORRIDOR[1]:.3f}.")
    a, b = nb["above"], nb["below"]
    out.append("Ближайшая сверху (М17 > 0,740): " + (f"{S.BY_N[a[0]].name}, М17 full {a[1]:.6f}" if a else "нет") + "; ближайшая снизу (М17 < 0,703): " + (f"{S.BY_N[b[0]].name}, М17 full {b[1]:.6f}" if b else "нет") + ".")
    if nb["inside"]:
        out.append("Внутри коридора: " + ", ".join(f"{S.BY_N[n].name} ({q:.6f})" for n, q in nb["inside"]) + ".")
    if a and b:
        lo, hi = sorted((a[0], b[0]), key=[s.n for s in S.LADDER].index)
        steps = blockA[(blockA["блок"] == "лестница") & blockA["окно"].str.startswith("full")]
        names = [s.n for s in S.LADDER]
        mask = pd.Series([names.index(t.split(" → ")[0]) >= names.index(lo) and names.index(t.split(" → ")[1]) <= names.index(hi) for t in steps["переход"]], index=steps.index, dtype=bool)
        sub = steps[mask]
        if len(sub):
            m = sub.loc[sub["Δ"].abs().idxmax()]
            out.append(f"Между ними шаг с наибольшим сдвигом: {m['переход']} ({m['изменение']}), Δ = {m['Δ']:+.6f} ({m['Δ_%до']:+.2f} % от значения до шага). Это то, что отделяет коридор от соседей; специально модель не меняется.")
    return out


def manifest(sha: dict, ctrl: dict, reg: dict, adm: dict, sel: str | None) -> dict:
    return {"sha": sha, "controls": ctrl, "registration": {k: reg[k] for k in ("pairs_before", "pairs_after", "n_before", "n_after", "time", "ids")}, "admission": adm, "selected": sel}

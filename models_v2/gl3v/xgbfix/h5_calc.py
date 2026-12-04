"""Лист H5 (XGBoost h = 5, ступень `LAD.XG5.XL6.К1`): таблицы пакета к заморозке из сохранённых рядов. Обучения нет.

Числа считаются функциями проекта: `lest_xg5.frames.final` (ряд ступени с КЛ варианта), `upr8.evalr.ref_frames` (база K2, точная T2S2.D1), `stat.core` (пары, DM), `common.m17`, `common.evalq`.
Окна (PRAVILA п. 0.5): dev (t⁺ ≤ 31.12.2021), full (даты прогноза 2017–2025, как R14), full_strict (дата цели ≤ 31.12.2025), y2019, y2022_2025.
Усреднения (п. 0.6): М17 (по бумагам) и D1 (по годам). Ряды сравнения, которых нет на диске (T2S2.D1 в этой копии), даются пустыми ячейками с пометкой — не оценкой.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, reestr
from models_v2.gl3v.lest_xg5 import decide, frames as LF, report as LR, spec as S
from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.t2 import core as T2C, steps as T2
from models_v2.gl3v.upr8 import evalr as E

from models_v2.gl3v.xgbfix import h5_pack as P  # абсолютный импорт: копия модуля во временном каталоге (мутанты тестов) загружается без пакета

H = 5
OUT = S.ROOT / "docs/plany/xgb/h5"
WINS = ("dev", "full", "full_strict", "y2019", "y2022_2025")
YEARS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026)), "full_strict": tuple(range(2017, 2026)), "y2019": (2019,), "y2022_2025": tuple(range(2022, 2026))}
SERIES = ("XL6K1", "XL6K0", "I5K1", "D1K1", "K2K1")
REFS = ("I5K1", "D1K1")
XL6_ID = {"K1": "LAD.XG5.XL6.К1", "K0": "LAD.XG5.XL6.К0"}  # кириллическая К, как в реестре
NOTE_NO_SERIES = "ряда нет в этой копии"
TARGET_2019 = 0.385  # цель таблицы «тест 2019», h5 (PRAVILA п. 3, С2: 0,270 / 0,385 / 0,459 для h1 / h5 / h22); метрика цели в источнике не названа
TARGET_2019_SRC = "docs/plany/xgb/PRAVILA.md, п. 3 (С2): цели теста 2019 0,270 / 0,385 / 0,459 (h1 / h5 / h22)"


# ---- чистые функции (тесты на синтетике) -----------------------------------------------------------------------------------------------------------------------------
def variants(dev, full, tp=None) -> dict:
    """Кадры одной версии по окнам: dev, full, strict (без пар с датой цели после 31.12.2025, `lest_xg5.report.by_target`)."""
    return {"dev": dev, "full": full, "strict": LR.by_target(full, tp)[0]}


def pair_L(fa: dict, fb: dict, w: str) -> pd.DataFrame:
    """Таблица потерь пары на общих строках окна `w` (a — первая версия, b — вторая; зёрна усредняются в потерях)."""
    if w == "dev":
        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")
    if w == "full_strict":
        return core.pair_losses(fa["strict"], fb["strict"], H, "full")
    L = core.pair_losses(fa["full"], fb["full"], H, "y2019" if w == "y2019" else "full")
    return L[L["year"].isin(YEARS[w])].reset_index(drop=True) if w == "y2022_2025" else L


def own_metrics(L: pd.DataFrame, years) -> dict:
    """Собственные показатели ряда `a`: строки, М17 (по бумагам), D1 (среднее годовых потерь пулом)."""
    ys = list(years)
    return {"n_rows": int(L["year"].isin(ys).sum()), "m17": float(m17.m17(m17.per_ticker(L, ["a"], ys))["a"]), "d1": float(evalq.d1(L, ["a"], tuple(ys))["a"])}


def rel_pct(a: float, b: float) -> float:
    """Разница, % = 100·(М17 a / М17 b − 1): отрицательная — a лучше (PRAVILA п. 0.9)."""
    return 100.0 * (a / b - 1.0)


def p_two_sided(p1: float) -> float:
    """Двусторонний p по одностороннему: 2·min(p1, 1 − p1) (p обратной гипотезы у распределения Стьюдента = 1 − p1; в `stat.core` двустороннего p нет — PRAVILA п. 0.9)."""
    return 2.0 * min(p1, 1.0 - p1)


def dm_row(L: pd.DataFrame, w: str) -> dict:
    """DM проекта (`stat.core.dm_m17` на D_t) и разница %: статистика, односторонний p (a лучше), p обратной гипотезы, двусторонний p."""
    d = core.dm_m17([], [], H, "full", L=L)
    p1, ok = d["p1"], not d["degenerate"]
    pr = 1.0 - p1 if ok else None
    note = "мало наблюдений (один год)" if w == "y2019" else ("справочно" if w != "full" else "")
    return {"n_rows": d["n_rows"], "n_tickers": d["n_tickers"], "T": d["T"], "lag": d["lag"], "m17_a": d["m17_a"], "m17_b": d["m17_b"], "rel_pct": rel_pct(d["m17_a"], d["m17_b"]),
            "dm_hln": d["dm_hln"] if ok else None, "p1": p1 if ok else None, "p_rev": pr, "p_two": p_two_sided(p1) if ok else None, "note": note}


def reg_before_res(rows: list, ident: str) -> dict:
    """Позиция и время строк `reg` / `res` пары (id, h = 5) в реестре; `ok` — `reg` раньше `res` и по позиции, и по времени."""
    reg = [(i, r) for i, r in enumerate(rows) if r["kind"] == "reg" and r["id"] == ident and r.get("h") == str(H)]
    res = [(i, r) for i, r in enumerate(rows) if r["kind"] == "res" and r["id"] == ident and r.get("h") == str(H)]
    if not reg or not res:
        return {"id": ident, "ok": False, "reg_pos": reg[0][0] if reg else None, "res_pos": res[0][0] if res else None, "reg_time": "", "res_time": "", "same_code_sha": False}
    (pr, r0), (ps, r1) = reg[0], res[0]
    return {"id": ident, "ok": bool(pr < ps and r0["time"] < r1["time"]), "reg_pos": pr, "res_pos": ps, "reg_time": r0["time"], "res_time": r1["time"], "same_code_sha": r0["code_sha"] == r1["code_sha"]}


def ext_code_sha(base: Path | None = None, g: Path | None = None) -> str:
    """Расширенный `code_sha`: порядок и формат хэширования — как `lest_xg5.spec.code_sha`, но в список кода добавлены `run.py` и `report.py` (замечание проверяющих ITOG_V2)."""
    base, g = Path(base or Path(S.__file__).parent), Path(g or S.G)
    h = hashlib.sha256()
    for n in tuple(S.CODE_FILES) + ("run.py", "report.py"):
        h.update(f"{n}:".encode() + (base / n).read_bytes())
    for n in S.EXT:
        h.update(f"{n}:".encode() + (g / n).read_bytes())
    return h.hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def num(s):
    """Число из csv лестницы (десятичная запятая); пусто — None."""
    s = (s or "").strip()
    return float(s.replace(",", ".")) if s else None


# ---- чтение рядов ----------------------------------------------------------------------------------------------------------------------------------------------------
def get(sid: str, w: str):
    if sid in ("XL6K1", "XL6K0"):
        return LF.final("XL6", "К1" if sid == "XL6K1" else "К0", w)
    if sid == "I5K1":
        return LF.final("I5", "К1", w)
    return E.ref_frames("XG5", {"D1K1": "exact", "K2K1": "base"}[sid], w)


def load_all() -> dict:
    """{id: кадры по окнам | None}; None — ряда нет на диске (отказ чтения, а не подстановка)."""
    out = {}
    for sid in SERIES:
        try:
            out[sid] = variants(get(sid, "dev"), get(sid, "full"))
        except (sser.NoSeries, FileNotFoundError):
            out[sid] = None
    return out


# ---- таблицы ---------------------------------------------------------------------------------------------------------------------------------------------------------
def t_windows(A: dict) -> tuple:
    rows = []
    for sid in SERIES:
        for w in WINS:
            r = {"series": sid, "window": w, "n_rows": "", "m17": "", "d1": "", "note": NOTE_NO_SERIES if A[sid] is None else ""}
            if A[sid] is not None:
                r |= own_metrics(pair_L(A[sid], A[sid], w), YEARS[w])
            rows.append(r)
    return ["series", "window", "n_rows", "m17", "d1", "note"], rows


def t_years(A: dict) -> tuple:
    rows = []
    for sid in SERIES:
        for w in ("full", "full_strict"):
            if A[sid] is None:
                rows.append({"series": sid, "window": w, "year": "", "loss_pooled": "", "m17_year": "", "note": NOTE_NO_SERIES})
                continue
            L = pair_L(A[sid], A[sid], w)
            pooled, (my, _) = evalq.by_year(L, ["a"])["a"], m17.m17_by_year(L, ["a"], YEARS[w])
            rows += [{"series": sid, "window": w, "year": y, "loss_pooled": float(pooled[y]), "m17_year": float(my.loc[y, "a"]), "note": ""} for y in YEARS[w]]
    return ["series", "window", "year", "loss_pooled", "m17_year", "note"], rows


def t_tickers(A: dict) -> tuple:
    rows = []
    for w in ("dev", "full", "full_strict"):
        q = {s: m17.per_ticker(pair_L(A[s], A[s], w), ["a"], YEARS[w])["a"] for s in ("XL6K1", "I5K1", "D1K1") if A[s] is not None}
        rank = q["XL6K1"].rank(method="min")
        for t in sorted(q["XL6K1"].index):
            x = q["XL6K1"][t]
            rows.append({"window": w, "ticker": t, "XL6K1": x, "I5K1": q["I5K1"][t], "D1K1": q["D1K1"][t] if "D1K1" in q else "", "share_pct": 100.0 * x / float(q["XL6K1"].sum()), "rank": int(rank[t]),
                         "vs_i5_pct": rel_pct(x, q["I5K1"][t]), "vs_d1_pct": rel_pct(x, q["D1K1"][t]) if "D1K1" in q else ""})
    return ["window", "ticker", "XL6K1", "I5K1", "D1K1", "share_pct", "rank", "vs_i5_pct", "vs_d1_pct"], rows


def t_dm(A: dict) -> tuple:
    rows = []
    for ref in REFS:
        for w in WINS:
            r = {"ref": ref, "window": w, "n_rows": "", "n_tickers": "", "T": "", "lag": "", "m17_a": "", "m17_b": "", "rel_pct": "", "dm_hln": "", "p1": "", "p_rev": "", "p_two": "", "note": NOTE_NO_SERIES if A[ref] is None else ""}
            if A[ref] is not None:
                r = {**r, **dm_row(pair_L(A["XL6K1"], A[ref], w), w)}
            rows.append(r)
    return ["ref", "window", "n_rows", "n_tickers", "T", "lag", "m17_a", "m17_b", "rel_pct", "dm_hln", "p1", "p_rev", "p_two", "note"], rows


def gate_items() -> list:
    """Цель full и ворота (цель с буфером 3 %, `lest_xg5.spec.gate`) для таблицы В2: (подпись, значение, запись, допуск)."""
    return [("цель full (TSELI_12.csv)", S.target(), None, 0.0), ("ворота: М17 full ≤", S.gate(), None, 0.0)]


def t_b2(A: dict) -> tuple:
    """Критерий В2: пересчёт из рядов против записанного в `STUPENI.csv`; отвергнутые ниже — из `RESHENIE.csv`."""
    rec = {r["id"]: r for r in csv.DictReader((S.REZ / "STUPENI.csv").open(encoding="utf-8"))}[XL6_ID["K1"]]
    m = decide.measures(decide.loss_table(A["XL6K1"]["dev"], A["K2K1"]["dev"], "dev"))
    mf = own_metrics(pair_L(A["XL6K1"], A["XL6K1"], "full"), YEARS["full"])["m17"]
    items = [("потеря dev к K2, %", m["loss_pct"], num(rec["потеря_dev_к_K2_%"]), 0.0006), ("бумаг ≤ 1,0 % (из 17)", m["tickers_ok"], num(rec["бумаг_потеря<=1,0_из_17"]), 0.0),
             ("лет ≤ 1,0 % (из 5)", m["years_ok"], num(rec["лет_потеря<=1,0_из_5"]), 0.0), ("кризис 2020-02…04 к K2, %", m["crisis"], num(rec["кризис_2020-02..04_к_K2_%"]), 0.0006),
             ("М17 full", mf, num(rec["М17_full"]), 0.00006), *gate_items(), ("порог бумаг", decide.THR["tickers"], None, 0.0), ("порог лет", decide.THR["years"], None, 0.0),
             ("порог потери, %", decide.THR["lim"], None, 0.0)]
    rows = [{"item": k, "recomputed": v, "recorded": rv if rv is not None else "", "match": (abs(v - rv) <= tol) if rv is not None else ""} for k, v, rv, tol in items]
    rows.append({"item": "В2 пройдена по пересчёту", "recomputed": int(decide.b2_pass({**m, "tickers_ok": m["tickers_ok"], "years_ok": m["years_ok"], "crisis": m["crisis"], "m17_full": mf})), "recorded": rec["В2_прошла_все_четыре"], "match": ""})
    return ["item", "recomputed", "recorded", "match"], rows


def t_reject() -> tuple:
    row = next(r for r in csv.DictReader((S.REZ / "RESHENIE.csv").open(encoding="utf-8")) if r["критерий"] == "B2")
    rows = [{"kind": "B2", "text": f"выбрана {row['выбрана']}: М17 dev {row['М17_dev']}, М17 full {row['М17_full']}, запас к цели {row['запас_к_цели_%']} %"}]
    return ["kind", "text"], rows + [{"kind": "отвергнута ниже", "text": x.strip()} for x in row["отвергнуты_нижние (по В2: условия, которые не прошли)"].split(" | ")]


def _models(p: Path) -> list:
    return json.loads(p.read_text())["models"]


def t_complexity() -> tuple:
    rows = []
    for sid, (pat, seeds) in {"XL6K1": (lambda st, s: S.series_path("XL6", st, s), S.SEEDS3), "I5K1": (lambda st, s: S.U.series_path("XG5", "I5", st, s), S.SEEDS3)}.items():
        for st in ("dev", "add"):
            for s in seeds:
                for m in _models(pat(st, s).with_suffix(".json")):
                    rows.append({"series": sid, "stage": st, "seed": s, "anchor": m["anchor"], "trees": m["trees"], "leaves": m["leaves"], "fit_sec": m.get("fit_sec", "")})
    return ["series", "stage", "seed", "anchor", "trees", "leaves", "fit_sec"], rows


def t_summary(cx_rows: list) -> tuple:
    """Сложность XL6·К1 по рядам; расчётные суммы — только по различным парам (якорь, зерно): повторный расчёт 2021 в добавке — детерминизм, в сумму не входит."""
    d = pd.DataFrame([r for r in cx_rows if r["series"] == "XL6K1"])
    uniq = d[(d["stage"] == "dev") | (d["anchor"] > 2021)]
    i5 = pd.DataFrame([r for r in cx_rows if r["series"] == "I5K1" and r["stage"] == "dev"])
    meta = json.loads(S.series_path("XL6", "dev", 42).with_suffix(".json").read_text())
    kv = [("inputs", "+".join(meta["features"])), ("n_inputs", len(meta["features"])), ("depth", meta["cfg"]["depth"]), ("tree_cap", meta["cfg"]["cap"]), ("seeds", "+".join(map(str, S.SEEDS3))),
          ("anchors", f"{int(uniq['anchor'].min())}–{int(uniq['anchor'].max())}"), ("trainings_dev", int((d["stage"] == "dev").sum())), ("trainings_add_new", int((uniq["stage"] == "add").sum())),
          ("trainings_add_recheck_2021", int(((d["stage"] == "add") & (d["anchor"] == 2021)).sum())), ("trainings_full_distinct", len(uniq)), ("trees_mean", float(uniq["trees"].mean())),
          ("trees_min", int(uniq["trees"].min())), ("trees_max", int(uniq["trees"].max())), ("leaves_mean", float(uniq["leaves"].mean())), ("leaves_min", int(uniq["leaves"].min())),
          ("leaves_max", int(uniq["leaves"].max())), ("fit_sec_sum_dev", float(d[d["stage"] == "dev"]["fit_sec"].sum())), ("fit_sec_sum_full_distinct", float(uniq["fit_sec"].sum())),
          ("trees_mean_dev", float(d[d["stage"] == "dev"]["trees"].mean())), ("leaves_mean_dev", float(d[d["stage"] == "dev"]["leaves"].mean())), ("i5_models_dev", len(i5)), ("i5_n_inputs", _models(S.U.series_path("XG5", "I5", "dev", 42).with_suffix(".json"))[0]["n_inputs"]),
          ("i5_trees_mean_dev", float(i5["trees"].mean())), ("i5_leaves_mean_dev", float(i5["leaves"].mean())), ("code_sha_old", S.code_sha()), ("code_sha_ext", ext_code_sha()),
          ("code_sha_manifest", json.loads((S.REZ / "MANIFEST.json").read_text())["code_sha"]),
          ("target_test2019", TARGET_2019), ("target_test2019_source", TARGET_2019_SRC), ("d1_series_symlinks", sum(os.path.islink(S.ROOT / f"data/regen/gl3v/U/T2S2/D1_h5_s{x}.parquet") for x in S.SEEDS3)),
          ("code_sha_closure", P.closure_sha(P.closure(root=S.ROOT), S.ROOT)), ("closure_n_files", len(P.closure(root=S.ROOT))), ("closure_entries", " + ".join(P.ENTRIES)),
          ("x0_order_path", str(T2C.ORDER.relative_to(S.ROOT))), ("x0_order_sha256", P.sha256_file(T2C.ORDER)), ("xgboost_version", P.xgboost_version())]
    return ["key", "value"], [{"key": k, "value": v} for k, v in kv]


def t_spec() -> tuple:
    meta = json.loads(S.series_path("XL6", "dev", 42).with_suffix(".json").read_text())
    src = "data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s42.json"
    rows = [("входы", " + ".join(meta["features"]), src + " (features)"), ("глубина деревьев", meta["cfg"]["depth"], src + " (cfg.depth): пни"), ("потолок деревьев (ES)", meta["cfg"]["cap"], src + " (cfg.cap)"),
            ("ранняя остановка", f"patience {T2.PATIENCE} по rmse на ln-шкале; блок ES — год A−1 по t⁺; в обучение блок не входит", "models_v2/gl3v/t2/steps.py (PATIENCE, fit_es); t2s5/calc.py (fit_anchor)"),
            ("обучение якоря A", "пары с t⁺ ≤ 31.12.(A−2); блок ES — t⁺ в году A−1", "t2s5/calc.py (fit_anchor: assert по t⁺)"), ("зёрна", "42, 43, 44; потери зёрен усредняются, не прогнозы", "lest_xg5/spec.py (SEEDS3); PRAVILA п. 0.4"),
            ("частота переоценки", "раз в год (якорь = год теста: 2017…2025)", "lest_xg5/spec.py (STEPS['XL6'].refit = 1); t2s5/calc.py (anchor)"),
            ("шаг (learning_rate)", meta["hp"]["learning_rate"], src + " (hp)"), ("subsample", meta["hp"]["subsample"], src + " (hp)"), ("colsample_bytree", meta["hp"]["colsample_bytree"], src + " (hp)"),
            ("min_child_weight", meta["hp"]["min_child_weight"], src + " (hp)"), ("reg_alpha", meta["hp"]["reg_alpha"], src + " (hp)"), ("reg_lambda", meta["hp"]["reg_lambda"], src + " (hp)"),
            ("gamma", meta["hp"]["gamma"], src + " (hp)"), ("калибровка КЛ1", "множитель exp(Var(ln(y/F))/2) по закрытым парам (t⁺ ≤ d), при < 60 закрытых парах — 1; пост-обработка того же ряда", "models_v2/gl3v/kal/pit.py (_from_sums, MIN_PAIRS); kal/calc.py"),
            ("КЛ0 (К0)", "тот же ряд без калибровки", "lest_xg5/spec.py (KL_OF)"), ("ключ входов матрицы", meta["inputs_key"], src + " (inputs_key)")]
    return ["parameter", "value", "source"], [{"parameter": a, "value": b, "source": c} for a, b, c in rows]


def t_sha(A: dict) -> tuple:
    rel = lambda p: str(Path(os.path.abspath(p)).relative_to(S.ROOT))  # noqa: E731  # без resolve: ряды D1 лежат символьными ссылками на другую копию
    files = [("series", "XL6", p) for st in ("dev", "add") for s in S.SEEDS3 for p in (S.series_path("XL6", st, s), S.series_path("XL6", st, s).with_suffix(".json"))]
    files += [("comparator", "I5", S.U.series_path("XG5", "I5", st, s).with_suffix(x)) for st in ("dev", "add") for s in S.SEEDS3 for x in (".parquet", ".json")]
    files += [("comparator", "K2", S.ROOT / f"data/regen/gl3v/T2/T2S5.K2_h5_{st}_s{s}.parquet") for st in ("dev", "add") for s in S.SEEDS3]
    files += [("comparator", "D1", S.ROOT / f"data/regen/gl3v/U/T2S2/D1_h5_s{s}.parquet") for s in S.SEEDS3] + [("panel", "t_plus", S.ROOT / "moex_volatility/data/features/features_all.parquet")]
    rows = [{"kind": k, "of": o, "path": rel(p), "sha256": sha_file(p) if Path(p).exists() else "", "bytes": Path(p).stat().st_size if Path(p).exists() else "", "status": "есть" if Path(p).exists() else "нет файла"} for k, o, p in files]
    return ["kind", "of", "path", "sha256", "bytes", "status"], rows


def t_code() -> tuple:
    d = Path(S.__file__).parent
    rows = [{"file": f"models_v2/gl3v/lest_xg5/{n}", "sha256": sha_file(d / n), "in_old": int(n in S.CODE_FILES), "in_ext": 1} for n in tuple(S.CODE_FILES) + ("run.py", "report.py")]
    rows += [{"file": f"models_v2/gl3v/{n}", "sha256": sha_file(S.G / n), "in_old": 1, "in_ext": 1} for n in S.EXT]
    return ["file", "sha256", "in_old", "in_ext"], rows


def t_closure() -> tuple:
    """Замыкание импортов расчёта ступени (статически, `h5_pack.closure`): файл, sha256, входил ли в прежний и в расширенный code_sha."""
    old = {f"models_v2/gl3v/lest_xg5/{n}" for n in S.CODE_FILES} | {f"models_v2/gl3v/{n}" for n in S.EXT}
    ext = old | {f"models_v2/gl3v/lest_xg5/{n}" for n in ("run.py", "report.py")}
    rows = [{"file": f, "sha256": sha_file(S.ROOT / f), "in_old": int(f in old), "in_ext": int(f in ext)} for f in P.closure(root=S.ROOT)]
    return ["file", "sha256", "in_old", "in_ext"], rows


def t_verify() -> tuple:
    """Файл независимой проверки H5 (`proverki/VERIFY_H5.md`): sha256 на момент сборки, вердикт и цитаты — только из файла. Файла нет — строки без sha и вердикта."""
    p = S.ROOT / P.VERIFY_REL
    ok = p.is_file()
    return ["kind", "section", "text"], P.verify_rows(p.read_text(encoding="utf-8") if ok else "", sha_file(p) if ok else "")


def t_reestr() -> tuple:
    rows = reestr.read(reestr.REESTR)
    out = []
    for v in ("К0", "К1"):
        c = reg_before_res(rows, f"LAD.XG5.XL6.{v}")
        meta = json.loads(S.series_path("XL6", "dev", 42).with_suffix(".json").read_text())
        out.append({**c, "series_code_sha_eq_reg": int(any(r["kind"] == "reg" and r["id"] == c["id"] and r["code_sha"] == meta["code_sha"] for r in rows)), "ok": int(c["ok"]), "same_code_sha": int(c["same_code_sha"])})
    return ["id", "ok", "reg_pos", "res_pos", "reg_time", "res_time", "same_code_sha", "series_code_sha_eq_reg"], out


def t_parity(A: dict) -> tuple:
    """Определения М17 / D1 этого листа против чисел манифеста FIX_h5 (R14) на тех же версиях — проверка одного определения (Д7)."""
    man = {v["series_id"]: v["numbers"] for v in json.loads((S.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text())["versions"]}
    rows = []
    for sid, mid in (("I5K1", "UPR8.XG5.I5"), ("D1K1", "T2S2.D1")):
        for w, k in (("dev", "dev"), ("full", "full")):
            mine = own_metrics(pair_L(A[sid], A[sid], w), YEARS[w]) if A[sid] is not None else {"m17": "", "d1": ""}
            for key in ("m17", "d1"):
                mv = man[mid][f"{key}_{k}"]
                rows.append({"series": sid, "window": w, "metric": key, "mine": mine[key], "manifest_R14": mv, "abs_diff": abs(mine[key] - mv) if mine[key] != "" else ""})
    return ["series", "window", "metric", "mine", "manifest_R14", "abs_diff"], rows


def t_ready() -> tuple:
    """Сухая проверка готовности к заморозке (шаги §G карты входов): что выполнено, что остаётся дирижёру основной линии. Только чтение."""
    fx, ident = S.ROOT / "docs/otchety/gl3v", XL6_ID["K1"]
    spec_ids = {r["series_id"] for r in csv.DictReader((fx / "FIX/FIX_R4_SPEC.csv").open(encoding="utf-8"))}
    kal = [r for r in csv.DictReader((fx / "KAL/KAL_OSN.csv").open(encoding="utf-8")) if "LAD" in (r["series"] + r["label"] + r["model"])]
    ver = [r for r in csv.DictReader((fx / "VERIFY_STATUS_ITOG.csv").open(encoding="utf-8")) if r["объект"] == ident]
    try:
        chk = LR.check()
        chk_s, chk_e = ("выполнен", "check: ok") if not chk else ("красный", "; ".join(chk)[:200])
    except Exception as e:  # noqa: BLE001
        chk_s, chk_e = "красный", f"{type(e).__name__}: {str(e)[:160]}"
    try:
        from models_v2.gl3v.common import fix_h_r4, fix_h_src  # noqa: PLC0415
        hand, files = (ident, H) in fix_h_r4.NEW, fix_h_src.raw_files(ident, H)
    except Exception as e:  # noqa: BLE001
        hand, files = None, [type(e).__name__]
    reg = [reg_before_res(reestr.read(reestr.REESTR), f"LAD.XG5.XL6.{v}")["ok"] for v in ("К0", "К1")]
    have = all(S.series_path("XL6", st, s).exists() for st in ("dev", "add") for s in S.SEEDS3)
    rows = [(1, "ряды XL6 посчитаны; регистрации К0/К1 (`reg`) раньше `res`", "выполнено" if all(reg) and have else "не выполнено", "h5_reestr.csv; h5_sha.csv"),
            (2, "строка в `FIX/FIX_R4_SPEC.csv` через наложение `FIX_R<N>_SPEC.csv` (роль версии)", "остаётся" if ident not in spec_ids else "выполнено", f"в FIX_R4_SPEC.csv {'нет' if ident not in spec_ids else 'есть'} строки {ident}; заготовка — ZAMOROZKA.md"),
            (3, "числа версии в `KAL/KAL_OSN.csv` или `FIX_READY.md` (М17 dev / full, D1)", "остаётся" if not kal else "выполнено", f"строк LAD в KAL_OSN.csv: {len(kal)}; заготовка чисел — ZAMOROZKA.md"),
            (4, "независимая проверка: строка в `VERIFY_STATUS_ITOG.csv` и `VERIFY_*.md`", "остаётся" if not ver else "выполнено", f"строк {ident} в VERIFY_STATUS_ITOG.csv: {len(ver)}; проверка H5 — отдельный агент (PRAVILA п. 0.11)"),
            (5, "метаданные и критерий: `RESHENIE.csv`, `REZULTAT.md`, `MANIFEST.json` есть; `lest_xg5.run --check` зелёный в этой копии", "выполнено" if chk_s == "выполнен" else "не выполнено", f"`lest_xg5.report.check()` ({chk_s}): {chk_e}"),
            (6, "обработчик версии в `common/fix_h_r4.NEW` (образец `fix_h_s12.NEW`): без него `fix_h --plan 5` версию не видит", "остаётся" if not hand else "выполнено", f"({ident!r}, {H}) в fix_h_r4.NEW: {hand}; `fix_h_src.raw_files`: {len(files)} файлов (имена рядов LEST.XG5.XL6_* другого образца)"),
            (7, "`fix_h --plan 5` («Готово к заморозке: да»), затем `--freeze 5 REV` и `--check 5`", "остаётся", "plan() файлов не пишет (запись — freeze и merge_overlay); XL6 в план не входит, пока нет шагов 2, 3, 4, 6; `--freeze` — дирижёр основной линии")]
    cols = ("step", "what", "status", "evidence")
    return list(cols), [dict(zip(cols, r)) for r in rows]


def compute() -> dict:
    """Все таблицы пакета: имя файла → (столбцы, строки). Читает ряды; ничего не пишет."""
    A = load_all()
    need = [s for s in ("XL6K1", "XL6K0", "I5K1", "K2K1") if A[s] is None]
    if need:
        raise SystemExit(f"нет рядов {need}: пакет не строится")
    cx = t_complexity()
    return {"h5_windows.csv": t_windows(A), "h5_years.csv": t_years(A), "h5_tickers.csv": t_tickers(A), "h5_dm.csv": t_dm(A), "h5_b2.csv": t_b2(A), "h5_b2_reject.csv": t_reject(),
            "h5_complexity.csv": cx, "h5_summary.csv": t_summary(cx[1]), "h5_spec.csv": t_spec(), "h5_sha.csv": t_sha(A), "h5_code.csv": t_code(), "h5_reestr.csv": t_reestr(), "h5_parity.csv": t_parity(A), "h5_gotovnost.csv": t_ready(),
            "h5_closure.csv": t_closure(), "h5_verify.csv": t_verify()}


def to_text(cols: list, rows: list) -> str:
    """csv-текст: числа с плавающей точкой — `repr` (воспроизводимо), None → пусто."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if r[c] is None else (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c]) for c in cols])
    return out.getvalue()

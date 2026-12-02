"""П4-K1U: таблица для решения владельца о включении сигнала K1s в выпуск h1 (Ж-331) — `K1S_VKL_H1.md`, `K1S_VKL_H1.csv` в `docs/otchety/gl3v/T4/K1/`.

  python3 -W ignore -m models_v2.gl3v.t4k1u.vkl --write   счёт по рядам → файлы (перезапись иным содержимым — отказ)
  python3 -W ignore -m models_v2.gl3v.t4k1u.vkl --check   только чтение: пересчёт равен файлам; без сигнала — сверка с `STAT/R11_ZNACH.csv`; ничего не пишет

Строки — гибрид h1 против точных HAR-J, XGBoost, LightGBM. (i) с сигналом: гибрид + K1s против модели + K1s; (ii) без сигнала: гибрид против модели.
Окна: full 2017–2025 и 2022–2025 (t⁺ ≥ 01.01.2022, как `stat.r10_oos`; просмотр, не для отбора). Холм: отдельное семейство на окно и вариант, m = 3 (объявлено в шапке).
Числа — только из рядов; сигнал в самостоятельные модели не включается (Ж-325 п. 1), в выпуск не включается (Ж-331)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.t4k1u import calc as C, data as D, spec as S

OUT = reestr.ROOT / "docs/otchety/gl3v/T4/K1"
R11 = reestr.ROOT / "docs/otchety/gl3v/STAT/R11_ZNACH.csv"
NAME = {"HARJ": "HAR-J", "XGB": "XGBoost", "LGBM": "LightGBM"}
WINDOWS = ("full", "2022–2025")
OOS_FROM = pd.Timestamp("2022-01-01")
M_FAMILY = 3
VARIANTS = ("с сигналом", "без сигнала")
H = 1


class Refusal(Exception):
    pass


def add_of(d: dict, signal: bool):
    """Слой, прибавляемый к прогнозу в таблице потерь: сигнал K1s (в уровнях) или ноль. Сравнение «без сигнала» обязано получать ноль."""
    return d["g2"] if signal else 0.0


def table(d: dict, model: str, signal: bool, window: str) -> pd.DataFrame:
    """Таблица потерь пары: a — гибрид (+ слой при signal), b — модель (+ тот же слой при signal); окно — по строкам ключа."""
    key, y, base = d["key"], d["key"]["y"].to_numpy(float), np.exp(d["lb0"])
    add = add_of(d, signal)
    qa, qb = C.loss(y, [base], add), C.loss(y, d["models"][model], add)
    L = C.table(key, qa, qb)
    if window == "2022–2025":
        m = pd.to_datetime(key["tp"]).ge(OOS_FROM).to_numpy()
        L = L[m].reset_index(drop=True)
    elif window != "full":
        raise ValueError(window)
    return L


def holm3(ps) -> np.ndarray:
    """Холм по семейству «окно × вариант»: m = 3 модели (объявлено в шапке); иное число p — отказ."""
    if len(ps) != M_FAMILY:
        raise Refusal(f"семейство Холма из {len(ps)} p вместо {M_FAMILY}")
    return stats.holm(np.asarray(ps, float), M_FAMILY)


def compute(d: dict | None = None) -> dict:
    d = D.load(H, "full") if d is None else d
    rows = []
    for w in WINDOWS:
        for v in VARIANTS:
            part = []
            for m in S.MODELS:
                r = C.stats(table(d, m, v == "с сигналом", w), H)
                part.append(dict(window=w, variant=v, model=NAME[m], m17_hybrid=r["m17_a"], m17_model=r["m17_b"], delta_pct=r["delta"], p_dm=r["p"], T=r["T"], n_rows=r["n_rows"]))
            for x, a in zip(part, holm3([x["p_dm"] for x in part])):
                x["p_holm"] = float(a)
            rows += part
    sig = []                                                                  # справочно: эффект самого сигнала по строкам (без Холма)
    for w in WINDOWS:
        key, y = d["key"], d["key"]["y"].to_numpy(float)
        mask = pd.to_datetime(key["tp"]).ge(OOS_FROM).to_numpy() if w != "full" else np.ones(len(key), bool)
        for lab, fs in [("гибрид", [np.exp(d["lb0"])])] + [(NAME[m], d["models"][m]) for m in S.MODELS]:
            L = C.table(key, C.loss(y, fs, d["g2"]), C.loss(y, fs, 0.0))[mask].reset_index(drop=True)
            r = C.stats(L, H)
            sig.append(dict(window=w, variant="эффект сигнала", model=lab, m17_hybrid=r["m17_a"], m17_model=r["m17_b"], delta_pct=r["delta"], p_dm=r["p"], T=r["T"], n_rows=r["n_rows"], p_holm=np.nan))
    return dict(rows=rows, signal=sig, n_events=d["n_events"], n_sig_rows=d["n_rows"])


# ---------- сверка с R11 ----------

def _num(s: str) -> float:
    return float(str(s).replace(",", ".").replace("−", "-"))


def r11_ref(path=R11) -> dict:
    """Строки R11 по основному («точная») семейству h1: (окно, модель) -> (М17 гибрида, М17 базы, Δ, p)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[(df["h"] == "1") & df["Семейство"].str.startswith("точная")]
    out = {}
    for _, r in df.iterrows():
        mdl = r["База"].split(":")[0]
        if r["Окно"] == "full":
            out[("full", mdl)] = tuple(_num(r[c]) for c in ("М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "p (односторонний)"))
            out[("2022–2025", mdl)] = tuple(_num(r[c]) for c in ("М17 гибрида, 2022–2025", "М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025"))
    return out


def tol(ref: float, kind: str) -> float:
    return {"m17": 6e-5, "delta": 6e-4}.get(kind, max(0.052 * abs(ref), 6e-5))


def reconcile(O: dict, ref: dict | None = None) -> list:
    """Сверка строк «без сигнала» с R11 (те же пары: гибрид h1 против точной модели); возвращает список расхождений (пусто — сошлось)."""
    ref = r11_ref() if ref is None else ref
    bad = []
    for x in O["rows"]:
        if x["variant"] != "без сигнала":
            continue
        r = ref.get((x["window"], x["model"]))
        if r is None:
            bad.append(f"{x['window']} {x['model']}: нет строки в R11")
            continue
        for lab, mine, theirs, kind in (("М17 гибрида", x["m17_hybrid"], r[0], "m17"), ("М17 модели", x["m17_model"], r[1], "m17"), ("Δ", x["delta_pct"], r[2], "delta"), ("p", x["p_dm"], r[3], "p")):
            if abs(mine - theirs) > tol(theirs, kind):
                bad.append(f"{x['window']} {x['model']}: {lab} {mine:.6g} ≠ R11 {theirs:.6g}")
    return bad


# ---------- отчёт ----------

def f(x, n=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}".replace(".", ",")


def e(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.2e}"


def build(O: dict, bad: list) -> dict:
    md = ["# K1S_VKL_H1 — гибрид h1 против самостоятельных моделей: с сигналом K1s и без (лист П4; Ж-331)", "",
          "Таблица для решения владельца о включении сигнала в выпуск. Сигнал в выпуск **не включён**, в самостоятельные модели не включается (Ж-325 п. 1). Статус: **исследовательская, разработка**; числа — из сохранённых рядов (слой K1s поверх выпуска R12, без переобучения), генератор `models_v2/gl3v/t4k1u/vkl.py`.", "",
          "- Строки: гибрид h1 (HGT, цикл 12) против точной версии HAR-J, XGBoost, LightGBM (манифест FIX).",
          "- (i) **с сигналом**: гибрид + K1s против модели + K1s (один и тот же слой g² на обеих сторонах). (ii) **без сигнала**: гибрид против модели, слой равен нулю на обеих сторонах.",
          "- Окна: full 2017–2025; 2022–2025 (t⁺ ≥ 01.01.2022, как в `stat.r10_oos`) — **просмотр, не для отбора**. 2026 закрыт.",
          "- Δ — улучшение М17, % (плюс — гибрид лучше); p — DM (STAT_CARD), одностороннее. М17 — в шкале проекта, потери усредняются по зёрнам модели.",
          f"- **Семейство Холма (умолчание, класс B):** отдельное семейство на окно и на вариант («с сигналом» / «без сигнала»), m = {M_FAMILY} модели. В R11 Холм считается семействами m = 9 (все h и модели), поэтому p Холма здесь меньше, чем в R11; сырые p, Δ и М17 без сигнала с R11 совпадают.",
          f"- Строк слоя K1s на full: {O['n_sig_rows']} (событий {O['n_events']}).", ""]
    md += ["## Сверка с R11 (без сигнала)", "", ("Сошлось: М17 обеих сторон, Δ и сырой p строк «без сигнала» равны строкам `STAT/R11_ZNACH.csv` (h1, семейство «точная», окна full и 2022–2025) в пределах печатной точности R11 (М17 4 знака, Δ 3 знака, p 2 значащих). p Холма отличается объявленным m (3 вместо 9)." if not bad else "**Расхождения с R11:** " + "; ".join(bad)), ""]
    for w in WINDOWS:
        md += [f"## Окно {w}" + (" (просмотр)" if w != "full" else ""), "", "| вариант | модель | М17 гибрида | М17 модели | Δ, % | p DM | p Холма (m = 3) | значимо (p Холма < 0,05) |", "|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            for x in (r for r in O["rows"] if r["window"] == w and r["variant"] == v):
                md.append(f"| {v} | гибрид против {x['model']}{' + K1s' if v == 'с сигналом' else ''} | {f(x['m17_hybrid'], 4)} | {f(x['m17_model'], 4)} | {f(x['delta_pct'])} | {e(x['p_dm'])} | {e(x['p_holm'])} | {'да' if x['p_holm'] < 0.05 else 'нет'} |")
        md.append("")
    md += ["## Справочно: эффект самого сигнала (без Холма)", "", "Δ — улучшение М17 ряда с сигналом против того же ряда без него.", "", "| окно | ряд | М17 с сигналом | М17 без сигнала | Δ, % | p DM |", "|---|---|---|---|---|---|"]
    for x in O["signal"]:
        md.append(f"| {x['window']} | {x['model']} | {f(x['m17_hybrid'], 4)} | {f(x['m17_model'], 4)} | {f(x['delta_pct'])} | {e(x['p_dm'])} |")
    md += ["", "Решение о включении сигнала — владельца (класс A). Окно 2022–2025 в отбор не входит.", ""]
    df = pd.DataFrame(O["rows"] + O["signal"])
    return {"K1S_VKL_H1.md": "\n".join(md) + "\n", "K1S_VKL_H1.csv": df.to_csv(index=False, float_format="%.10g")}


def write(out=OUT) -> dict:
    O = compute()
    bad = reconcile(O)
    if bad:
        raise Refusal("без сигнала не сошлось с R11: " + "; ".join(bad))
    files = build(O, bad)
    for n, t in files.items():
        p = out / n
        if p.exists() and p.read_text(encoding="utf-8") != t:
            raise Refusal(f"{n}: перезапись иным содержимым запрещена")
        p.write_text(t, encoding="utf-8")
    return O


def check(out=OUT) -> list:
    O = compute()
    bad = reconcile(O)
    res = [f"сверка с R11: {b}" for b in bad]
    for n, t in build(O, bad).items():
        p = out / n
        if not p.exists() or p.read_text(encoding="utf-8") != t:
            res.append(f"{n}: расходится с пересчётом")
    return res


def main(a: list):
    if len(a) != 1 or a[0] not in ("--write", "--check"):
        raise SystemExit("нужен ровно один из --write, --check; иное — отказ без записи")
    if a[0] == "--write":
        O = write()
        print("записано, строк", len(O["rows"]))
        return
    bad = check()
    print("РАСХОДИТСЯ: " + "; ".join(bad) if bad else "сверка ок")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])

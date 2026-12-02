"""П4-K1U: таблица для решения владельца о включении сигнала K1s в выпуск h1 (Ж-331) — `K1S_VKL_H1.md`, `K1S_VKL_H1.csv` в `docs/otchety/gl3v/T4/K1/`.

  python3 -W ignore -m models_v2.gl3v.t4k1u.vkl --write   счёт по рядам → файлы (перезапись иным содержимым — отказ)
  python3 -W ignore -m models_v2.gl3v.t4k1u.vkl --check   только чтение: пересчёт равен файлам; без сигнала — сверка с `STAT/R11_ZNACH.csv`; ничего не пишет

Строки — гибрид h1 против точных HAR-J, XGBoost, LightGBM. (i) с сигналом: гибрид + K1s против модели + K1s; (ii) без сигнала: гибрид против модели.
Окна: full 2017–2025 и 2022–2025 (t⁺ ≥ 01.01.2022, как `stat.r10_oos`; просмотр, не для отбора). Холм (Ж-332): основная версия m = 9, как в выпуске (3 горизонта × 3 модели): без сигнала — все 9 пар из рядов; с сигналом — 3 пары h1 с сигналом + 6 пар h5, h22 без сигнала (слой K1s там не применяется, ряда с K1s на full нет; это те же 6 пар, что в выпуске), пары без ряда перечислены; справочно — версия m = 3 (отдельное семейство из 3 моделей h1).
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
M_FAMILY = 3                                        # справочная версия: поправка на 3 сравнения (h1)
M_MAIN = 9                                          # основная версия, как в выпуске (R11, семейство «точная»): 3 горизонта × 3 модели
VARIANTS = ("с сигналом", "без сигнала")
H = 1
H_OTHER = (5, 22)                                   # остальные горизонты семейства m = 9: ряда с K1s на full нет (число строк слоя и порог — `K1_POTOLOK.csv`, `spec.MIN_ROWS`)
POTOLOK = OUT / "K1_POTOLOK.csv"
EXT_NO_K1S = ("GJR-GARCH", "LSTM", "GRU")           # отдельное справочное семейство R11: ряда с K1s нет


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


def holm9(ps) -> np.ndarray:
    """Холм основной версии: семейство m = 9 (как в выпуске); иное число p — отказ."""
    if len(ps) != M_MAIN:
        raise Refusal(f"семейство Холма из {len(ps)} p вместо {M_MAIN}")
    return stats.holm(np.asarray(ps, float), M_MAIN)


def compute(d: dict | None = None, d_other: dict | None = None) -> dict:
    """rows — h1 (с сигналом и без): p_holm — справочно m = 3 (`m_ref`); p_holm_m9 — основная колонка, m = 9 (`m_main`): без сигнала — 9 пар выпуска; с сигналом — 3 пары h1 + 6 пар h5, h22 без сигнала.
    other — те же модели на h5, h22 без сигнала (недостающие 6 пар семейства m = 9)."""
    d = D.load(H, "full") if d is None else d
    rows = []
    for w in WINDOWS:
        for v in VARIANTS:
            part = []
            for m in S.MODELS:
                r = C.stats(table(d, m, v == "с сигналом", w), H)
                part.append(dict(window=w, variant=v, h=H, model=NAME[m], m17_hybrid=r["m17_a"], m17_model=r["m17_b"], delta_pct=r["delta"], p_dm=r["p"], T=r["T"], n_rows=r["n_rows"]))
            for x, a in zip(part, holm3([x["p_dm"] for x in part])):
                x["p_holm"] = float(a)
            rows += part
    other = []
    for h in H_OTHER:
        dh = (d_other or {}).get(h) or D.load(h, "full")
        for w in WINDOWS:
            for m in S.MODELS:
                r = C.stats(table(dh, m, False, w), h)
                other.append(dict(window=w, variant="без сигнала", h=h, model=NAME[m], m17_hybrid=r["m17_a"], m17_model=r["m17_b"], delta_pct=r["delta"], p_dm=r["p"], T=r["T"], n_rows=r["n_rows"], p_holm=np.nan))
    for w in WINDOWS:
        fam = [x for x in rows + other if x["variant"] == "без сигнала" and x["window"] == w]
        for x, a in zip(fam, holm9([x["p_dm"] for x in fam])):
            x["p_holm_m9"] = float(a)
        sig_w, oth_w = [x for x in rows if x["variant"] == "с сигналом" and x["window"] == w], [x for x in other if x["window"] == w]   # с сигналом: 3 пары h1 + 6 пар h5, h22 без сигнала (слой там не применяется)
        for x, a in zip(sig_w, holm9([x["p_dm"] for x in sig_w + oth_w])[:len(sig_w)]):
            x["p_holm_m9"] = float(a)
    for x in rows:
        x["m_main"], x["m_ref"] = M_MAIN, M_FAMILY
    sig = []                                                                  # справочно: эффект самого сигнала по строкам (без Холма)
    for w in WINDOWS:
        key, y = d["key"], d["key"]["y"].to_numpy(float)
        mask = pd.to_datetime(key["tp"]).ge(OOS_FROM).to_numpy() if w != "full" else np.ones(len(key), bool)
        for lab, fs in [("гибрид", [np.exp(d["lb0"])])] + [(NAME[m], d["models"][m]) for m in S.MODELS]:
            L = C.table(key, C.loss(y, fs, d["g2"]), C.loss(y, fs, 0.0))[mask].reset_index(drop=True)
            r = C.stats(L, H)
            sig.append(dict(window=w, variant="эффект сигнала", model=lab, m17_hybrid=r["m17_a"], m17_model=r["m17_b"], delta_pct=r["delta"], p_dm=r["p"], T=r["T"], n_rows=r["n_rows"], p_holm=np.nan))
    for x in other:
        x["m_main"] = M_MAIN
    return dict(rows=rows, other=other, signal=sig, n_events=d["n_events"], n_sig_rows=d["n_rows"])


# ---------- сверка с R11 ----------

def _num(s: str) -> float:
    return float(str(s).replace(",", ".").replace("−", "-"))


def r11_ref(path=R11) -> dict:
    """Строки R11 по основному («точная») семейству, m = 9: (h, окно, модель) -> (М17 гибрида, М17 базы, Δ, p, p Холма)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df["Семейство"].str.startswith("точная")]
    out = {}
    for _, r in df.iterrows():
        mdl = r["База"].split(":")[0]
        h = int(r["h"])
        if r["Окно"] == "full":
            out[(h, "full", mdl)] = tuple(_num(r[c]) for c in ("М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "p (односторонний)", "p Холма"))
            out[(h, "2022–2025", mdl)] = tuple(_num(r[c]) for c in ("М17 гибрида, 2022–2025", "М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025", "p Холма, 2022–2025"))
    return out


def tol(ref: float, kind: str) -> float:
    return {"m17": 6e-5, "delta": 6e-4}.get(kind, max(0.052 * abs(ref), 6e-5))


def reconcile(O: dict, ref: dict | None = None) -> list:
    """Сверка строк «без сигнала» с R11 (те же пары: гибрид h1 против точной модели); возвращает список расхождений (пусто — сошлось)."""
    ref = r11_ref() if ref is None else ref
    bad = []
    for x in O["rows"] + O["other"]:
        if x["variant"] != "без сигнала":
            continue
        r = ref.get((x["h"], x["window"], x["model"]))
        if r is None:
            bad.append(f"h{x['h']} {x['window']} {x['model']}: нет строки в R11")
            continue
        for lab, mine, theirs, kind in (("М17 гибрида", x["m17_hybrid"], r[0], "m17"), ("М17 модели", x["m17_model"], r[1], "m17"), ("Δ", x["delta_pct"], r[2], "delta"), ("p", x["p_dm"], r[3], "p"),
                                        ("p Холма (m = 9)", x["p_holm_m9"], r[4], "p")):
            if abs(mine - theirs) > tol(theirs, kind):
                bad.append(f"h{x['h']} {x['window']} {x['model']}: {lab} {mine:.6g} ≠ R11 {theirs:.6g}")
    return bad


# ---------- отчёт ----------

def f(x, n=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}".replace(".", ",")


def layer_rows(h: int, path=POTOLOK) -> int:
    """Число строк слоя K1s на dev для h (h5, h22) — из `K1_POTOLOK.csv`; у всех баз одно и то же, иначе отказ."""
    df = pd.read_csv(path)
    got = set(df[(df["table"] == "potolok") & (df["h"] == h) & (df["window"] == "dev") & (df["variant"] == "K1s")]["n_rows"].astype(int))
    if len(got) != 1:
        raise Refusal(f"K1_POTOLOK.csv: число строк K1s dev h{h}: {sorted(got)} вместо одного значения")
    return got.pop()


def e(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.2e}"


def build(O: dict, bad: list) -> dict:
    md = ["# K1S_VKL_H1 — гибрид h1 против самостоятельных моделей: с сигналом K1s и без (лист П4; Ж-331)", "",
          "Таблица для решения владельца о включении сигнала в выпуск. Сигнал в выпуск **не включён**, в самостоятельные модели не включается (Ж-325 п. 1). Статус: **исследовательская, разработка**; числа — из сохранённых рядов (слой K1s поверх выпуска R12, без переобучения), генератор `models_v2/gl3v/t4k1u/vkl.py`.", "",
          "- Строки: гибрид h1 (HGT, цикл 12) против точной версии HAR-J, XGBoost, LightGBM (манифест FIX).",
          "- (i) **с сигналом**: гибрид + K1s против модели + K1s (один и тот же слой g² на обеих сторонах). (ii) **без сигнала**: гибрид против модели, слой равен нулю на обеих сторонах.",
          "- Окна: full 2017–2025; 2022–2025 (t⁺ ≥ 01.01.2022, как в `stat.r10_oos`) — **просмотр, не для отбора**. 2026 закрыт.",
          "- Δ — улучшение М17, % (плюс — гибрид лучше); p — DM (STAT_CARD), одностороннее. М17 — в шкале проекта, потери усредняются по зёрнам модели.",
          f"- **Основная версия Холма (Ж-332, как в выпуске): m = {M_MAIN}** — семейство «точная», основное, отдельно на окно: гибрид против HAR-J, XGBoost, LightGBM на h1, h5, h22. Без сигнала все 9 пар считаются из рядов, p Холма равны `STAT/R11_ZNACH.csv`.",
          f"- **С сигналом m = {M_MAIN} «как в выпуске»:** семейство из {M_MAIN} p на окно — 3 пары h1 с сигналом (гибрид + K1s против модели + K1s) и 6 пар h5, h22 без сигнала: слой K1s там не применяется (ряда с K1s на full нет), эти 6 пар те же, что в выпуске; p для них не придумывались, берутся из рядов. Подпись «{M_MAIN}: 3 пары h1 с сигналом + 6 пар h5, h22 без сигнала».",
          f"- **Справочная версия:** «поправка на {M_FAMILY} сравнения (справочно)» — отдельное семейство из {M_FAMILY} моделей h1 на окно и вариант (как в листе П4 до Ж-332), рядом с основной.",
          f"- Строк слоя K1s на full: {O['n_sig_rows']} (событий {O['n_events']}).", ""]
    md += ["## Сверка с R11 (без сигнала)", "", ("Сошлось: М17 обеих сторон, Δ, сырой p и p Холма (m = 9) всех 9 пар «без сигнала» (h1, h5, h22) равны строкам `STAT/R11_ZNACH.csv` (семейство «точная», окна full и 2022–2025) в пределах печатной точности R11 (М17 4 знака, Δ 3 знака, p 2 значащих)." if not bad else "**Расхождения с R11:** " + "; ".join(bad)), ""]
    for w in WINDOWS:
        md += [f"## Окно {w}" + (" (просмотр)" if w != "full" else ""), "", "| вариант | модель | М17 гибрида | М17 модели | Δ, % | p DM | p Холма (основная) | m основной | значимо (p Холма < 0,05) | p Холма, поправка на 3 сравнения (справочно) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            for x in (r for r in O["rows"] if r["window"] == w and r["variant"] == v):
                main = x["p_holm_m9"]
                mlab = f"{x['m_main']}" if v == "без сигнала" else f"{x['m_main']} (3 пары h1 с сигналом + 6 пар h5, h22 без сигнала)"
                md.append(f"| {v} | гибрид против {x['model']}{' + K1s' if v == 'с сигналом' else ''} | {f(x['m17_hybrid'], 4)} | {f(x['m17_model'], 4)} | {f(x['delta_pct'])} | {e(x['p_dm'])} | {e(main)} | {mlab} | {'да' if main < 0.05 else 'нет'} | {e(x['p_holm'])} |")
        md += ["", f"Семейство m = {M_MAIN} без сигнала, остальные 6 пар (h5, h22; сырые p и Холм m = 9):", "", "| h | модель | Δ, % | p DM | p Холма (m = 9) |", "|---|---|---|---|---|"]
        for x in (r for r in O["other"] if r["window"] == w):
            md.append(f"| {x['h']} | {x['model']} | {f(x['delta_pct'])} | {e(x['p_dm'])} | {e(x['p_holm_m9'])} |")
        md.append("")
    md += ["## Пары без ряда с сигналом (не считались, p не придумывались)", "", "| пара | причина |", "|---|---|"]
    for h in H_OTHER:
        n = layer_rows(h)
        why = f"dev: {n} строк слоя < {S.MIN_ROWS} (порог не менялся, Ж-328), full не считался; справочно — `K1_POTOLOK.csv`" if h == 5 else f"строк слоя {n} при строгом PIT"
        md += [f"| h{h}: гибрид + K1s против {NAME[m]} + K1s | {why} |" for m in S.MODELS]
    md += [f"| h1, h5, h22: гибрид + K1s против {x} + K1s | отдельное справочное семейство R11, ряда с K1s нет |" for x in EXT_NO_K1S]
    md.append("")
    md += ["## Справочно: эффект самого сигнала (без Холма)", "", "Δ — улучшение М17 ряда с сигналом против того же ряда без него.", "", "| окно | ряд | М17 с сигналом | М17 без сигнала | Δ, % | p DM |", "|---|---|---|---|---|---|"]
    for x in O["signal"]:
        md.append(f"| {x['window']} | {x['model']} | {f(x['m17_hybrid'], 4)} | {f(x['m17_model'], 4)} | {f(x['delta_pct'])} | {e(x['p_dm'])} |")
    md += ["", "Решение о включении сигнала — владельца (класс A). Окно 2022–2025 в отбор не входит.", ""]
    df = pd.DataFrame(O["rows"] + O["other"] + O["signal"])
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

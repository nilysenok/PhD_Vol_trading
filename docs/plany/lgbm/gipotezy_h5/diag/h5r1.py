"""В11-H5R1: диагностика одной командой. `--all` пишет таблицы diag/*.csv; `--check-base|--check-guard|--check-reads|--check-tables|--check-cards` — гейты.

Только строки t⁺ ≤ 2021-12-31 (dev) и ряды теста 2019 отдельного прогона (цель ≤ 2020-02-10); full, `_add_`, ворота не читаются. Обучений нет.
Знак эффекта: плюс — кандидат лучше базы (QLIKE ниже); эффект % = (1 − М17 канд / М17 база) · 100.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5hyp as Y  # noqa: E402
import h5lib as K  # noqa: E402
import h5tab as T  # noqa: E402

OUT = Path(__file__).resolve().parent
LAST19 = pd.Timestamp("2019-12-30")


def eff(a: float, b: float) -> float:
    return 100.0 * (1.0 - a / b)


def year_m17(L: pd.DataFrame) -> pd.Series:
    return L.assign(y=L["date"].dt.year).groupby(["y", "ticker"])["L"].mean().groupby(level=0).mean()


def load() -> dict:
    P = K.panel()
    test, past, cs = K.t19_frames()
    return {"P": P, "S": K.sessions(P), "dev": K.dev_frames(P), "test": test, "past": past, "c_frozen": cs, "expq": K.exp_quarter()}


def base(D: dict) -> dict:
    Ld, Lt = K.losses(D["dev"]), K.losses(D["test"])
    tail = (Lt["tp"] > LAST19).to_numpy()
    return {"Ld": Ld, "Lt": Lt, "m17_dev": K.m17(Ld), "m17_t19": K.m17(Lt), "tail": tail, "c_tail": K.contrib(Lt, tail), "c_head": K.contrib(Lt, ~tail), "test_frames": D["test"]}


def masker(D: dict, typ: str):
    """Функция кадр → маска строк типа (известно на d). ny — t⁺ в первых 5 сессиях года; ny_m<m> — плацебо: первые 5 сессий месяца m;
    expq — t⁺ = квартальная экспирация (дата из файла экспираций, план с 2014); expq<±k> — плацебо: сессия на k раньше/позже экспирации."""
    S = D["S"]
    if typ == "ny":
        return lambda f: K.ny_rank(f["date"], S) > 0
    if typ.startswith("ny_m"):
        return lambda f: K.ny_rank(f["date"], S, int(typ[4:])) > 0
    ex = pd.DatetimeIndex(sorted(D["expq"]))
    k = 0 if typ == "expq" else int(typ[4:])
    days = pd.DatetimeIndex(S[np.clip(S.searchsorted(ex) + k, 0, len(S) - 1)])
    return lambda f: pd.DatetimeIndex(f["tp"]).isin(days)


def _score(B: dict, Ld: pd.DataFrame) -> dict:
    yb, yc = year_m17(B["Ld"]), year_m17(Ld)
    ey = {int(y): eff(yc[y], yb[y]) for y in yb.index}
    r19b, r19c = B["Ld"][B["Ld"]["date"].dt.year == 2019], Ld[Ld["date"].dt.year == 2019]
    return {"М17 dev": K.m17(Ld), "эффект dev, %": eff(K.m17(Ld), B["m17_dev"]), "лет ≥ 0 из 5": int(sum(v >= -1e-12 for v in ey.values())),
            "лет с эффектом ≠ 0": int(sum(abs(v) > 1e-12 for v in ey.values())), **{f"год {y}, %": v for y, v in ey.items()},
            "строки d 2019 (dev), %": eff(K.m17(r19c), K.m17(r19b))}


def hyp_rows(D: dict, B: dict, typ: str, kind: str) -> dict:
    """Поправка типа typ вариантом kind на dev (PIT по самому ряду) и на тесте 2019 в замороженном протоколе (пул 2017–2018, t⁺ ≤ 2018-12-31)."""
    mk = masker(D, typ)
    devG = [Y.apply_type(f, mk(f), f, mk(f), kind)[0] for f in D["dev"]]
    Ld = K.losses(devG, "G")
    out = {"тип": typ, "вариант": kind, "строк dev меняет": int(mk(Ld).sum())} | _score(B, Ld)
    tG, cs = [], []
    for f, p in zip(D["test"], D["past"]):
        closed = (p["tp"] <= K.D_STAR).to_numpy()
        g, c = Y.apply_type(f, mk(f), p, mk(p) & closed, kind, pall=closed)
        tG.append(g)
        cs += list(c.values())
    Lt = K.losses(tG, "G")
    return out | {"строк теста меняет": int(mk(Lt).sum()), "тест 2019 заморожен": K.m17(Lt), "тест: вклад хвоста": K.contrib(Lt, (Lt["tp"] > LAST19).to_numpy()),
                  "тест: множитель (ср.)": float(np.mean(cs)) if cs else 1.0}


def cal_rows(D: dict, B: dict, perm=None) -> dict:
    Ld = K.losses([Y.apply_cal(f, D["expq"], perm) for f in D["dev"]], "G")
    out = {"тип": "cal" + ("" if perm is None else " (перестановка категорий)"), "вариант": "H22-9 на h5", "строк dev меняет": int(len(Ld))} | _score(B, Ld)
    Lt = K.losses([Y.apply_cal(f, D["expq"], perm, pool=p, d_fix=K.D_STAR) for f, p in zip(D["test"], D["past"])], "G")
    return out | {"строк теста меняет": int(len(Lt)), "тест 2019 заморожен": K.m17(Lt), "тест: вклад хвоста": K.contrib(Lt, (Lt["tp"] > LAST19).to_numpy())}


def skan(D: dict, B: dict) -> pd.DataFrame:
    """Оракул (не PIT, просмотр): постоянный множитель c у строк стыка ny на dev (все 4 стыка) и на тесте 2019."""
    mk = masker(D, "ny")
    rows = []
    for c in (0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 1.6, 1.75, 2.0, 3.0, 4.0):
        Ld = K.losses([f.assign(G=np.where(mk(f), f["F"] * c, f["F"])) for f in D["dev"]], "G")
        Lt = K.losses([f.assign(G=np.where(mk(f), f["F"] * c, f["F"])) for f in D["test"]], "G")
        rows.append({"множитель стыка c": c, "строк dev": int(mk(Ld).sum())} | _score(B, Ld) | {"тест 2019 заморожен": K.m17(Lt)})
    return pd.DataFrame(rows)


def p_control(H: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    """p контроля = (1 + число плацебо с эффектом dev ≥ эффекта гипотезы) / (1 + число плацебо); плацебо — тот же вариант на границах месяцев 2…12 (ny),
    на сессиях ±1, +2 от экспирации (expq), перестановка категорий (cal)."""
    ps, best = [], []
    for _, r in H.iterrows():
        if r["тип"] == "ny":
            pl = C[C["тип"].str.startswith("ny_m") & (C["вариант"] == r["вариант"])]
        elif r["тип"] == "expq":
            pl = C[C["тип"].str.startswith("expq") & (C["вариант"] == r["вариант"])]
        else:
            pl = C[C["тип"].str.startswith("cal")]
        e = pl["эффект dev, %"].to_numpy()
        ps.append((1 + int((e >= r["эффект dev, %"]).sum())) / (1 + len(e)))
        best.append(float(e.max()))
    return H.assign(**{"контроль: лучшее плацебо, %": best, "p контроля": ps})


def run_all() -> dict:
    D = load()
    B = base(D)
    print(f"М17 dev GF175 {B['m17_dev']:.6f} (ref {K.REF_DEV:.10f}); тест 2019 заморожен {B['m17_t19']:.6f}; вклад хвоста {B['c_tail']:.4f}; голова {B['c_head']:.4f}; "
          f"КЛ1 заморожен {[round(c, 4) for c in D['c_frozen']]}")
    T.styki(D, B).to_csv(OUT / "STYKI.csv", index=False, float_format="%.6g")
    t, ty = T.tipy(D, B)
    t.to_csv(OUT / "TIPY.csv", index=False, float_format="%.6g")
    ty.to_csv(OUT / "TIPY_GODY.csv", index=False, float_format="%.6g")
    T.proxy(D).to_csv(OUT / "PROXY_RV.csv", index=False, float_format="%.6g")
    T.pechat(B).to_csv(OUT / "PECHAT.csv", index=False, float_format="%.6g")
    piv, e_piv, tk, o = T.hvost(B)
    piv.to_csv(OUT / "HVOST_2020_POTERI.csv", float_format="%.4g")
    e_piv.to_csv(OUT / "HVOST_2020_LNRF.csv", float_format="%.4g")
    tk.to_csv(OUT / "HVOST_2020_BUMAGI.csv", float_format="%.6g")
    o.to_csv(OUT / "ORAKUL.csv", header=["значение"], float_format="%.6g")
    skan(D, B).to_csv(OUT / "ORAKUL_MNOZH_STYKA.csv", index=False, float_format="%.6g")
    H = pd.DataFrame([hyp_rows(D, B, "ny", k) for k in Y.KINDS] + [hyp_rows(D, B, "expq", k) for k in Y.KINDS[3:]] + [cal_rows(D, B)])
    C = [hyp_rows(D, B, f"ny_m{m}", k) for k in Y.KINDS for m in range(2, 13)] + [hyp_rows(D, B, t_, k) for t_ in ("expq-1", "expq+1", "expq+2") for k in Y.KINDS[3:]]
    C = pd.DataFrame(C + [cal_rows(D, B, np.random.default_rng(0).permutation(8))])
    C.to_csv(OUT / "KONTROL.csv", index=False, float_format="%.6g")
    p_control(H, C).to_csv(OUT / "H5_GIPOTEZY.csv", index=False, float_format="%.6g")
    pd.DataFrame({"path": sorted(set(K.READS))}).to_csv(OUT / "READS.csv", index=False)
    return B


ALLOWED = (str(K.FEATURES_DISS), str(K.PRINT), str(K.EXPS)) + tuple(str(K.DEV).format(s=s) for s in K.SEEDS) + tuple(str(K.T19).format(s=s) for s in K.SEEDS)
BAD = re.compile(r"_add_|\.full\.|_full|/vorota/|ITOG_YEARS|ITOG_SUMMARY|/srav/|fwd|OTL|PROTOKOL_OTLOZH")
CARD_NEED = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей", "## Критерий успеха", "## Критерий остановки",
             "## Число обучений", "## Проверки утечек", "## Пометка о full")


def check(a: str) -> int:
    if a == "--check-base":
        B = base(load())
        ok = abs(B["m17_dev"] - K.REF_DEV) <= 1e-9 and abs(B["m17_t19"] - K.REF_T19) <= 1e-6 and abs(B["c_tail"] - 0.0592) < 5e-5
        print(f"М17 dev GF175 {B['m17_dev']:.6f} (ref {K.REF_DEV:.10f}, |Δ| {abs(B['m17_dev'] - K.REF_DEV):.1e}); тест 2019 заморожен {B['m17_t19']:.6f} "
              f"(|Δ| к T19.csv {abs(B['m17_t19'] - K.REF_T19):.1e}); вклад хвоста {B['c_tail']:.4f}: {'ok' if ok else 'РАСХОЖДЕНИЕ'}")
        return 0 if ok else 1
    if a == "--check-guard":
        dev = K.dev_frames(K.panel())
        mx = max(f["tp"].max() for f in dev)
        try:
            K.guard(dev[0].head(1).assign(tp=pd.Timestamp("2022-01-03")))
            caught = False
        except K.Leak:
            caught = True
        print(f"отказ на строке t⁺ > 2021-12-31: {'ok' if caught else 'НЕТ'}; max t⁺ dev {mx.date()} ≤ 2021-12-31: {'ok' if mx <= K.CUT else 'НЕТ'}")
        return 0 if caught and mx <= K.CUT else 1
    if a == "--check-reads":
        r = pd.read_csv(OUT / "READS.csv")["path"].tolist()
        bad = [p for p in r if p not in ALLOWED or BAD.search(p)]
        print(f"чтений {len(r)}, все в списке разрешённых: {'ok' if not bad else bad}; _add_, full, vorota, ITOG_YEARS, srav — {sum(bool(BAD.search(p)) for p in r)}")
        return 0 if not bad else 1
    if a == "--check-tables":
        s, t, ty = pd.read_csv(OUT / "STYKI.csv"), pd.read_csv(OUT / "TIPY.csv"), pd.read_csv(OUT / "TIPY_GODY.csv")
        nd = int((s["ряд"] == "dev").sum())
        ok = nd == 4 and len(s) == 5 and len(t) >= 6 and sorted(ty["год t⁺"].unique()) == list(range(2017, 2022))
        print(f"STYKI: {nd} стыка dev + тест 2019 {len(s) - nd}; TIPY: категорий {len(t)}, по годам 2017–2021: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-cards":
        cards = sorted(OUT.parent.glob("H5-*.md"))
        miss = [(c.name, n) for c in cards for n in CARD_NEED if n not in c.read_text()]
        g = pd.read_csv(OUT / "H5_GIPOTEZY.csv")
        nums = {f"{v:+.2f}".replace(".", ",").replace("-", "−") for v in g["эффект dev, %"]} | {f"{v:.4f}".replace(".", ",") for v in g["тест 2019 заморожен"]}
        lack = [c.name for c in cards if not any(n in c.read_text() for n in nums)]
        ok = len(cards) >= 3 and not miss and not lack
        print(f"карточек {len(cards)} ≥ 3; у каждой 9 разделов: {'ok' if not miss else miss}; числа ожидания карточек найдены в diag/H5_GIPOTEZY.csv: {'ok' if not lack else lack}")
        return 0 if ok else 1
    print("использование: --all | --check-base | --check-guard | --check-reads | --check-tables | --check-cards", file=sys.stderr)
    return 2


def main(argv: list) -> int:
    a = argv[0] if argv else "--all"
    if a == "--all":
        run_all()
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

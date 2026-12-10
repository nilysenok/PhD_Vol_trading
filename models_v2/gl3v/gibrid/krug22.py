"""Круг 22 (К25, Z49): огибающая по HAR-J (Ох-ш — при общерыночной широте хвоста, Ох-н — при насыщении деревьев; `pravila_oh`) и Рс-ш (расхождение компонент при общерыночном хвосте s²; `pravila_rssh`) поверх Г21 (Г19д + Ог-ш, круг 21).
Каждый слой — отдельно поверх Г21; справочно — огибающая по HAR-J и исходный Рс без условия; принятие по правилу К25 (У-15, не смягчено) → Г22 (ничего не принято — Г22 = Г21); при принятом слое — кандидаты Г22р (Г22 + Др, `pravila_dr2`) и С22р (цепочка С).

`python3 -m models_v2.gl3v.gibrid.krug22` — считает и пишет `docs/plany/gibrid/krug_22/*.csv`, `POPYTKI_k22.csv`, `OTKRYTIYA_k22.csv` и ряды в `data/regen/gl3v_gibrid/krug_22/` (× full, T2019, Y2026, пул 2026 × три горизонта).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г19д — с рядами круга 19 `ab/vtoroj`, Г21 — с рядами круга 21 (до 1e-9), Г7д — с кругом 13, порог широты 0 = слои без условия побитно, утечка на настоящих рядах (10.05.2019, 24.02.2022, 15.05.2025); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел из записанных таблиц. Выбранные чтения — `GATES_Z49.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, krug1 as K1, krug7_g7 as G7, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug19_ab as K19, krug20_a as K20, krug21 as K21, krug22_blok as B, krug22_tabl as T
from . import pravila_dr as DR, pravila_kr as PK, pravila_lp as LP, pravila_og as OG, pravila_oh as OH, pravila_rs as PS, pravila_rssh as RS, pravila_shir as SH, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, T.OUT_D
K21_D = puti.REPO / "data/regen/gl3v_gibrid/krug_21"
TOL, PERIODY_ZADACH = 1e-9, G.PERIODY_ZADACH
DATY_UTECHKI = {"2019-05-10": ("2017-01-03", "2019-12-31"), "2022-02-24": ("2020-01-02", "2023-03-31"), "2025-05-15": ("2023-01-02", "2025-12-30")}
USLOVIYA_OH = (("ohsh", ("sh",)), ("ohn", ("n",)), ("oh", ()))


def osnova(h: int, df: pd.DataFrame, cols, ktx: dict) -> dict:
    """Основа Г21 одного горизонта на ленте `df`: `a` — Г7д, `b` — Г19д (Дс шести проходов), Э и Э⁰ после Ог-ш (на h1 слой Ог пуст), `args` (дата, tp, rv, бумага), s² строк."""
    a, b = (A.baza17(df, cols, ktx, s, {}) for s in "ab")
    c, d = b["c"], b["d"]
    tid, date, tp, rv = c["a"]
    E, E0, lnS = b["E"], b["E0"], PK.ln_s(d, cols, h)
    if lnS is not None:
        L = SH.primenit_og(OG.sloj_og(date, tp, rv, tid, E, E0, lnS), date, tp, tid, E, E0, ("sh",))
        E, E0 = L["E"], L["E0"]
    return dict(a=a, b=b, c=c, d=d, E=E, E0=E0, args=(date, tp, rv, tid), s2=PS.s2_ryada(d), h=h)


def ishodnyj_rs(ob: dict, E, E0, prinud=None) -> dict:
    """Исходный Рс (`PS.sloj_rs`) на входе (E, E0); `prinud` (только проверка утечки) — γ принудительно равна этому числу на всех датах."""
    date, tp, rv, tid = ob["args"]
    g = None if prinud is None else np.full(len(np.unique(date)), float(prinud))
    return PS.sloj_rs(date, tp, rv, tid, E, E0, ob["s2"], 0, g)


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, prinud=None) -> dict:
    """Варианты одного горизонта на строках `df` (бумага, дата): `G7d`, `G19d`, `G21`, слои `G22_ohsh`, `G22_ohn`, `G22_rssh`, контроли `*_k`, справочные `G22_oh`, `G22_rs`; составляющие (`oh_*`, `ohsh_dln`, `ohn_dln`, `rs_*`, `rssh_gamma`)."""
    ob = osnova(h, df, cols, ktx)
    date, tp, rv, tid = ob["args"]
    c, d, E, E0 = ob["c"], ob["d"], ob["E"], ob["E0"]
    cep = lambda L: G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    F, ex = {"G7d": ob["a"]["f"], "G19d": ob["b"]["f"], "G21": cep(dict(E=E, E0=E0))}, {}
    lnH, fl, fx = OH.ln_h(d, h), d["f_lgbm"].to_numpy(float), d["f_xgb"].to_numpy(float)
    for l, us in USLOVIYA_OH:
        L = OH.sloj_oh(date, tp, rv, tid, E, E0, lnH, fl, fx, us)
        F[f"G22_{l}"], ex[f"{l}_dln"] = cep(L), L["dln"]
        if l == "oh":
            ex |= dict(oh_x=L["x"], oh_tau=L["tau"], oh_srab=L["srab_og"].astype(float), oh_shx=L["shirina"], oh_nas=L["nas"].astype(float), oh_plgbm=L["p_lgbm"], oh_pxgb=L["p_xgb"])
        else:
            F[f"G22_{l}_k"] = cep(OH.sloj_oh(date, tp, rv, tid, E, E0, lnH, fl, fx, us, OG.SDVIG_KONTROL))
    R0 = ishodnyj_rs(ob, E, E0, prinud)
    L, Lk = (RS.sloj_rssh(date, tp, rv, tid, E, E0, ob["s2"], R0["gamma"], s) for s in (0, RS.SDVIG_KONTROL))
    F |= {"G22_rs": cep(R0), "G22_rssh": cep(L), "G22_rssh_k": cep(Lk)}
    ex |= dict(rs_s2=ob["s2"], rs_gamma=R0["gamma_row"], rs_u=R0["u"], rs_flag=L["srab_s2"].astype(float), rs_shs=L["shirina_row"], rs_tau=L["tau"], rssh_gamma=L["gamma_row"])
    return dict(F=F, ekstra=ex, cols=list(cols), d=d)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период) — все варианты части 1 на ленте периода."""
    h, per = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, K21.kontekst21())
    return dict(P=G.panel(r), cols=r["cols"])


# ---- сборка и кандидаты Р и С (часть 2: только при принятом слое) --------------------------------------------------------------------------------------
def cepochki_sostava(h: int, ob: dict, ktx: dict, sostav: tuple, ctab=None, nab=None, prinud=None) -> dict:
    """Г22 состава `sostav` (из `ohsh`, `ohn`, `rssh`) поверх Г21 `ob`: `K` — Ох (оба условия — объединением) и Рс-ш в Э и Э⁰ после Ог-ш; `Kr` = K + Др расширенного набора (c слоя ДК h5 цепочки состава по месяцам, `ctab`);
    `Sr` — цепочка С круга 15 (`krug16_a.SOSTAV_S`) на той же основе с Др до Лп (Рс-ш в составе — на h22 вместо Рс, второго Рс нет). Пустой состав: K = Г21, Kr = Г21р, Sr = С21р."""
    date, tp, rv, tid = ob["args"]
    c, d, E, E0 = ob["c"], ob["d"], ob["E"], ob["E0"]
    us = tuple(u for u, l in (("sh", "ohsh"), ("n", "ohn")) if l in sostav)
    if us:
        L = OH.sloj_oh(date, tp, rv, tid, E, E0, OH.ln_h(d, h), d["f_lgbm"].to_numpy(float), d["f_xgb"].to_numpy(float), us)
        E, E0 = L["E"], L["E0"]
    if "rssh" in sostav:
        L = RS.sloj_rssh(date, tp, rv, tid, E, E0, ob["s2"], ishodnyj_rs(ob, E, E0, prinud)["gamma"])
        E, E0 = L["E"], L["E0"]
    f, e = G7.cepochka7(E, E0, c, 1, 1)
    ctab = DR.c_po_mesyacam(d["date"], e["dk_c"]) if ctab is None else ctab
    nab = K19.nabory(ktx)["r"] if nab is None else nab
    term = DR.slagaemoe(d, nab, ktx["close"], DR.c_stroki(d["date"], ctab))["term"]
    sl = tuple(s for s in G.SOSTAV_S[h] if s != "Lp" and not (s == "Rs" and "rssh" in sostav))
    pre = (CS.cepochka15(dict(c=c, E=E, E0=E0, s2=ob["s2"], h=h), sl)[0] if sl else f) + term
    return dict(K=f, Kr=f + term, Sr=pre * LP.mnozhiteli_lp(date, tp, rv, pre, 0)["m"], ctab=ctab)


def zadacha2(zad: tuple):
    """Задача части 2: (h, период, составы, ctab по составам или None) — ряды `K_*`, `Kr_*`, `Sr_*` составов на ленте периода (h5 — первым: c слоя ДК)."""
    h, per, sostavy, ctabs = zad
    df, cols = G.dannye(h, per)
    ktx = K21.kontekst21()
    ob = osnova(h, df, cols, ktx)
    F, ct, nab = {}, {}, K19.nabory(ktx)["r"]
    for s in sostavy:
        r = cepochki_sostava(h, ob, ktx, s, None if ctabs is None else ctabs[s], nab)
        n = "_".join(s) or "osnova"
        F |= {f"K_{n}": r["K"], f"Kr_{n}": r["Kr"], f"Sr_{n}": r["Sr"]}
        ct[s] = r["ctab"]
    return dict(F=F, ctab=ct, idx=ob["d"][["ticker", "date"]].reset_index(drop=True))


def chast2(R: dict, y: dict, sostavy: list) -> None:
    """Дописывает в панели (full, T2019, Y2026) столбцы `f_K_*`, `f_Kr_*`, `f_Sr_*` составов: h5 первым, затем h22 и h1 с c слоя ДК h5 того же периода."""
    with ProcessPoolExecutor(max_workers=3) as ex:
        r5 = dict(zip(PERIODY_ZADACH, ex.map(zadacha2, [(5, p, sostavy, None) for p in PERIODY_ZADACH])))
        zad = [(h, p, sostavy, r5[p]["ctab"]) for h in (22, 1) for p in PERIODY_ZADACH]
        res = dict(zip([(z[0], z[1]) for z in zad], ex.map(zadacha2, zad))) | {(5, p): r5[p] for p in PERIODY_ZADACH}
    for per, h in [(p, h) for p in PERIODY_ZADACH for h in GOR]:
        Q = y[h] if per == "Y2026" else R[per][h]
        for k, v in res[(h, per)]["F"].items():
            Q["P"][f"f_{k}"] = np.asarray(v, float)


def schitat_vse() -> dict:
    zad = [(h, p) for h in (22, 5, 1) for p in PERIODY_ZADACH]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[(h, "Y2026")] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    dec = T.reshenie(Pf, Pt, komp)
    if dec["kand"]:
        chast2(R, y, dec["kand"])
    dec["sb"] = T.sborka(Pf, dec)
    for Q in [R[per][h] for per in R for h in GOR] + list(y.values()):
        T.ustanovit_g22(Q["P"], dec["sb"])
    tab, ryady = T.tablicy_vse(R, y, komp, dec)
    return dict(tab=tab, ryady=ryady, R=R, y=y, dec=dec)


def zapis_ili_sverka(S: dict, check: bool) -> bool:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in S["tab"].items():
        f = OUT_T / f"{k}.csv"
        if check:
            w = pd.read_csv(f) if f.exists() else None
            if w is not None:  # пустая строка в текстовом столбце читается из csv как NaN: возвращаем «», иначе сверка видит «nan» против «»
                w = w.assign(**{c: w[c].fillna("") for c in v.columns if c in w.columns and v[c].dtype == object})
            same = w is not None and _ravny(v, w)
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in S["ryady"].items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def sverka_g21(S: dict) -> float:
    """Г21 этого прогона против рядов круга 21 `G21_*` (12 рядов): макс. отн. |Δ| f; несовпадение строк — бесконечность."""
    d = 0.0
    for k, v in S["ryady"].items():
        if not k.startswith("G21_"):
            continue
        old = pd.read_parquet(K21_D / f"{k}.parquet")
        if len(old) != len(v) or not (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == v["date"].to_numpy()).all():
            return float("inf")
        d = max(d, float(np.abs(v["f"].to_numpy() / old["f"].to_numpy() - 1).max()))
    return d


def porog_nol(h: int = 5, per: str = "T2019") -> float:
    """Макс. |ряд слоя − ряд варианта без условия| при пороге широты 0 (условие широты выключено): Ох-ш = Ох и Рс-ш = Рс побитно (0)."""
    old, SH.POROG = SH.POROG, 0.0
    try:
        df, cols = G.dannye(h, per)
        F = schitat_h(h, df, cols, K21.kontekst21())["F"]
    finally:
        SH.POROG = old
    return float(max(np.abs(F["G22_ohsh"] - F["G22_oh"]).max(), np.abs(F["G22_rssh"] - F["G22_rs"]).max()))


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------------
def utechka(df: pd.DataFrame, cols, ktx: dict, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (контроли по замыслу циклические — не сравниваются) и составляющих (x, τ, широта, насыщение, процентили, γ) на строках date ≤ d при подмене входов после d (`krug19_ab.podmena19`: rv со строк tp > d, признаки, ряды пула — в том числе HAR-J,
    XGBoost, LightGBM, закрытия, события, факты): 0; два прогона — оценка γ Рс и γ = 1 (принудительно: оценка может дать 0). `aktiven_*` — слой действует на проверяемых строках (≠ Г21), `aktiven_podmena_*` — подмена меняет ряд слоя после d, `aktiven_shirina_*` — широта ≥ 0,5 на проверяемых строках."""
    d = np.datetime64(pd.Timestamp(d))
    d2, k2 = K19.podmena19(df, cols, ktx, d)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    na_d = df["date"].to_numpy("datetime64[ns]") == d
    out, a1 = dict(utechka=0.0), None
    for pr in (None, 1.0):
        a, b = schitat_h(h, df, cols, ktx, pr), schitat_h(h, d2, cols, k2, pr)
        a1 = a1 or a
        out["utechka"] = max(out["utechka"], G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok))
        for n in ("ohsh", "ohn", "rssh") if pr is None else ("rssh",):
            out[f"aktiven_{n}" + ("_g1" if pr else "")] = float(np.abs(a["F"][f"G22_{n}"][ok] / a["F"]["G21"][ok] - 1).max() > 0)
            out[f"aktiven_podmena_{n}" + ("_g1" if pr else "")] = float(np.abs(a["F"][f"G22_{n}"][~ok] - b["F"][f"G22_{n}"][~ok]).max() > 0)
    ex = a1["ekstra"]
    out |= dict(aktiven_shirina_oh=float(ex["oh_shx"][ok].max() >= SH.POROG), aktiven_shirina_rs=float(ex["rs_shs"][ok].max() >= SH.POROG), aktiven_nas=float(ex["oh_nas"][ok].max() > 0), aktiven_nas_hvost=float((ex["oh_nas"][ok] * ex["oh_srab"][ok]).max() > 0))
    out["shirina_oh_na_d"], out["shirina_rs_na_d"] = (float(ex[k][na_d].max()) if na_d.any() else float("nan") for k in ("oh_shx", "rs_shs"))
    return out


def utechka_data(d: str, gor=(1, 5, 22), ktx=None, okno=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`; `okno` — другое окно, для дат мутаций) на горизонтах `gor`: `{utechka_h*_год, aktiven_*_h*_год}`."""
    ktx, out = ktx or K21.kontekst21(), {}
    for h in gor:
        df, cols = U.srez(h, *(okno or DATY_UTECHKI[d]))
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, ktx, d, h).items()}
    return out


def utechka_zad(zad: tuple) -> dict:
    return utechka_data(*zad)


def utechka_real() -> dict:
    """Три даты × три горизонта в трёх процессах."""
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(utechka_zad, [(d, (h,)) for d in DATY_UTECHKI for h in GOR]))
    return {k: v for r in res for k, v in r.items()}


def utechka_ok(u: dict) -> bool:
    """Утечка 0 везде. Ох-ш, Ох-н и Рс-ш: признак действия слоя на проверяемых строках не требуется (слой может на окне не срабатывать) — он печатается; составляющие (широта, насыщение, процентили, γ) сравниваются на всех строках."""
    return all(v == 0.0 for k, v in u.items() if k.startswith("utechka"))


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(B.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_vse()
    ok = zapis_ili_sverka(S, check)
    if not check:
        B.obnovit_otchet(OUT_T)
    d7, d19, d21 = A.sverka_g7d(S["R"], S["y"]), K20.sverka_g19d(S), sverka_g21(S)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г19д против рядов круга 19 ab/vtoroj (12 рядов): {d19:.2e}; Г21 против рядов круга 21 (12 рядов): {d21:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d19 < TOL and d21 < TOL
    for l, p in S["dec"]["pr"].items():
        print(f"принятие слоя {T.NAZV[l]}:", "ПРИНЯТ" if p["prinyat"] else "НЕ ПРИНЯТ", "—", p["prichina"])
    print("Г22:", S["dec"]["sb"]["slovami"])
    if check:
        z, u = porog_nol(), utechka_real()
        print(f"порог широты 0: макс. |слой − вариант без условия| = {z:.1e}")
        print("утечка (подмена rv с tp > d, признаков, рядов пула и компонент, закрытий, событий, фактов, рекомендаций и исходов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= z == 0.0 and utechka_ok(u)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""Круг 21 (К24, Z48): условие срабатывания слоёв Ог и Лп — общерыночная широта хвоста (Ог-ш, Лп-ш) и устойчивость хвоста (Ог-у) поверх Г19д ступени «второй проход» (`krug19_ab`: факты шести проходов); обёртки — `pravila_shir`.
Каждый слой — отдельно поверх Г19д; справочно — исходные Ог и Лп без условия; принятие по правилу К24 (У-15, не смягчено) → Г21 (ничего не принято — Г21 = Г19д); при принятом слое — кандидаты Г21р (Г21 + Др, `pravila_dr2`) и С21р (цепочка С).

`python3 -m models_v2.gl3v.gibrid.krug21` — считает и пишет `docs/plany/gibrid/krug_21/*.csv`, `POPYTKI_k21.csv`, `OTKRYTIYA_k21.csv` и ряды в `data/regen/gl3v_gibrid/krug_21/` (× full, T2019, Y2026, пул 2026 × три горизонта).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г19д — с рядами круга 19 `ab/vtoroj` (до 1e-9), Г7д — с кругом 13, порог 0 = исходные слои побитно, утечка на настоящих рядах (10.05.2019, 24.02.2022, 15.05.2025); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел из записанных таблиц. Выбранные чтения — `GATES_Z48.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from . import cepochka_s as CS, krug1 as K1, krug7_g7 as G7, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug19_ab as K19, krug20_a as K, krug21_blok as B, krug21_tabl as T, pravila_dr as DR, pravila_kr as PK, pravila_lp as LP, pravila_og as OG, pravila_rs as PS, pravila_shir as SH
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, T.OUT_D
TOL, PERIODY_ZADACH = 1e-9, G.PERIODY_ZADACH
DATY_UTECHKI = {"2019-05-10": ("2017-01-03", "2019-12-31"), "2022-02-24": ("2020-01-02", "2023-03-31"), "2025-05-15": ("2023-01-02", "2025-12-30")}
USLOVIYA_OG = (("ogsh", ("sh",)), ("ogu", ("u",)))
EKSTRA_OG = ("og_x", "og_tau", "og_srab", "og_dln", "og_shx", "ogsh_dln", "ogu_dln", "ogsh_usl", "ogu_usl")


@lru_cache(maxsize=1)
def kontekst21() -> dict:
    """Набор, календарь, закрытия, события `S`, факты `F` и случаи `N` ступени `vtoroj` круга 19 (`krug19_ab.kontekst19`): читается один раз на процесс, потребители его не меняют."""
    return K19.kontekst19("vtoroj", False)["k5"]


def _og_pusto(n: int) -> dict:
    """Ог на h1 пуст (нет столбцов S): составляющие слоёв — нули."""
    return {k: (np.full(n, np.nan) if k in ("og_x", "og_tau") else np.zeros(n)) for k in EKSTRA_OG}


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict) -> dict:
    """Варианты одного горизонта на строках `df` (бумага, дата): `G7d`, `G19d`, исходные `G21_og`, `G21_lp`, слои `G21_ogsh`, `G21_ogu`, `G21_lpsh`, контроли `*_k`; составляющие (`og_*`, `ogsh_*`, `ogu_*`, `lp_*`, `lpsh_m`) и лента `d`."""
    a, b = (A.baza17(df, cols, ktx, s, {}) for s in "ab")
    c, d, f0 = b["c"], b["d"], b["f"]
    tid, date, tp, rv = c["a"]
    cep = lambda L: G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]
    F, ex, lnS = {"G7d": a["f"], "G19d": f0}, {"dk_c": np.asarray(b["dk_c"], float)}, PK.ln_s(d, cols, h)
    if lnS is None:
        F |= {k: f0 for k in ("G21_og", "G21_ogsh", "G21_ogsh_k", "G21_ogu", "G21_ogu_k")}
        ex |= _og_pusto(len(f0))
    else:
        base = [OG.sloj_og(date, tp, rv, tid, b["E"], b["E0"], lnS, s) for s in (0, SH.SDVIG_KONTROL)]
        F["G21_og"] = cep(base[0])
        ex |= dict(og_x=base[0]["x"], og_tau=base[0]["tau"], og_srab=base[0]["srab"].astype(float), og_dln=base[0]["dln"])
        for l, us in USLOVIYA_OG:
            for L0, suf in zip(base, ("", "_k")):
                L = SH.primenit_og(L0, date, tp, tid, b["E"], b["E0"], us)
                F[f"G21_{l}{suf}"] = cep(L)
                if not suf:
                    ex |= {f"{l}_dln": L["dln"], f"{l}_usl": L["usl_sh" if l == "ogsh" else "usl_u"].astype(float), "og_shx": L["shirina"]}
    L0, Lk = (SH.sloj_lp(date, tp, rv, tid, f0, s) for s in (0, SH.SDVIG_KONTROL))
    F |= {"G21_lp": f0 * L0["m_lp"], "G21_lpsh": f0 * L0["m"], "G21_lpsh_k": f0 * Lk["m"]}
    ex |= dict(lp_m=L0["m_lp"], lpsh_m=L0["m"], lp_v=L0["v"], lp_tau=L0["tau"], lp_srab_v=L0["srab_v"].astype(float), lp_shv=L0["shirina"])
    return dict(F=F, ekstra=ex, cols=list(cols), d=d)


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период) — все варианты части 1 на ленте периода."""
    h, per = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, kontekst21())
    return dict(P=G.panel(r), cols=r["cols"])


# ---- сборка и кандидаты Р и С (часть 2: только при принятом слое) --------------------------------------------------------------------------------------
def cepochki_sostava(h: int, b: dict, cols, ktx: dict, sostav: tuple, ctab=None, nab=None) -> dict:
    """Г21 состава `sostav` (из `ogsh`, `ogu`, `lpsh`) поверх Г19д `b` (`A.baza17`, режим b): `K` — Ог (оба условия, если названы оба) в Э и Э⁰ перед ДК и В4, Лп-ш последним; `Kr` = K + Др расширенного набора (c слоя ДК h5 по месяцам цепочки состава, `ctab`);
    `Sr` — цепочка С круга 15 (`krug16_a.SOSTAV_S`) на той же основе с Др до Лп; в ней Лп-ш вместо Лп, если `lpsh` в составе. Пустой состав: K = Г19д, Kr = Г19р, Sr = С19р."""
    c, d = b["c"], b["d"]
    tid, date, tp, rv = c["a"]
    us, lnS = tuple(u for u, l in (("sh", "ogsh"), ("u", "ogu")) if l in sostav), PK.ln_s(d, cols, h)
    E, E0, f, dk = b["E"], b["E0"], b["f"], b["dk_c"]
    if us and lnS is not None:
        L = SH.primenit_og(OG.sloj_og(date, tp, rv, tid, E, E0, lnS), date, tp, tid, E, E0, us)
        E, E0 = L["E"], L["E0"]
        f, e = G7.cepochka7(E, E0, c, 1, 1)
        dk = e["dk_c"]
    mult = (lambda ff: SH.sloj_lp(date, tp, rv, tid, ff)["m"]) if "lpsh" in sostav else (lambda ff: LP.mnozhiteli_lp(date, tp, rv, ff, 0)["m"])
    ctab = DR.c_po_mesyacam(d["date"], dk) if ctab is None else ctab
    nab = K19.nabory(ktx)["r"] if nab is None else nab
    term = DR.slagaemoe(d, nab, ktx["close"], DR.c_stroki(d["date"], ctab))["term"]
    x = dict(c=c, E=E, E0=E0, s2=PS.s2_ryada(d), h=h)
    sl = tuple(s for s in G.SOSTAV_S[h] if s != "Lp")
    pre = (CS.cepochka15(x, sl)[0] if sl else f) + term
    K = f * mult(f) if "lpsh" in sostav else f
    return dict(K=K, Kr=K + term, Sr=pre * mult(pre), ctab=ctab)


def zadacha2(zad: tuple):
    """Задача части 2: (h, период, составы, ctab по составам или None) — ряды `K_*`, `Kr_*`, `Sr_*` составов на ленте периода (h5 — первым: c слоя ДК)."""
    h, per, sostavy, ctabs = zad
    df, cols = G.dannye(h, per)
    ktx = kontekst21()
    b = A.baza17(df, cols, ktx, "b", {})
    F, ct, nab = {}, {}, K19.nabory(ktx)["r"]
    for s in sostavy:
        r = cepochki_sostava(h, b, cols, ktx, s, None if ctabs is None else ctabs[s], nab)
        n = "_".join(s) or "osnova"
        F |= {f"K_{n}": r["K"], f"Kr_{n}": r["Kr"], f"Sr_{n}": r["Sr"]}
        ct[s] = r["ctab"]
    return dict(F=F, ctab=ct, idx=b["d"][["ticker", "date"]].reset_index(drop=True))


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
        T.ustanovit_g21(Q["P"], dec["sb"])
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


def porog_nol(h: int = 5, per: str = "T2019") -> float:
    """Макс. |ряд слоя − ряд исходного слоя| при пороге широты 0 (условие выключено) на ленте периода: Ог-ш и Лп-ш равны исходным Ог и Лп побитно (0)."""
    old, SH.POROG = SH.POROG, 0.0
    try:
        df, cols = G.dannye(h, per)
        F = schitat_h(h, df, cols, kontekst21())["F"]
    finally:
        SH.POROG = old
    return float(max(np.abs(F["G21_ogsh"] - F["G21_og"]).max(), np.abs(F["G21_lpsh"] - F["G21_lp"]).max()))


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------------
def utechka(df: pd.DataFrame, cols, ktx: dict, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (контроли по замыслу циклические — не сравниваются) и составляющих слоёв (широта, флаги, множители) на строках date ≤ d при подмене входов после d (`krug19_ab.podmena19`: rv со строк tp > d, признаки, ряды пула,
    закрытия, события, факты, рекомендации и исходы): 0. `aktiven_*` — слой действует на проверяемых строках (≠ Г19д), `aktiven_shirina` — широта Ог ≥ 0,5 на проверяемых строках, `aktiven_podmena` — подмена меняет ряд слоя после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = schitat_h(h, df, cols, ktx)
    d2, k2 = K19.podmena19(df, cols, ktx, d)
    b = schitat_h(h, d2, cols, k2)
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    out = dict(utechka=max(G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok)))
    for n in ("G21_og", "G21_ogsh", "G21_ogu", "G21_lp", "G21_lpsh"):
        out[f"aktiven_{n[4:]}"] = float(np.abs(a["F"][n][ok] / a["F"]["G19d"][ok] - 1).max() > 0)
        out[f"aktiven_podmena_{n[4:]}"] = float(np.abs(a["F"][n][~ok] - b["F"][n][~ok]).max() > 0)
    out["aktiven_shirina_og"] = float(a["ekstra"]["og_shx"][ok].max() >= SH.POROG)
    out["aktiven_shirina_lp"] = float(a["ekstra"]["lp_shv"][ok].max() >= SH.POROG)
    na_d = df["date"].to_numpy("datetime64[ns]") == d
    out["shirina_og_na_d"], out["shirina_lp_na_d"] = (float(a["ekstra"][k][na_d].max()) if na_d.any() else float("nan") for k in ("og_shx", "lp_shv"))
    return out


def utechka_data(d: str, gor=(1, 5, 22), ktx=None, okno=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`; `okno` — другое окно, для дат мутаций) на горизонтах `gor`: `{utechka_h*_год, aktiven_*_h*_год}`."""
    ktx, out = ktx or kontekst21(), {}
    for h in gor:
        df, cols = U.srez(h, *(okno or DATY_UTECHKI[d]))
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, ktx, d, h).items()}
    return out


def utechka_zad(zad: tuple) -> dict:
    return utechka_data(*zad)


def utechka_real() -> dict:
    """Три даты × три горизонта в трёх процессах."""
    zad = [(d, (h,)) for d in DATY_UTECHKI for h in GOR]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(utechka_zad, zad))
    return {k: v for r in res for k, v in r.items()}


def utechka_ok(u: dict) -> bool:
    """Утечка 0 везде; исходные Ог и Лп действуют на проверяемых строках всех дат и горизонтов (Ог — на h5, h22), подмена меняет их ряды после d."""
    nuzhno = [k for k in u if k.startswith(("aktiven_og_", "aktiven_lp_", "aktiven_podmena_og_", "aktiven_podmena_lp_")) and not (k.split("_h")[1].startswith("1_") and "_og_" in k)]
    return all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(u[k] == 1.0 for k in nuzhno)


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
    d7, d19 = A.sverka_g7d(S["R"], S["y"]), K.sverka_g19d(S)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г19д против рядов круга 19 ab/vtoroj (12 рядов): макс. отн. |Δ| f = {d19:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d19 < TOL
    for l, p in S["dec"]["pr"].items():
        print(f"принятие слоя {T.NAZV[l]}:", "ПРИНЯТ" if p["prinyat"] else "НЕ ПРИНЯТ", "—", p["prichina"])
    print("Г21:", S["dec"]["sb"]["slovami"])
    if check:
        z, u = porog_nol(), utechka_real()
        print(f"порог широты 0: макс. |слой − исходный слой| = {z:.1e}")
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий, фактов, рекомендаций и исходов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= z == 0.0 and utechka_ok(u)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

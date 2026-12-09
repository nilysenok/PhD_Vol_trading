"""Круг 19, части А и Б (К22, Z42): пятый проход фактов о дивидендах (Г19д) и честный слой «рекомендация» на расширенном наборе (Г19р, кандидат Р; `pravila_dr2`).

`python3 -m models_v2.gl3v.gibrid.krug19_ab --stupen pervyj` — ступень «первый проход» (только `fakty/div_k19/`): считает, пишет таблицы `docs/plany/gibrid/krug_19/*_AB.csv`, `POPYTKI_k19ab.csv`, `OTKRYTIYA_k19ab.csv`, ряды в
`data/regen/gl3v_gibrid/krug_19/ab/pervyj/` и раздел отчёта с числами (`OTCHET_AB.md`, между метками); `--stupen vtoroj` — то же с `fakty/div_k19_dop/` (нет каталога — отказ, rc 2; реестры — `POPYTKI_k19ab2.csv`, `OTKRYTIYA_k19ab2.csv`).
Каждая ступень пишет только свои строки таблиц (столбец `stupen`) и свои ряды; прежняя не стирается. `--check` — пересчитывает записанные ступени (`--stupen X --check` — одну) и сверяет с записанным (ничего не пишет): Г7д с кругом 13 (до 1e-9), Г18д и Г18р с рядами круга 18 (до 1e-9),
при пустом наборе Г19д = Г7д, Г19р = Г7д; С19д = `cepochka15`; утечка на трёх настоящих датах. `--tablicy` печатает шесть чисел и планки из записанных таблиц. Выбранные чтения — `GATES_Z42.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
Варианты панели: `G7d`; `G18d`, `G18r` (четыре прохода, прежний набор); `G19d` (Дс, пять / шесть проходов), `G19d_k`; `G19r_p` (+ Др, прежний набор), `G19r_p_k`; `G19r` (+ Др, расширенный набор — кандидат Р), `G19r_k`; `G19r_zh` (жёсткий набор); `S19d`, `S19r` — цепочка С круга 15.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import cepochka_s as CS, div_dop as DD, div_fakty4 as D4, div_fakty5 as F5, krug13_g13 as G13, krug16_a as G, krug16_a_utechka as U16, krug17_a as A, krug18_a as A18, krug19_ab_otchet as O, krug19_ab_tabl as T, pravila_dr as DR, pravila_dr2 as DR2, pravila_ds as DS, pravila_rs as PS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_19/ab"
K18_D = puti.REPO / "data/regen/gl3v_gibrid/krug_18/a"
TOL, PERIODY_ZADACH = 1e-9, G.PERIODY_ZADACH
DATY_UTECHKI = {"2019-05-10": ("2017-01-03", "2019-12-31"), "2022-11-15": ("2020-01-02", "2023-03-31"), "2025-05-15": ("2023-01-02", "2025-12-30")}
DNEJ_ISHOD, DNEJ_FEJK = pd.Timedelta(days=40), pd.Timedelta(days=20)


def kontekst19(stupen: str, chetyre: bool = True) -> dict:
    """Контексты ступени: `k5` — набор, календарь, закрытия, события `S` пяти (`vtoroj` — шести) проходов, сведённые факты `F`, случаи `N` (`NEUTV_*`); `k4` — события четырёх проходов (Г18д, Г18р; None, если `chetyre` выключено); `info` — сводка замены случаев."""
    ps, k = F5.papki(stupen), DD.kontekst()
    N, info = F5.svesti_neutv(F5.PAPKA5, F5.PAPKA_DOP if stupen == "vtoroj" else None)
    k5 = k | dict(S=D4.zagruzit4(k["raw"], k["cal"], ps), F=F5.svesti_fakty(k["cal"], ps), N=N)
    return dict(k5=k5, k4=k | dict(S=D4.zagruzit4(k["raw"], k["cal"], D4.PAPKI4)) if chetyre else None, info=info)


def nabory(k: dict) -> dict:
    """События Др трёх наборов контекста `k`: `p` — прежний (выплаченные, `DR.sobytiya_dr`), `r` — расширенный, `zh` — жёсткий (`pravila_dr2.nabor`)."""
    raw, cal, S = k["raw"], k["cal"], k["S"]
    Xb = DS.izvestnost_ds(raw, S)["announce_pit"].to_numpy()
    return dict(p=DR.sobytiya_dr(S, Xb, cal), r=DR2.nabor(S, k["F"], k["N"], raw, Xb, cal), zh=DR2.nabor(S, k["F"], k["N"], raw, Xb, cal, True))


def schitat_h(h: int, df: pd.DataFrame, cols, k4, k5: dict, ctab=None) -> dict:
    """Варианты одного горизонта на строках `df` (отсортирован по бумаге и дате); `ctab` — {c4, c5}: c слоя ДК h5 по месяцам для Др на Г18д и Г19д (для h5 считается здесь же); `k4` None — без Г18д и Г18р."""
    kesh = {}
    a, b5, kk = (A.baza17(df, cols, k5, s, kesh) for s in "abk")
    c5 = DR.c_po_mesyacam(b5["d"]["date"], b5["dk_c"]) if ctab is None else ctab["c5"]
    cal, close, nab, cr = k5["cal"], k5["close"], nabory(k5), DR.c_stroki(b5["d"]["date"], c5)
    sl = lambda e: DR.slagaemoe(b5["d"], e, close, cr)
    dr5 = A.dr17(b5, k5, c5)  # прежний набор: слагаемое и контроль
    tr, tz, tk = sl(nab["r"]), sl(nab["zh"]), sl(DR.sdvinut(nab["r"], cal))
    F = {"G7d": a["f"], "G19d": b5["f"], "G19d_k": kk["f"], "G19r_p": b5["f"] + dr5["b"]["term"], "G19r_p_k": b5["f"] + dr5["k"]["term"], "G19r": b5["f"] + tr["term"], "G19r_k": b5["f"] + tk["term"],
         "G19r_zh": b5["f"] + tz["term"], "S19d": G.cepochka_s16(h, b5), "S19r": G.cepochka_s16(h, b5, tr["term"])}
    ex = {f"dr_{n}": tr[n] for n in ("term", "g2", "phat", "n_ev")} | dict(dr_term_p=dr5["b"]["term"], dr_term_zh=tz["term"], dr_term_k=tk["term"], dk_c_a=a["dk_c"], dk_c_b=b5["dk_c"],
                                                                                  div_o_gap_tp=a["d"]["div_s_gap_tp"].to_numpy(), div_o_g2=a["d"]["div_s_g2"].to_numpy())
    c4 = None
    if k4 is not None:
        b4 = A.baza17(df, cols, k4, "b", kesh)
        c4 = DR.c_po_mesyacam(b4["d"]["date"], b4["dk_c"]) if ctab is None else ctab["c4"]
        F |= {"G18d": b4["f"], "G18r": b4["f"] + A.dr17(b4, k4, c4)["b"]["term"]}
    return dict(F=F, ekstra=ex, cols=list(cols), d=b5["d"], ctab=dict(c4=c4, c5=c5))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (ступень, h, период, ctab) — все варианты на ленте периода."""
    stupen, h, per, ctab = zad
    K = kontekst19(stupen)
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, K["k4"], K["k5"], ctab)
    return dict(P=G.panel(r), cols=r["cols"], ctab=r["ctab"])


def schitat_vse(stupen: str) -> tuple:
    """Панели (R: full, T2019 × h; y: Y2026 × h): h5 первым (c слоя ДК), затем h22 и h1."""
    with ProcessPoolExecutor(max_workers=3) as ex:
        r5 = dict(zip(PERIODY_ZADACH, ex.map(zadacha, [(stupen, 5, p, None) for p in PERIODY_ZADACH])))
        zad = [(stupen, h, p, r5[p]["ctab"]) for h in (22, 1) for p in PERIODY_ZADACH]
        res = dict(zip([(z[1], z[2]) for z in zad], ex.map(zadacha, zad))) | {(5, p): r5[p] for p in PERIODY_ZADACH}
    return {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}, {h: res[(h, "Y2026")] for h in GOR}


def sverka_g18(R: dict) -> float:
    """Г18д и Г18р этой ступени против рядов круга 18 (full, три горизонта; ключ бумага, дата): макс. |Δ| f; несовпадение ключей — inf."""
    out = 0.0
    for h in GOR:
        P = R["full"][h]["P"]
        for n in ("G18d", "G18r"):
            old = pd.read_parquet(K18_D / f"{n}_full_h{h}.parquet")
            if len(old) != len(P) or not ((old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() and (old["date"].to_numpy() == P["date"].to_numpy()).all()):
                return float("inf")
            out = max(out, float(np.abs(P[f"f_{n}"].to_numpy() - old["f"].to_numpy()).max()))
    return out


def pustoj_nabor(h: int = 5, per: str = "T2019") -> float:
    """Макс. |Δ| прогнозов Г19д, Г19р, Г19р-п, Г19р-ж против Г7д при пустом наборе фактов (нет папок) плюс |Δ| С19р против С19д: 0 (побитно)."""
    df, cols = G.dannye(h, per)
    k = DD.kontekst()
    k5 = k | dict(S=D4.zagruzit4(k["raw"], k["cal"], ()), F=F5.svesti_fakty(k["cal"], ()), N=F5.svesti_neutv(F5.PAPKA5.parent / "net_takoj_papki")[0])
    F = schitat_h(h, df, cols, None, k5)["F"]
    return float(max(np.abs(F[n] - F["G7d"]).max() for n in ("G19d", "G19r", "G19r_p", "G19r_zh")) + np.abs(F["S19r"] - F["S19d"]).max())


def sverka_s(h: int = 22, per: str = "T2019") -> float:
    """С19д по сборке модуля против `cepochka_s.cepochka15` с составом круга 15 на тех же входах: макс. |Δ| (0)."""
    df, cols = G.dannye(h, per)
    b = A.baza17(df, cols, kontekst19("pervyj", False)["k5"], "b", {})
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], s2=PS.s2_ryada(b["d"]), h=h)
    return float(np.abs(G.cepochka_s16(h, b) - CS.cepochka15(x, G.SOSTAV_S[h])[0]).max())


# ---- утечка ------------------------------------------------------------------------------------------------------------------------------------------
def podmena_neutv(N: pd.DataFrame, d, tickers) -> pd.DataFrame:
    """Случаи `NEUTV_*` для проверки утечки: дата известности исхода позже d сдвинута на 40 суток; рекомендованный размер рекомендации, известной позже d, ×3; плюс по неподтверждённой фиктивной рекомендации на бумагу (публикация d + 1 сутки, реестр d + 20 суток)."""
    d, N2 = pd.Timestamp(d), N.copy()
    N2.loc[N2["ishod_izv"].notna() & (N2["ishod_izv"] > d), "ishod_izv"] += DNEJ_ISHOD
    N2.loc[N2["rek_publ_data"] + pd.Timedelta(days=1) > d, "rek_dps"] *= 3.0
    fejk = pd.DataFrame([dict(ticker=t, rek_publ_data=d + pd.Timedelta(days=1), rek_dps=0.05, rek_reestr=d + DNEJ_FEJK, rek_podtv=1, ishod_izv=pd.NaT) for t in tickers])
    return pd.concat([N2, fejk], ignore_index=True)


def podmena19(df: pd.DataFrame, cols, k5: dict, d) -> tuple:
    """Копии входов для проверки утечки: `krug16_a_utechka.podmena16` (rv со строк tp > d, признаки, ряды пула, закрытия, события, факты, размеры и исходы после d) и случаи `NEUTV_*` (`podmena_neutv`): (лента, контекст)."""
    d2, k2 = U16.podmena16(df, cols, k5, d)
    return d2, k2 | dict(N=podmena_neutv(k5["N"], d, sorted(df["ticker"].unique())))


def prognozy(dfs: dict, cols: dict, k5: dict) -> dict:
    """Варианты h5, затем h22 с c слоя ДК h5 (без Г18д и Г18р)."""
    r5 = schitat_h(5, dfs[5], cols[5], None, k5)
    return {5: r5, 22: schitat_h(22, dfs[22], cols[22], None, k5, r5["ctab"])}


def utechka(dfs: dict, cols: dict, k5: dict, d) -> dict:
    """Макс. |Δ| прогнозов вариантов и составляющих на строках date ≤ d при подмене входов после d (`podmena19`): 0; `aktiven_ds` — Дс действует (Г19д ≠ Г7д на h5), `aktiven_dr` — слагаемое > 0 на h22, `aktiven_nov` — расширенный набор отличается от прежнего
    на проверяемых строках, `aktiven_podmena` — подмена меняет прогноз Г19р после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = prognozy(dfs, cols, k5)
    pert = {h: podmena19(dfs[h], cols[h], k5, d) for h in dfs}
    b = prognozy({h: pert[h][0] for h in dfs}, cols, pert[5][1])
    out = dict(utechka=0.0, aktiven_podmena=0.0)
    for h in dfs:
        ok = dfs[h]["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], G13.razlichie(a[h]["F"], b[h]["F"], ok), G13.razlichie(a[h]["ekstra"], b[h]["ekstra"], ok))
        out["aktiven_podmena"] = max(out["aktiven_podmena"], float(np.abs(a[h]["F"]["G19r"][~ok] - b[h]["F"]["G19r"][~ok]).max() > 0))
    F5_, ok5, ok22 = a[5]["F"], dfs[5]["date"].to_numpy("datetime64[ns]") <= d, dfs[22]["date"].to_numpy("datetime64[ns]") <= d
    return out | dict(aktiven_ds=float(np.abs(F5_["G19d"] / F5_["G7d"] - 1).max() > 1e-6), aktiven_dr=float(a[22]["ekstra"]["dr_term"][ok22].max() > 0),
                      aktiven_nov=float(max(np.abs(a[h]["F"]["G19r"][ok] - a[h]["F"]["G19r_p"][ok]).max() for h, ok in ((5, ok5), (22, ok22))) > 1e-6))


def okno(d: str) -> tuple:
    """Ленты h5 и h22 окна даты проверки `d` (`DATY_UTECHKI`): ({h: лента}, {h: пул})."""
    a, b = DATY_UTECHKI[d]
    s = {h: U16.srez(h, a, b) for h in (5, 22)}
    return {h: s[h][0] for h in s}, {h: s[h][1] for h in s}


def utechka_data(d: str, k5: dict | None = None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`{utechka, aktiven_*}` с суффиксом года)."""
    r = utechka(*okno(d), k5 or kontekst19("pervyj", False)["k5"], d)
    return {f"{k}_{d[:4]}": v for k, v in r.items()}


def utechka_real(k5: dict | None = None) -> dict:
    k5, out = k5 or kontekst19("pervyj", False)["k5"], {}
    for d in DATY_UTECHKI:
        out |= utechka_data(d, k5)
    return out


def obyazatelnyj(k: str) -> bool:
    """Признак действия, который обязан быть 1 в проверке: все `aktiven_*`, кроме `aktiven_nov` вне окна 2025 года (новых рекомендаций до 2025 года в предложенном наборе нет)."""
    return k.startswith("aktiven") and not (k.startswith("aktiven_nov") and not k.endswith("2025"))


# ---- запись и сверка ---------------------------------------------------------------------------------------------------------------------------------
def daty_tekstom(d: pd.DataFrame) -> pd.DataFrame:
    """Столбцы дат без времени суток — текстом «ГГГГ-ММ-ДД»: так их пишет `to_csv` и читает сверка. Строки ступени дописываются к прочитанным из CSV (текст), и Timestamp в смешанном столбце писался бы «ГГГГ-ММ-ДД 00:00:00» (Z43)."""
    for c in d.columns[d.dtypes.map(lambda t: t.kind == "M")]:
        if (d[c].dropna() == d[c].dropna().dt.normalize()).all():
            d = d.assign(**{c: d[c].dt.strftime("%Y-%m-%d")})
    return d


def zapis_ili_sverka(tab: dict, ryady: dict, stupen: str, check: bool, out_t=OUT_T, out_d=OUT_D) -> bool:
    """Таблицы со столбцом `stupen`: запись заменяет только строки ступени (прочие остаются), проверка сверяет только строки ступени; реестры ступени (`T.REESTRY`) — файлы целиком; ряды — `out_d/<ступень>/`."""
    out_t.mkdir(parents=True, exist_ok=True)
    od = out_d / stupen
    od.mkdir(parents=True, exist_ok=True)
    ok, poryadok = True, {n: i for i, n in enumerate(F5.STUPENI)}
    for k, v in tab.items():
        f, reestr = out_t / f"{k}.csv", k in T.REESTRY
        new = daty_tekstom(v if reestr else v.assign(stupen=stupen)[["stupen", *v.columns]])
        old = pd.read_csv(f) if f.exists() else None
        if check:
            mine = old if (reestr or old is None) else old[old["stupen"] == stupen].reset_index(drop=True)
            same = mine is not None and _ravny(new.reset_index(drop=True), mine)
            ok &= same
            print(f"{k}.csv: {len(new)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        elif reestr or old is None or "stupen" not in old:
            new.to_csv(f, index=False)
        else:
            pd.concat([old[old["stupen"] != stupen], new], ignore_index=True).sort_values("stupen", key=lambda s: s.map(poryadok), kind="stable").to_csv(f, index=False)
    for k, v in ryady.items():
        f = od / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def stupen_zapisana(stupen: str, out_t=OUT_T) -> bool:
    f = out_t / "REZ_AB.csv"
    return f.exists() and bool((pd.read_csv(f, usecols=["stupen"])["stupen"] == stupen).any())


def stupen_prohod(stupen: str, check: bool) -> bool:
    """Одна ступень: счёт, запись или сверка, проверки G2."""
    K = kontekst19(stupen)
    R, y = schitat_vse(stupen)
    tab, ryady = T.tablicy(R, y, A18.komponenty(), K, nabory(K["k5"]), stupen)
    ok = zapis_ili_sverka(tab, ryady, stupen, check)
    d7, d18 = A.sverka_g7d(R, y), sverka_g18(R)
    print(f"[{stupen}] Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г18д, Г18р против рядов круга 18: макс. |Δ| f = {d18:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d18 < TOL
    if not check:
        O.obnovit(OUT_T, stupen)
        return bool(ok)
    pn, ss, u = pustoj_nabor(), sverka_s(), utechka_real(K["k5"])
    print(f"[{stupen}] пустой набор: Г19д, Г19р, Г19р-п, Г19р-ж против Г7д, С19р против С19д (h5, т2019): {pn:.1e}; С19д против cepochka15 (h22, т2019): {ss:.1e}")
    print(f"[{stupen}] утечка (подмена rv с tp > d, признаков, закрытий, событий, фактов, рекомендаций и исходов, не известных на d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
    return bool(ok and pn == 0.0 and ss == 0.0 and all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(v == 1.0 for k, v in u.items() if obyazatelnyj(k)))


def razobrat(a: list) -> tuple:
    """(ступень или None, check) из аргументов; неверные аргументы — ValueError."""
    check, rest, st = "--check" in a, [x for x in a if x != "--check"], None
    if rest[:1] == ["--stupen"] and len(rest) == 2 and rest[1] in F5.STUPENI:
        st = rest[1]
    elif rest:
        raise ValueError(f"аргументы {a}")
    if not check and st is None:
        raise ValueError("нужен --stupen или --check")
    return st, check


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    try:
        st, check = razobrat(argv[1:])
    except ValueError:
        print(__doc__)
        return 2
    steps = [st] if st else [s for s in F5.STUPENI if stupen_zapisana(s)]
    if not steps:
        print("записанных ступеней нет — нечего сверять")
        return 2
    ok = True
    for s in steps:
        try:
            ok &= stupen_prohod(s, check)
        except FileNotFoundError as e:
            print("ОТКАЗ:", e)
            return 2
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

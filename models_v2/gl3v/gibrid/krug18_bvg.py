"""Круг 18, части Б, В, Г (К21, Z37): слои Нк (наклон кривой горизонтов, `pravila_nk`), Зн (эффект рычага, `pravila_zn`), Эс (степенное среднее ансамбля, `pravila_es`) — каждый отдельно поверх Г17д; Г18бвг — цепочка принятых слоёв (Эс → Нк → Зн), ничего не принято — Г17д.

`python3 -m models_v2.gl3v.gibrid.krug18_bvg` — считает и пишет `docs/plany/gibrid/krug_18/*_BVG.csv`, `POPYTKI_k18bvg.csv`, `OTKRYTIYA_k18bvg.csv` и `data/regen/gl3v_gibrid/krug_18/bvg/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г17д — с рядами и REZ_AB круга 17 (до 1e-9) и с `krug17_a.baza17` (побитно); условие части В (охват цен закрытия), сверка rv панели, проверка сдвига z; утечка на настоящих рядах (подмена rv с tp > d, цен, rv дня, рядов пула, закрытий, событий и фактов с date > d); rc 0 — всё совпало.
`--tablicy` печатает шесть чисел из записанных таблиц. Выбранные чтения — `GATES_Z37.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
Ряды: `G17d`, `G18_Nk`, `G18_Zn`, `G18_Es`, `G18bvg` × full, T2019, Y2026, pul2026_2017_2025 × h1, h5, h22 (ticker, date, tp, f, rv, loss).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_a as A17, krug18_bvg_tabl as T
from . import obem as OB, pravila_ds as DS, pravila_ea as EA, pravila_es as PE, pravila_l as PL, pravila_nk as PN, pravila_zn as PZ, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_18/bvg"
K17_T, K17_D = puti.REPO / "docs/plany/gibrid/krug_17", puti.REPO / "data/regen/gl3v_gibrid/krug_17"
TOL = 1e-9
DATY_UTECHKI = {"2019-09-13": ("2017-01-03", "2019-12-31"), "2022-01-24": ("2020-01-02", "2022-06-30"), "2025-04-15": ("2023-01-02", "2025-09-30")}
PODMENA_CENA, PODMENA_RV = 1.9, 3.7
PRINUD = dict(Nk=0.5, Zn=-0.25, Es=2.0)  # принудительные параметры проверки утечки (внутри сеток слоёв)


def kontekst18() -> dict:
    """Контекст круга 17 (набор, календарь, закрытия, факты трёх проходов) и ряд цен закрытия основной сессии и rv дня (`pravila_zn.zagruzit`)."""
    return A17.kontekst17() | dict(zn=PZ.zagruzit())


def osnova(df: pd.DataFrame, cols, ktx: dict) -> dict:
    """Г17д на строках `df` (набор с Дс): десять правил (`r`: F10, F10_0), Э, Э⁰, прогноз цепочки, ДК-коэффициент; те же шаги, что `krug17_a.baza17` (способ «b»)."""
    d = DS.zamenit_ds(df, ktx["raw"], ktx["cal"], ktx["close"], ktx["S"])
    c = G6.kontekst(d)
    r = EA.pravila(G5.dd_df(d, cols), d, cols, bool((c["gap"] == 1).any()))
    E, E0 = EA.ansambli(r, 0, 0)
    f, e = G7.cepochka7(E, E0, c, 1, 1)
    return dict(c=c, d=d, r=r, E=E, E0=E0, f=f, dk_c=e["dk_c"])


def cepochka_sloev(b: dict, lnF1, z, sostav: tuple) -> np.ndarray:
    """Г18бвг: слои `sostav` последовательно в порядке Эс → Нк → Зн, каждый следующий оценивается на выходе предыдущего; затем ДК и В4."""
    c = b["c"]
    tid, date, tp, rv = c["a"]
    E, E0 = b["E"], b["E0"]
    if "Es" in sostav:
        L = PE.sloj_es(date, tp, rv, tid, b["r"]["F10"], b["r"]["F10_0"])
        E, E0 = L["E"], L["E0"]
    if "Nk" in sostav:
        L = PN.sloj_nk(date, tp, rv, tid, E, E0, lnF1)
        E, E0 = L["E"], L["E0"]
    if "Zn" in sostav:
        L = PZ.sloj_zn(date, tp, rv, tid, E, E0, z)
        E, E0 = L["E"], L["E0"]
    return G7.cepochka7(E, E0, c, 1, 1)[0]


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, sostav: tuple = (), prinud: dict | None = None) -> dict:
    """Г17д, слои Нк, Зн, Эс и их контроли на строках `df` одного горизонта (отсортирован по бумаге и дате); `sostav` из двух и более слоёв — ещё `G18bvg` (цепочка принятых слоёв).
    `prinud` — только проверка утечки: параметры слоёв заданы константой по всем датам (`{"Nk": β, "Zn": β, "Es": p}`), оценка не вызывается — слой действует и там, где оценка нейтральна."""
    b = osnova(df, cols, ktx)
    c, r = b["c"], b["r"]
    tid, date, tp, rv = c["a"]
    E, E0, lnF1, z = b["E"], b["E0"], PN.ln_f1(b["d"], cols), PZ.z_stroki(b["d"], ktx)
    sk, T_ = PN.SDVIG_KONTROL, len(PL.kalendar(date, tp)[0])
    fx = (lambda L: None) if prinud is None else (lambda L: np.full(T_, float(prinud[L])))  # noqa: E731
    nk, zn, es = PN.sloj_nk(date, tp, rv, tid, E, E0, lnF1, 0, fx("Nk")), PZ.sloj_zn(date, tp, rv, tid, E, E0, z, 0, fx("Zn")), PE.sloj_es(date, tp, rv, tid, r["F10"], r["F10_0"], 0, fx("Es"))
    nk_k, zn_k = PN.sloj_nk(date, tp, rv, tid, E, E0, lnF1, sk, nk["beta"]), PZ.sloj_zn(date, tp, rv, tid, E, E0, z, sk, zn["beta"])
    es_k = PE.sloj_es(date, tp, rv, tid, r["F10"], r["F10_0"], PE.SDVIG_KONTROL, es["p"])
    cep = lambda L: G7.cepochka7(L["E"], L["E0"], c, 1, 1)[0]  # noqa: E731
    F = {"G17d": b["f"], "G18_Nk": PN.primenit(E, E0, c, nk["m"])[0], "G18_Nk_k": PN.primenit(E, E0, c, nk_k["m"])[0], "G18_Zn": PN.primenit(E, E0, c, zn["m"])[0],
         "G18_Zn_k": PN.primenit(E, E0, c, zn_k["m"])[0], "G18_Es": cep(es), "G18_Es_k": cep(es_k)}
    if len(sostav) >= 2:
        F["G18bvg"] = cepochka_sloev(b, lnF1, z, sostav)
    ex = dict(nk_beta=nk["beta_row"], nk_u=nk["u"], zn_beta=zn["beta_row"], zn_z=z, zn_u=zn["u"], es_p=es["p_row"])
    return dict(F=F, ekstra=ex, cols=list(cols), d=b["d"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период, состав) — все варианты на ленте периода."""
    h, per, sostav = zad
    df, cols = G.dannye(h, per)
    return dict(P=G.panel(schitat_h(h, df, cols, kontekst18(), sostav)), cols=list(cols))


def schitat_vse(sostav: tuple = ()) -> tuple:
    """Панели (R: full, T2019 × h; y: Y2026 × h)."""
    zad = [(h, p, sostav) for h in (22, 5, 1) for p in G.PERIODY_ZADACH]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip([(z[0], z[1]) for z in zad], ex.map(zadacha, zad)))
    return {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}, {h: res[(h, "Y2026")] for h in GOR}


def schitat_itog() -> dict:
    """Все панели, решение о принятии, Г18бвг и таблицы с рядами."""
    R, y = schitat_vse()
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    pr = T.reshenie(R, komp)
    R2, y2 = schitat_vse(pr["sostav"]) if len(pr["sostav"]) >= 2 else (None, None)
    T.dobavit_g18(R, y, pr, R2, y2)
    ktx = kontekst18()
    tab, ryady = T.tablicy_vse(R, y, komp, K1.REG, pr, dict(uslovie=PZ.uslovie(), sdvig=PZ.sdvig_korrelyacii(ktx)))
    return dict(tab=tab, ryady=ryady, R=R, y=y, pr=pr)


def zapis_ili_sverka(S: dict, check: bool) -> bool:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in S["tab"].items():
        f = OUT_T / f"{k}.csv"
        if check:
            same = f.exists() and _ravny(v, pd.read_csv(f))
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


def sverka_g17d(S: dict) -> dict:
    """Г17д этого прогона против рядов `krug_17/G17d_*.parquet` (12 рядов; макс. отн. |Δ| f) и против `REZ_AB.csv` круга 17 (строки `G17d`: full, т2019, без 2022 × три горизонта; макс. |Δ| М17); несовпадение строк — бесконечность."""
    d = 0.0
    for k, v in S["ryady"].items():
        if not k.startswith("G17d_"):
            continue
        old = pd.read_parquet(K17_D / f"{k}.parquet")
        if len(old) != len(v) or not (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == v["date"].to_numpy()).all():
            return dict(f=float("inf"), m17=float("inf"))
        d = max(d, float(np.abs(v["f"].to_numpy() / old["f"].to_numpy() - 1).max()))
    a = pd.read_csv(K17_T / "REZ_AB.csv").query("pravilo == 'G17d'").set_index(["h", "period"])["m17"]
    b = S["tab"]["REZ_BVG"].query("pravilo == 'G17d'").set_index(["h", "period"])["m17"]
    return dict(f=d, m17=float(np.abs(b.reindex(a.index).to_numpy() - a.to_numpy()).max()))


def sverka_baza17(h: int = 5, per: str = "T2019") -> float:
    """Г17д этого модуля (`osnova`) против `krug17_a.baza17` (способ «b») на тех же строках: макс. |Δ| f (побитно — 0)."""
    df, cols = G.dannye(h, per)
    ktx = A17.kontekst17()
    return float(np.abs(osnova(df, cols, ktx)["f"] - A17.baza17(df, cols, ktx, "b", {})["f"]).max())


def sverka_rv() -> float:
    """rv строк панели h1 (`PANEL_R7_full_h1`, бумага, цель tp) против хранимой дневной rv (бумага, дата tp): макс. |Δ| (0)."""
    P = G7.pan7("full", 1)
    P = P[P["v_m17"]][["ticker", "tp", "rv"]]
    M = OB._stolbec_matricy(["ticker", "date", "rv"]).rename(columns={"date": "tp", "rv": "rv_m"})
    x = P.merge(M, on=["ticker", "tp"], how="left")
    return float(np.abs(x["rv"] - x["rv_m"]).max()) if x["rv_m"].notna().all() else float("inf")


def podmena18(df: pd.DataFrame, cols, ktx: dict, d) -> tuple:
    """Копии входов для проверки утечки: `krug16_a_utechka.podmena16` (rv со строк tp > d ×3,7, признаки и ряды пула date > d, закрытия > d ×1,9, события и факты после d) плюс цены закрытия основной сессии с датой > d ×1,9 и rv дня с датой > d ×3,7."""
    d2, k2 = U.podmena16(df, cols, ktx, d)
    Z = k2["zn"].copy()
    m = Z["date"].to_numpy("datetime64[ns]") > d
    Z.loc[m, "close"] *= PODMENA_CENA
    Z.loc[m, "rvd"] *= PODMENA_RV
    return d2, k2 | dict(zn=Z)


def utechka(df: pd.DataFrame, cols, ktx: dict, d, h: int, varianty=(("", None), ("_prinud", PRINUD))) -> dict:
    """Макс. |Δ| прогнозов (кроме контроля) и составляющих слоёв на строках date ≤ d при подмене входов после d: должно быть 0. Два варианта: оценка параметров (`utechka`) и принудительные параметры (`utechka_prinud`: слой действует и там, где оценка нейтральна);
    `aktiven_*` — слой действует на проверяемых строках (ряд слоя ≠ Г17д больше 1e-6), `podmena_*` — подмена меняет ряд слоя после d (с суффиксом варианта)."""
    d = np.datetime64(pd.Timestamp(d))
    d2, k2 = podmena18(df, cols, ktx, d)
    ok, out = df["date"].to_numpy("datetime64[ns]") <= d, {}
    for suf, pr in varianty:
        a, b = schitat_h(h, df, cols, ktx, (), pr), schitat_h(h, d2, cols, k2, (), pr)
        out["utechka" + suf] = max(G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok))
        for L, v in (("nk", "G18_Nk"), ("zn", "G18_Zn"), ("es", "G18_Es")):
            out[f"aktiven_{L}{suf}"] = float(np.abs(a["F"][v][ok] / a["F"]["G17d"][ok] - 1).max() > 1e-6)
            out[f"podmena_{L}{suf}"] = float(np.abs(a["F"][v][~ok] - b["F"][v][~ok]).max() > 0)
    return out


def srez(h: int, a: str, b: str) -> tuple:
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


def utechka_data(d: str, gor=(1, 5, 22), ktx=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`) на горизонтах `gor`: `{utechka_h*, aktiven_*_h*, podmena_*_h*}` с суффиксом года."""
    a, b = DATY_UTECHKI[d]
    ktx, out = ktx or kontekst18(), {}
    for h in gor:
        df, cols = srez(h, a, b)
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, ktx, d, h).items()}
    return out


def utechka_real() -> dict:
    out, ktx = {}, kontekst18()
    for d in DATY_UTECHKI:
        out |= utechka_data(d, ktx=ktx)
    return out


def utechka_ok(u: dict) -> bool:
    """Утечка 0; в варианте с принудительными параметрами слои действуют и подмена меняет ряд (кроме Нк на h1 — слой пуст по определению); флаги варианта с оценкой справочные."""
    nuli = all(v == 0.0 for k, v in u.items() if k.startswith("utechka"))
    flagi = [v for k, v in u.items() if k.startswith(("aktiven_", "podmena_")) and "_prinud_" in k and not (k.split("_")[1] == "nk" and "_h1_" in k)]
    return nuli and all(v == 1.0 for v in flagi)


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_itog()
    ok = zapis_ili_sverka(S, check)
    d17 = sverka_g17d(S)
    print(f"Г17д против рядов и REZ_AB круга 17: макс. отн. |Δ| f = {d17['f']:.2e}; макс. |Δ| М17 = {d17['m17']:.2e}")
    ok &= d17["f"] < TOL and d17["m17"] < TOL
    print("принятие слоёв:", "; ".join(f"{T.SLOI[L][0]} — {'ПРИНЯТ' if S['pr'][L]['prinyat'] else 'НЕ ПРИНЯТ'} ({S['pr'][L]['prichina']})" for L in T.SLOI), "| состав Г18бвг:", S["pr"]["sostav"] or "Г17д")
    if check:
        ktx = kontekst18()
        u1 = S["tab"]["USLOVIE_BVG"]
        print(u1.drop(columns="sha256").to_string(index=False))
        usl = bool((u1["strok_paneli"] == u1["strok_s_zakrytiem"]).all() and len(u1) == 17)
        print("УСЛОВИЕ КАРТОЧКИ (цены закрытия основной сессии, 17 бумаг, все строки панели):", "ВЫПОЛНЕНО" if usl else "НЕ ВЫПОЛНЕНО")
        print(S["tab"]["SDVIG_BVG"].to_string(index=False))
        sb, sr = sverka_baza17(), sverka_rv()
        print(f"Г17д модуля против krug17_a.baza17 (h5, т2019): {sb:.1e}; rv панели h1 против хранимой дневной rv: {sr:.1e}")
        ok &= usl and sb == 0.0 and sr == 0.0 and bool(S["tab"]["SDVIG_BVG"].query("sdvig == 0")["maksimum"].iloc[0])
        u = utechka_real()
        print("утечка (подмена rv с tp > d, цен, rv дня, рядов пула, закрытий, событий и фактов с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= utechka_ok(u)
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""Круг 19, часть В (К22, Z40): относительный множитель состояний — слои Псо, Осо, Обо (`pravila_otn`) каждый отдельно поверх Г18д; Г19в — Г18д с принятыми слоями (принят никто — Г19в = Г18д).

`python3 -m models_v2.gl3v.gibrid.krug19_v` — считает и пишет `docs/plany/gibrid/krug_19/*_V.csv`, `POPYTKI_k19v.csv`, `OTKRYTIYA_k19v.csv` и ряды в `data/regen/gl3v_gibrid/krug_19/v/` (Г18д, три слоя, Г19в × full, T2019, Y2026, пул 2026 × три горизонта).
`--check` — пересчитывает и сверяет с записанным (ничего не пишет): Г18д — с рядами круга 18 (до 1e-9), Г7д — с кругом 13, утечка на настоящих рядах (13.09.2019, 24.01.2022, 15.04.2025), слой без ячейки = Г18д побитно; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г18д, слоёв и Г19в из записанных таблиц. Состояния — как у исходных слоёв (Пс: `pravila_ps`, ряд h1 Г7д; Ос: `pravila_os`; Об: `pravila_ob`, `obem`); цепочка: ансамбль → слой (множитель на Э и Э⁰) → ДК и В4 (`krug7_g7.cepochka7`).
Контроли — как у исходных слоёв (даты скачков, даты общих скачков, признак объёма — сдвиг на 250). Выбранные чтения — `GATES_Z40.md`. Пометка чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug7_g7 as G7, krug14_g14 as G14, krug16_a as G, krug16_a_utechka as U, krug17_a as A, krug18_a as A18, krug19_v_tabl as T, obem as OB
from . import pravila_l as PL, pravila_ob as PB, pravila_os as OS, pravila_otn as PO, pravila_ps as PPS, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_19/v"
K18_D = puti.REPO / "data/regen/gl3v_gibrid/krug_18/a"
TOL, PORYADOK, PERIODY_ZADACH = 1e-9, T.PORYADOK, G.PERIODY_ZADACH
DATY_UTECHKI = G14.DATY_UTECHKI
SLOJ_FN = {"Pso": PO.sloj_pso, "Oso": PO.sloj_oso, "Obo": PO.sloj_obo}
ISH_FN = {"Pso": lambda *a: PPS.sloj_yacheek(*a), "Oso": lambda *a: OS.sloj_os(*a), "Obo": lambda *a: PB.sloj_ob(*a)}  # исходные слои (множители на той же основе, для таблицы YACHEJKI_V)
EKSTRA = ("m", "n", "yach", "chisl", "znam")


def sostoyaniya(d: pd.DataFrame, c: dict, H: pd.DataFrame, P: pd.DataFrame) -> dict:
    """Ячейки слоёв (настоящие и контрольные: сдвиг на 250) и число известных дат строки: {`Pso`, `Pso_k`, `Oso`, `Oso_k`, `Obo`, `Obo_k`, `nk`}."""
    tid, date, tp, rv = c["a"]
    tick, sk, cb, cal = d["ticker"].to_numpy(), PPS.skachki(H), PPS.kalendari(H), PPS.kalendar_obshchij(H)
    obsch = OS.obshchie_skachki(sk)
    _, dj, nk = PL.kalendar(date, tp)
    y = {"nk": nk[dj]}
    for suf, s, kon in (("", 0, False), ("_k", PPS.SDVIG_KONTROL, True)):
        y["Pso" + suf] = PPS.yach_ps(PPS.chislo_dat(tick, date, sk, cb, s))
        y["Oso" + suf] = OS.yach_os(OS.sostoyanie(date, obsch, cal, s))
        y["Obo" + suf] = PB.yacheiki(tick, date, P, kon)
    return y


def cepochka19(x: dict, sostav=(), kontrol=None) -> tuple:
    """Прогноз цепочки: слои `sostav` ⊆ (Псо, Осо, Обо) по порядку (множитель на Э и Э⁰), затем ДК и В4; `kontrol` — слой, чьё состояние контрольное. Возвращает (прогноз, составляющие слоя, если он один)."""
    c, E, E0, ex = x["c"], x["E"], x["E0"], {}
    tid, date, tp, rv = c["a"]
    for L in sostav:
        r = SLOJ_FN[L](date, tp, rv, tid, E, E0, x["y"][L + ("_k" if kontrol == L else "")], c["gap"], c["ex"], *((x["y"]["nk"],) if L == "Oso" else ()))
        E, E0, ex = r["E"], r["E0"], {f"{L.lower()}_{k}": r[k] for k in EKSTRA}
    return (x["f18"] if not sostav else G7.cepochka7(E, E0, c, 1, 1)[0]), (ex if len(sostav) == 1 and kontrol is None else {})


def spisok() -> dict:
    """Варианты поверх Г18д на горизонте: имя → (состав, контроль); `G7d` — Г7д, `G18d` — основа."""
    V = {"G7d": ((), None), "G18d": ((), None)}
    for L in PORYADOK:
        V[f"G19v_{L.lower()}"], V[f"G19v_{L.lower()}_k"] = ((L,), None), ((L,), L)
    return V


def schitat_h(h: int, df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, P: pd.DataFrame, spec: dict | None = None) -> dict:
    """Варианты `spec` (по умолчанию — `spisok`) на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, составляющие слоёв отдельно (`pso_*`, `oso_*`, `obo_*`, в том числе `*_m_ish` — множитель исходного слоя на той же основе)."""
    kesh = {}
    b = A.baza17(df, cols, ktx, "b", kesh)
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], f18=b["f"], y=sostoyaniya(b["d"], b["c"], H, P))
    F, ex = {}, {}
    for imya, (sost, kon) in (spec or spisok()).items():
        F[imya], e = (A.baza17(df, cols, ktx, "a", kesh)["f"], {}) if imya == "G7d" else cepochka19(x, sost, kon)
        ex |= e
    if spec is None:
        tid, date, tp, rv = x["c"]["a"]
        for L in PORYADOK:
            ex[f"{L.lower()}_m_ish"] = ISH_FN[L](date, tp, rv, tid, x["E"], x["E0"], x["y"][L], x["c"]["gap"], x["c"]["ex"], *((x["y"]["nk"],) if L == "Oso" else ()))["m"]
    return dict(F=F, ekstra=ex | dict(nk_izv=x["y"]["nk"]), cols=list(cols), d=b["d"])


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: (h, период, признак объёма, состав или None) — все варианты на ленте периода; состав — только Г19в этим составом."""
    h, per, P, sost = zad
    df, cols = G.dannye(h, per)
    r = schitat_h(h, df, cols, A18.kontekst18(), G14.istochnik_h1(per), P, None if sost is None else {"G19v": (sost, None)})
    return dict(P=G.panel(r), cols=r["cols"])


def aliasy(Pn: pd.DataFrame, sost: tuple, P2: pd.DataFrame | None) -> None:
    """Столбец `f_G19v`: второй проход `P2` (принято больше одного слоя), единственный принятый слой или Г18д."""
    if P2 is not None:
        if len(P2) != len(Pn) or not (Pn["ticker"].to_numpy() == P2["ticker"].to_numpy()).all() or not (Pn["date"].to_numpy() == P2["date"].to_numpy()).all():
            raise ValueError("строки второго прохода не совпали с первым")
        Pn["f_G19v"] = P2["f_G19v"].to_numpy()
    else:
        Pn["f_G19v"] = Pn[f"f_G19v_{sost[0].lower()}" if sost else "f_G18d"].to_numpy()


def schitat_vse() -> dict:
    P = OB.priznak(OB.dnevnoj_obem())
    zad = [(h, p, P, None) for h in (22, 5, 1) for p in PERIODY_ZADACH]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip([(z[0], z[1]) for z in zad], ex.map(zadacha, zad)))
        R = {per: {h: res[(h, per)] for h in GOR} for per in ("full", "T2019")}
        y = {h: res[(h, "Y2026")] for h in GOR}
        full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
        komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
        dec = T.reshenie({h: R["full"][h]["P"] for h in GOR}, {h: R["T2019"][h]["P"] for h in GOR}, komp)
        sost = dec["sost"]
        z2 = [(h, p, P, sost) for h in (22, 5, 1) for p in PERIODY_ZADACH] if len(sost) > 1 else []
        r2 = dict(zip([(z[0], z[1]) for z in z2], ex.map(zadacha, z2)))
    for per, h in [(p, h) for p in ("full", "T2019") for h in GOR] + [("Y2026", h) for h in GOR]:
        Q = (R[per] if per != "Y2026" else y)[h]
        aliasy(Q["P"], sost, r2[(h, per)]["P"] if r2 else None)
    tab, ryady, pr = T.tablicy_vse(R, y, komp, K1.REG, dec)
    return dict(tab=tab, ryady=ryady, R=R, y=y, dec=pr, priznak=P)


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


def sverka_g18d(S: dict) -> float:
    """Г18д этого прогона против рядов круга 18 `G18d_*` (12 рядов: full, T2019, Y2026, пул 2026 × три горизонта): макс. отн. |Δ| f; несовпадение строк — бесконечность."""
    d = 0.0
    for k, v in S["ryady"].items():
        if not k.startswith("G18d_"):
            continue
        old = pd.read_parquet(K18_D / f"{k}.parquet")
        if len(old) != len(v) or not (old["ticker"].to_numpy() == v["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == v["date"].to_numpy()).all():
            return float("inf")
        d = max(d, float(np.abs(v["f"].to_numpy() / old["f"].to_numpy() - 1).max()))
    return d


def podmena19(df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, V: pd.DataFrame, d) -> tuple:
    """Копии входов для проверки утечки: лента, контекст и факты — `krug16_a_utechka.podmena16` (rv со строк tp > d ×3,7; признаки, ряды пула, закрытия, события и факты после d); ряд h1 — rv со строк tp > d ×3,7, f со строк date > d ×1,7; объём с датой > d ×3,7."""
    d2, k2 = U.podmena16(df, cols, ktx, d)
    H2 = H.copy()
    H2.loc[H2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    H2.loc[H2["date"].to_numpy("datetime64[ns]") > d, "f"] *= 1.7
    return d2, k2, H2, OB.podmenit_posle(V, d)


def utechka(df: pd.DataFrame, cols, ktx: dict, H: pd.DataFrame, V: pd.DataFrame, d, h: int) -> dict:
    """Макс. |Δ| прогнозов вариантов (кроме контролей) и составляющих слоёв на строках date ≤ d при подмене входов после d: должно быть 0; `aktiven_<слой>` — слой действует на проверяемых строках (ряд слоя ≠ Г18д), `aktiven_podmena_<слой>` — подмена меняет прогноз слоя после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = schitat_h(h, df, cols, ktx, H, OB.priznak(V))
    d2, k2, H2, V2 = podmena19(df, cols, ktx, H, V, d)
    b = schitat_h(h, d2, cols, k2, H2, OB.priznak(V2))
    ok = df["date"].to_numpy("datetime64[ns]") <= d
    out = dict(utechka=max(G14.razlichie(a["F"], b["F"], ok), G14.razlichie(a["ekstra"], b["ekstra"], ok)))
    for L in PORYADOK:
        n = f"G19v_{L.lower()}"
        out[f"aktiven_{L.lower()}"] = float(np.abs(a["F"][n][ok] / a["F"]["G18d"][ok] - 1).max() > 1e-6)
        out[f"aktiven_podmena_{L.lower()}"] = float(np.abs(a["F"][n][~ok] - b["F"][n][~ok]).max() > 0)
    return out


def srez(h: int, a: str, b: str) -> tuple:
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


def utechka_data(d: str, gor=(1, 5, 22), V=None, ktx=None) -> dict:
    """Утечка на настоящих рядах в окне вокруг даты `d` (`DATY_UTECHKI`) на горизонтах `gor`: `{utechka_h*, aktiven_*_h*}`."""
    a, b = DATY_UTECHKI[d]
    V, ktx, H, out = OB.dnevnoj_obem() if V is None else V, ktx or A18.kontekst18(), G14.istochnik_h1("full"), {}
    for h in gor:
        df, cols = srez(h, a, b)
        out |= {f"{k}_h{h}_{d[:4]}": v for k, v in utechka(df, cols, ktx, H, V, d, h).items()}
    return out


def utechka_real() -> dict:
    out, V, ktx = {}, OB.dnevnoj_obem(), A18.kontekst18()
    for d in DATY_UTECHKI:
        out |= utechka_data(d, V=V, ktx=ktx)
    return out


def sloj_bez_yachejki(h: int = 5, per: str = "T2019") -> float:
    """Макс. |Δ| прогнозов трёх слоёв против Г18д при пустых ячейках (состояния обнулены): 0 (побитно)."""
    df, cols = G.dannye(h, per)
    kesh, ktx = {}, A18.kontekst18()
    b = A.baza17(df, cols, ktx, "b", kesh)
    x = dict(c=b["c"], E=b["E"], E0=b["E0"], f18=b["f"], y={k: np.zeros(len(df), int) for k in ("Pso", "Oso", "Obo")} | dict(nk=np.full(len(df), 999)))
    return float(max(np.abs(cepochka19(x, (L,))[0] - b["f"]).max() for L in PORYADOK))


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_vse()
    ok = zapis_ili_sverka(S, check)
    d7 = A.sverka_g7d(S["R"], S["y"])
    d18 = sverka_g18d(S)
    print(f"Г7д против рядов и REZ круга 13: макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}; Г18д против рядов круга 18 (12 рядов): макс. отн. |Δ| f = {d18:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL and d18 < TOL
    for L, p in S["dec"]["pr"].items():
        print(f"принятие {L}:", "ПРИНЯТ" if p["prinyat"] else "НЕ ПРИНЯТ", "—", p["prichina"])
    print("Г19в:", S["dec"]["g19v"])
    if check:
        z = sloj_bez_yachejki()
        u = utechka_real()
        print(f"слои без ячейки против Г18д (h5, т2019): {z:.1e}")
        print("утечка (подмена rv с tp > d, признаков, рядов пула, закрытий, событий, фактов, ряда h1 и объёма с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= z == 0.0 and all(v == 0.0 for k, v in u.items() if k.startswith("utechka")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

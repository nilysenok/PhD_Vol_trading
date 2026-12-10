"""Пакет Г28: реальные веса Г25а и фиксированное слагаемое Др."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import metr, paket_dannye as PD
from . import paket_k18 as K18, paket_k19 as K19, paket_k21 as K21, puti
from .krug25_core import basis
from .krug28_core import expected_term

NAME = "G28"
REG = puti.REPO / "docs/plany/gibrid"
K28 = REG / "krug_28"
SPEC = dict(
    krug=28, panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
    rez=K28 / "REZ.csv", pravilo="G28a", znach="G28a", ryad_kruga="G28a",
    period2026=REG / "paket/G28/PERIOD_2026_REF.csv",
    extra=("krug_28/ZNACH.csv", "krug_28/RESHENIE.csv", "krug_28/VKLAD.csv",
           "paket/G21/VKLAD_KOMPONENT.csv"),
    otchet=REG / "paket/G28/OTCHET_PAKET.md", opredelenie="## Определение",
    dividendy=True, rasshirennyj=True, shirina=True,
    otvet="Статус: **разработка**. Г28 = Г25а + фиксированное Др на h22.",
    ogovorki=(
        "- LightGBM h22 с дивидендным сигналом остаётся закрытой моделью для "
        "сравнения. В пул Г28 на h22 входит только её версия без этого сигнала "
        "при наличии ряда.",
        "- Др на h22 воспроизводит слагаемое Г21р. Во вкладах прочих "
        "слоёв и компонент оно фиксировано.",
        "- Семейства отбирались по full и тесту 2019. Полная независимая "
        "проверка с обучением на 2014–2017 и валидацией 2018 остаётся открытой.",
    ),
)


def anchors(cols) -> tuple:
    return tuple(c for c in ("f_harj", "f_lgbm_bs", "f_xgb") if c in cols)


@lru_cache(maxsize=3)
def dannye28(per: str) -> tuple:
    """Рассчитать замороженное Др до сужения пула и абляций."""
    df, cols = K21.dannye(22, per)
    f0 = K21.cepochka(df, cols, 22, "G21")[0]
    param = K19.sloj_dr(df, df["dr_c"])
    term = expected_term(f0, f0 + param["term"])
    return df.drop(columns="f_lgbm").assign(
        dr_term_frozen=term, dr_g2_frozen=param["g2"],
        dr_phat_frozen=param["phat"], dr_n_ev_frozen=param["n_ev"],
    ), tuple(c for c in cols if c != "f_lgbm")


def dannye(h: int, per: str) -> tuple:
    if h != 22:
        return K21.dannye(h, per)
    df, cols = dannye28(per)
    return df, list(cols)


def cepochka(df, cols, h: int) -> tuple:
    if h != 22:
        return K21.cepochka(df, cols, h, "G21")
    with basis(anchors(cols)):
        f0, r, c, ex = K21.cepochka(df, cols, h, "G21")
    params = {f"dr_{key}": df[f"dr_{key}_frozen"].to_numpy()
              for key in ("term", "g2", "phat", "n_ev")}
    return f0 + params["dr_term"], r, c, ex | params | {"g25a": f0}


def sloi(df, cols, f, r, c, ex, h: int) -> dict:
    if h != 22:
        return K21.sloi(df, cols, f, r, c, ex, h, "G21")
    f0, term = ex["g25a"], ex["dr_term"]
    with basis(anchors(cols)):
        variants = K21.sloi(df, cols, f0, r, c, ex, h, "G21")
    return (
        {key: value + term for key, value in variants.items()}
        | {"Др": f0}
        | K18.chasti("Др", f, f0, term > 0)
    )


def mnozhiteli(df, c, r, ex, h: int):
    name = "G21r" if h == 22 else "G21"
    return K21.mnozhiteli(df, c, r, ex, h, name)


def gruppy(df, f, variants, ex, per):
    return K19.gruppy(df, f, variants["Др"], ex["dr_term"], per) if "Др" in variants else {}


def zapis() -> dict:
    return dict(
        periody=K21.zapis("G21")["periody"], dannye=dannye, cepochka=cepochka,
        sloi=sloi, mnozh=mnozhiteli, gruppy=gruppy, dop=K21.po_godam_og,
        ne_vhodit=lambda h: K21.ne_vhodit(h, "G21") + (("Др",) if h != 22 else ()),
    )



def gotovye_komponenty(jobs) -> list:
    """На неизменных h1/h5 брать уже проверенные абляции Г21."""
    table = pd.read_csv(REG / "paket/G21/VKLAD_KOMPONENT.csv")
    table = table[table["vid"].isin(("komponenta", "gruppa"))].set_index(
        ["h", "imya", "period"], verify_integrity=True
    )
    out = []
    cuts = {"full": ("full", "full_bez2022"), "T2019": ("T2019",),
            "Y2026": ("full2026", "2026_yan_fev")}
    for _, _, period, h, name in jobs:
        out.append(dict(per=period, h=h, imya=name,
                        m17={p: table.loc[(h, name, p), "m17_bez"] for p in cuts[period]}))
    return out



def podgotovit() -> None:
    """Отдельный вход пакета с потерей QLIKE, требуемой общим форматом."""
    source = puti.REPO / "data/regen/gl3v_gibrid/krug_28"
    target = source.parent / "paket/G28/vhod"
    target.mkdir(parents=True, exist_ok=True)
    hashes = []
    for period in PD.PERIODY:
        for h in PD.GOR:
            name = f"G28_{period}_h{h}.parquet"
            path = source / name
            frame = pd.read_parquet(
                path, columns=["ticker", "date", "tp", "f", "rv"],
                filters=[("date", "<=", PD.GRANICA), ("tp", "<=", PD.GRANICA)],
            )
            frame.assign(loss=metr.qlike(frame["f"], frame["rv"])).to_parquet(
                target / name, index=False
            )
            hashes.append(f"{PD.sha256(path)}  krug_28/{name}")
    (target / "SOURCE_SHA256SUMS.txt").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    podgotovit()

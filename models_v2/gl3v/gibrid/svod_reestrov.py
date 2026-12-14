"""Свод реестров попыток и открытий (Z06, лист Г): дописывает в общие `docs/plany/gibrid/POPYTKI.csv` и `OTKRYTIYA.csv` строки листов круга 2 и круга 3.

`python3 -m models_v2.gl3v.gibrid.svod_reestrov` — листы по порядку pul (К02), kalibr (К03), sved (К04), g3 (К05), e (К06), k4 (К07), k5 (К08), k6 (К09), k7 (К10), k8 (К11), k9 (К12), k10 (К13), k11 (К14), k12 (К15), k13 (К16), k14 (К17), k15 (К18); лист берётся, если есть его `OTCHET.md`,
`POPYTKI_<лист>.csv` и `OTKRYTIYA_<лист>.csv`; иначе остаётся на следующий запуск. Только добавление: существующие строки не меняются (запись в конец файла), лист,
чья карточка уже есть в `POPYTKI.csv`, не дублируется (его строки сверяются с листом, расхождение — в выводе). Нумерация сквозная; нарастающий счёт открытий
(пара «правило × срез» — full и T2019; число — пара × горизонт) пересчитывается от последней строки общего файла: локальные счёты листов не переносятся.
`--check` ничего не пишет: rc 0, если все готовые листы уже в общих файлах и совпали.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import puti

REG = puti.REPO / "docs/plany/gibrid"
LISTY = (("pul", "krug_2/pul", "K02"), ("kalibr", "krug_2/kalibr", "K03"), ("sved", "krug_2/sved", "K04"), ("g3", "krug_3/g3", "K05"), ("e", "krug_3/e", "K06"), ("k4", "krug_4", "K07"))
LISTY_POZDNIE = (("k5", "krug_5", "K08"),)  # листы после круга 4; LISTY не меняется (тест круга 4 берёт LISTY[-1]); порядок свода — LISTY_VSE
LISTY_VSE = LISTY + LISTY_POZDNIE
LISTY_POZDNIE_6 = (("k6", "krug_6", "K09"),)  # листы после круга 5; LISTY_VSE не меняется (тест круга 5 берёт LISTY_VSE[-1]); порядок свода по умолчанию — LISTY_ITOG
LISTY_ITOG = LISTY_VSE + LISTY_POZDNIE_6
LISTY_POZDNIE_7 = (("k7", "krug_7", "K10"),)  # листы после круга 6; LISTY_ITOG не меняется (тест круга 6 берёт LISTY_ITOG[-1]); порядок свода по умолчанию — LISTY_ITOG7
LISTY_ITOG7 = LISTY_ITOG + LISTY_POZDNIE_7
LISTY_POZDNIE_8 = (("k8", "krug_8", "K11"),)  # листы после круга 7; LISTY_ITOG7 не меняется (тест круга 7 берёт LISTY_ITOG7[-1]); порядок свода по умолчанию — LISTY_ITOG8
LISTY_ITOG8 = LISTY_ITOG7 + LISTY_POZDNIE_8
LISTY_POZDNIE_9 = (("k9", "krug_9", "K12"),)  # листы после круга 8; LISTY_ITOG8 не меняется (тест круга 8 берёт LISTY_ITOG8[-1]); порядок свода по умолчанию — LISTY_ITOG9
LISTY_ITOG9 = LISTY_ITOG8 + LISTY_POZDNIE_9
LISTY_POZDNIE_10 = (("k10", "krug_10", "K13"),)  # листы после круга 9; LISTY_ITOG9 не меняется (тест круга 9 берёт LISTY_ITOG9[-1]); порядок свода по умолчанию — LISTY_ITOG10
LISTY_ITOG10 = LISTY_ITOG9 + LISTY_POZDNIE_10
LISTY_POZDNIE_11 = (("k11", "krug_11", "K14"),)  # листы после круга 10; LISTY_ITOG10 не меняется (тест круга 10 берёт LISTY_ITOG10[-1]); порядок свода по умолчанию — LISTY_ITOG11
LISTY_ITOG11 = LISTY_ITOG10 + LISTY_POZDNIE_11
LISTY_POZDNIE_12 = (("k12", "krug_12", "K15"),)  # листы после круга 11; LISTY_ITOG11 не меняется (тест круга 11 берёт LISTY_ITOG11[-1]); порядок свода по умолчанию — LISTY_ITOG12
LISTY_ITOG12 = LISTY_ITOG11 + LISTY_POZDNIE_12
LISTY_POZDNIE_13 = (("k13", "krug_13", "K16"),)  # листы после круга 12; LISTY_ITOG12 не меняется (тест круга 12 берёт LISTY_ITOG12[-1]); порядок свода по умолчанию — LISTY_ITOG13
LISTY_ITOG13 = LISTY_ITOG12 + LISTY_POZDNIE_13
LISTY_POZDNIE_14 = (("k14", "krug_14", "K17"),)  # листы после круга 13; LISTY_ITOG13 не меняется (тест круга 13 берёт LISTY_ITOG13[-1]); порядок свода по умолчанию — LISTY_ITOG14
LISTY_ITOG14 = LISTY_ITOG13 + LISTY_POZDNIE_14
LISTY_POZDNIE_15 = (("k15", "krug_15", "K18"),)  # листы после круга 14; LISTY_ITOG14 не меняется (тест круга 14 берёт LISTY_ITOG14[-1]); порядок свода по умолчанию — LISTY_ITOG15
LISTY_ITOG15 = LISTY_ITOG14 + LISTY_POZDNIE_15
LISTY_POZDNIE_16B = (("k16b", "krug_16", "K19B"),)  # круг 16, часть Б (Z28): свой отчёт `OTCHET_B.md` (в `krug_16` рядом — отчёт части А); LISTY_ITOG15 не меняется; порядок свода по умолчанию — LISTY_ITOG16B
LISTY_ITOG16B = LISTY_ITOG15 + LISTY_POZDNIE_16B
LISTY_POZDNIE_16A = (("k16a", "krug_16", "K19A"),)  # круг 16, часть А (Z29): свой отчёт `OTCHET_A.md`; порядок — после части Б; LISTY_ITOG16B и умолчание `svod` не меняются (тест части Б); `main` берёт LISTY_ITOG16A
LISTY_ITOG16A = LISTY_ITOG16B + LISTY_POZDNIE_16A
LISTY_POZDNIE_17V = (("k17v", "krug_17", "K20V"),)  # круг 17, часть В (Z32): свой отчёт `OTCHET_V.md`; LISTY_ITOG16A и умолчание `svod` не меняются (тест части А); `main` берёт LISTY_ITOG17V
LISTY_ITOG17V = LISTY_ITOG16A + LISTY_POZDNIE_17V
LISTY_POZDNIE_17AB = (("k17ab", "krug_17", "K20AB"),)  # круг 17, части А и Б (Z33): свой отчёт `OTCHET_AB.md`; LISTY_ITOG17V и умолчание `svod` не меняются (тесты частей А и В); `main` берёт LISTY_ITOG17AB
LISTY_ITOG17AB = LISTY_ITOG17V + LISTY_POZDNIE_17AB
LISTY_POZDNIE_18A = (("k18a", "krug_18", "K21A"),)  # круг 18, часть А (Z36): свой отчёт `OTCHET_A.md`; LISTY_ITOG17AB и умолчание `svod` не меняются (тест части А круга 17); порядок — после круга 17
LISTY_POZDNIE_18BVG = (("k18bvg", "krug_18", "K21BVG"),)  # круг 18, части Б–Г (Z37): свой отчёт `OTCHET_BVG.md`; лист берётся, когда есть отчёт и оба реестра (иначе «нет файлов» — остаётся на следующий запуск)
LISTY_ITOG18 = LISTY_ITOG17AB + LISTY_POZDNIE_18A + LISTY_POZDNIE_18BVG
LISTY_POZDNIE_19V = (("k19v", "krug_19", "K22V"),)  # круг 19, часть В (Z40): свой отчёт `OTCHET_V.md`; LISTY_ITOG18 не меняется; `main` берёт LISTY_ITOG19V
LISTY_ITOG19V = LISTY_ITOG18 + LISTY_POZDNIE_19V
LISTY_POZDNIE_19AB = (("k19ab", "krug_19", "K22AB"), ("k19ab2", "krug_19", "K22AB2"))  # круг 19, части А и Б (Z42): отчёт `OTCHET_AB.md`; лист `k19ab2` (второй проход фактов) берётся, когда его реестры записаны; LISTY_ITOG19V не меняется; `main` берёт LISTY_ITOG19AB
LISTY_ITOG19AB = LISTY_ITOG19V + LISTY_POZDNIE_19AB
LISTY_POZDNIE_20A = (("k20a", "krug_20", "K23A"),)  # круг 20, часть А (Z45): свой отчёт `OTCHET_A.md`; LISTY_ITOG19AB не меняется (тест круга 19); `main` берёт LISTY_ITOG20A
LISTY_ITOG20A = LISTY_ITOG19AB + LISTY_POZDNIE_20A
LISTY_POZDNIE_20BVG = (("k20bvg", "krug_20", "K23BVG"),)  # круг 20, части Б–Г (Z46): свой отчёт `OTCHET_BVG.md`; LISTY_ITOG20A не меняется (тест части А); `main` берёт LISTY_ITOG20BVG
LISTY_ITOG20BVG = LISTY_ITOG20A + LISTY_POZDNIE_20BVG
LISTY_POZDNIE_21 = (("k21", "krug_21", "K24"),)  # круг 21 (Z48): отчёт `OTCHET.md`; LISTY_ITOG20BVG не меняется (тест круга 20); `main` берёт LISTY_ITOG21
LISTY_ITOG21 = LISTY_ITOG20BVG + LISTY_POZDNIE_21
LISTY_POZDNIE_22 = (("k22", "krug_22", "K25"),)  # круг 22 (Z49): отчёт `OTCHET.md`; LISTY_ITOG21 не меняется (тест круга 21); `main` берёт LISTY_ITOG22
LISTY_ITOG22 = LISTY_ITOG21 + LISTY_POZDNIE_22
LISTY_ITOG24 = LISTY_ITOG22 + (("k23", "krug_23", "K26"), ("k24", "krug_24", "K27"))
LISTY_ITOG26 = LISTY_ITOG24 + (("k25", "krug_25", "K28"), ("k26", "krug_26", "K29"))
LISTY_ITOG29 = LISTY_ITOG26 + (
    ("k27", "krug_27", "K30"), ("k28", "krug_28", "K31"), ("k29", "krug_29", "K32"),
)
LISTY_ITOG31 = LISTY_ITOG29 + (("k30", "krug_30", "K33"), ("k31", "krug_31", "K34"))
LISTY_ITOG32 = LISTY_ITOG31 + (("k32", "krug_32", "K35"),)
LISTY_ITOG35 = LISTY_ITOG32 + (("k30r", "krug_30/recovery", "K33R"), ("k33", "krug_33", "K36"), ("k34", "krug_34", "K37"), ("k35", "krug_35", "K38"))
LISTY_ITOG38 = LISTY_ITOG35 + (("k36", "krug_36", "K39"), ("k37", "krug_37", "K40"), ("k38", "krug_38", "K41"), ("k36ext", "krug_36/extension", "K39E"), ("k37ext", "krug_37/extension", "K40E"), ("k38ext", "krug_38/extension", "K41E"), ("k38control", "krug_38/control", "K41C"))
LISTY_ITOG41 = LISTY_ITOG38 + (("k39", "krug_39", "K42"), ("k40", "krug_40", "K43"), ("k41", "krug_41", "K44"))
LISTY_ITOG44 = LISTY_ITOG41 + (("k42", "krug_42", "K45"), ("k43", "krug_43", "K46"), ("k44", "krug_44", "K47"))
LISTY_ITOG47 = LISTY_ITOG44 + (("k45", "krug_45", "K48"), ("k46", "krug_46", "K49"), ("k47", "krug_47", "K50"))
LISTY_ITOG50 = LISTY_ITOG47 + (("k48", "krug_48", "K51"), ("k49", "krug_49", "K52"), ("k50", "krug_50", "K53"))
LISTY_ITOG53 = LISTY_ITOG50 + (("k51", "krug_51", "K54"), ("k52", "krug_52", "K55"), ("k53", "krug_53", "K56"))
LISTY_ITOG54 = LISTY_ITOG53 + (("k54", "krug_54", "K57"),)
LISTY_ITOG56 = LISTY_ITOG54 + (("k55", "krug_55", "K58"), ("k56", "krug_56", "K59"))
LISTY_ITOG59 = LISTY_ITOG56 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(57, 60))
LISTY_ITOG62 = LISTY_ITOG59 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(60,63))
LISTY_ITOG65 = LISTY_ITOG62 + tuple(
    entry for i in range(63, 66) for entry in (
        (f"k{i}", f"krug_{i}", f"K{i+3}"),
        (f"k{i}control", f"krug_{i}/control", f"K{i+3}C")))
LISTY_ITOG68 = LISTY_ITOG65 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(66, 69))
LISTY_ITOG83 = LISTY_ITOG68 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(69,84))
LISTY_ITOG86 = LISTY_ITOG83 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(84,87))
LISTY_ITOG89 = LISTY_ITOG86 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(87,90))
LISTY_ITOG92 = LISTY_ITOG89 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(90,93))
LISTY_ITOG95 = LISTY_ITOG92 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(93,96))
LISTY_ITOG98 = LISTY_ITOG95 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(96,99))
LISTY_ITOG101 = LISTY_ITOG98 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(99,102))
LISTY_ITOG104 = LISTY_ITOG101 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(102,105))
LISTY_ITOG107 = LISTY_ITOG104 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(105,108))
LISTY_ITOG110 = LISTY_ITOG107 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(108,111))
LISTY_ITOG113 = LISTY_ITOG110 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(111,114))
LISTY_ITOG116 = LISTY_ITOG113 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(114,117))
LISTY_ITOG119 = LISTY_ITOG116 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(117,120))
LISTY_ITOG122 = LISTY_ITOG119 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(120,123))
LISTY_ITOG125 = LISTY_ITOG122 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(123,126))
LISTY_ITOG128 = LISTY_ITOG125 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(126,129))
LISTY_ITOG131 = LISTY_ITOG128 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(129,132))
LISTY_ITOG134 = LISTY_ITOG131 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(132,135))
LISTY_ITOG137 = LISTY_ITOG134 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(135,138))
LISTY_ITOG140 = LISTY_ITOG137 + tuple((f"k{i}", f"krug_{i}", f"K{i+3}") for i in range(138,141))
OTCHET_LISTA = {"k16b": "OTCHET_B.md", "k16a": "OTCHET_A.md", "k17v": "OTCHET_V.md", "k17ab": "OTCHET_AB.md", "k18a": "OTCHET_A.md", "k18bvg": "OTCHET_BVG.md", "k19v": "OTCHET_V.md", "k19ab": "OTCHET_AB.md", "k19ab2": "OTCHET_AB.md", "k20a": "OTCHET_A.md", "k20bvg": "OTCHET_BVG.md"}  # листы с отчётом не под именем `OTCHET.md`
POP_COLS = ["nomer", "krug", "kartochka", "pravilo", "gorizont", "period", "m17", "pometka"]
OTK_COLS = ["nomer", "krug", "pravilo", "vid", "period", "gorizont", "nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]
SRAVN = ["krug", "pravilo", "gorizont", "period"]


def fajly_lista(reg, imya: str, rel: str):
    d = reg / rel
    return d / OTCHET_LISTA.get(imya, "OTCHET.md"), d / f"POPYTKI_{imya}.csv", d / f"OTKRYTIYA_{imya}.csv"


def novye_otkrytiya(sheet_otk: pd.DataFrame, pop_do: pd.DataFrame, otk_do: pd.DataFrame) -> pd.DataFrame:
    """Строки открытий листа со сквозной нумерацией и счётом, продолженным от последней строки общего файла (`otk_do`); пары «правило × срез» — как в `pop_do` и в строках листа."""
    k = pop_do[pop_do["period"].isin(["full", "T2019"])]
    seen = set(zip(k["pravilo"], k["period"]))
    last = otk_do.iloc[-1] if len(otk_do) else dict(nakop_pary_full=0, nakop_pary_T2019=0, nakop_chisla_full=0, nakop_chisla_T2019=0, nomer=0)
    n = {"full": int(last["nakop_pary_full"]), "T2019": int(last["nakop_pary_T2019"])}
    ch = {"full": int(last["nakop_chisla_full"]), "T2019": int(last["nakop_chisla_T2019"])}
    start, rows = int(last["nomer"]) if len(otk_do) else 0, []
    for r in sheet_otk.itertuples():
        if r.period not in n:
            raise ValueError(f"срез {r.period!r} в открытиях: допустимы full и T2019")
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        rows.append(dict(nomer=start + len(rows) + 1, krug=r.krug, pravilo=r.pravilo, vid=r.vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"],
                         nakop_pary_T2019=n["T2019"], nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"]))
    return pd.DataFrame(rows, columns=OTK_COLS)


def sovpadaet(sheet: pd.DataFrame, pop: pd.DataFrame, kart: str) -> bool:
    """Строки листа уже в общем реестре: тот же порядок, ключи и m17 (до 1e-12)."""
    mine = pop[pop["kartochka"] == kart].reset_index(drop=True)
    if len(mine) != len(sheet) or not (mine[SRAVN].astype(str).to_numpy() == sheet[SRAVN].astype(str).to_numpy()).all():
        return False
    return bool(np.allclose(mine["m17"].to_numpy(float), sheet["m17"].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True))


def dopisat(path, df: pd.DataFrame) -> None:
    """Строки в конец файла (существующие байты не трогаются)."""
    txt = path.read_bytes()
    if txt and not txt.endswith(b"\n"):
        with open(path, "ab") as f:
            f.write(b"\n")
    df.to_csv(path, mode="a", header=False, index=False)


def svod(reg=REG, listy=LISTY_ITOG16B, zapis: bool = True) -> dict:
    """Дописывает готовые листы; возвращает состояние каждого: «добавлен», «уже есть», «РАСХОДИТСЯ», «нет файлов»."""
    pop, otk = pd.read_csv(reg / "POPYTKI.csv"), pd.read_csv(reg / "OTKRYTIYA.csv")
    if list(pop.columns) != POP_COLS or list(otk.columns) != OTK_COLS:
        raise ValueError("столбцы общих реестров не совпали со схемой")
    sost = {}
    for imya, rel, kart in listy:
        otchet, fp, fo = fajly_lista(reg, imya, rel)
        if not (otchet.exists() and fp.exists() and fo.exists()):
            sost[imya] = "нет файлов"
            continue
        sp, so = pd.read_csv(fp), pd.read_csv(fo)
        if set(sp["kartochka"]) != {kart}:
            raise ValueError(f"лист {imya}: карточка в файле {sorted(set(sp['kartochka']))}, ожидалась {kart}")
        if (pop["kartochka"] == kart).any():
            sost[imya] = "уже есть" if sovpadaet(sp, pop, kart) else "РАСХОДИТСЯ"
            continue
        new_p = sp.assign(nomer=np.arange(int(pop["nomer"].max()) + 1, int(pop["nomer"].max()) + 1 + len(sp)))[POP_COLS]
        new_o = novye_otkrytiya(so, pop, otk)
        if zapis:
            dopisat(reg / "POPYTKI.csv", new_p)
            dopisat(reg / "OTKRYTIYA.csv", new_o)
        pop, otk = pd.concat([pop, new_p], ignore_index=True), pd.concat([otk, new_o], ignore_index=True)
        sost[imya] = "добавлен"
    return sost


def main(argv: list) -> int:
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    check = argv[1:] == ["--check"]
    sost = svod(listy=LISTY_ITOG140, zapis=not check)
    for k, v in sost.items():
        print(f"{k}: {v}")
    pop, otk = pd.read_csv(REG / "POPYTKI.csv"), pd.read_csv(REG / "OTKRYTIYA.csv")
    print(f"POPYTKI.csv: {len(pop)} строк; OTKRYTIYA.csv: {len(otk)} строк; счёт: {otk.iloc[-1][OTK_COLS[6:]].astype(int).to_dict()}")
    return 1 if "РАСХОДИТСЯ" in sost.values() or (check and "добавлен" in sost.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

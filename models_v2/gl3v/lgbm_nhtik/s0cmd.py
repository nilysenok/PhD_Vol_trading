"""Режимы S0 командной строки: --s0-fit, --s0-status, --s0-known, --s0-score, --s0-itog (сводка S0_ITOG.md из сохранённых файлов с путями)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhtik import s0, s0score

DOC = Path(__file__).resolve().parents[3] / "docs/plany/lgbm/nh/tik"
S0D = Path(__file__).resolve().parents[3] / "docs/plany/lgbm/s0"


def _ready(root, h: int) -> bool:
    try:
        s0.load(root, h)
        return True
    except SystemExit:
        return False


def fit(o: dict) -> int:
    h = o["h"] or 22
    seeds = (o["seed"],) if o["seed"] else (42, 43, 44)
    done, total, sec = s0.run(o["root"], h, seeds, 60.0 * o["budget"])
    print(f"S0-1 h{h} без исключения IRAO: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
    return 0 if done == total else 3


def status(o: dict) -> int:
    for h in (22, 1):
        print(f"s0 h{h} {'15/15' if _ready(o['root'], h) else 'не готово'}")
    return 0


def score(o: dict) -> int:
    from models_v2.gl3v.lgbm_s0 import fit as F
    d, bit = s0score.known(o["root"])
    print(f"s0 known (с исключением, 1 поток): max |Δ ln F| = {d}, побитно {bit}")
    if _ready(o["root"], 22):
        for r in s0score.h22(o["root"], {"S0-1 с исключением": F.load(o["root"], "S0-1", 22)[0], "S0-1 без исключения": s0.load(o["root"], 22)}):
            print(r)
    if _ready(o["root"], 1):
        print(s0score.h1(o["root"], s0score.anchors(o["root"], 1)))
    return 0


def itog(o: dict) -> int:
    a = pd.read_csv(S0D / "AUDIT_S0.csv")
    v, p = a["вердикт"].value_counts().to_dict(), a["вердикт_pit_v3"].value_counts().to_dict()
    d22, d5 = pd.read_csv(S0D / "S0_DEV_H22.csv"), pd.read_csv(S0D / "S0_DEV_H5.csv")
    r22 = d22[d22["id"].isin(["S0-1 сама (кандидат)", "S0-1 членом (кандидат)"])]
    r5 = d5[(d5["вариант"] == "S0-1")]
    L = ["# S0_ITOG — исходная модель диссертации S0 (dart): что установлено", "", "dev (цель ≤ 31.12.2021); числа — из сохранённых файлов, ниже пути.", "",
         "| что                               | число |", "|-----------------------------------|-------|",
         f"| внешних признаков в S0            | {len(a)} |", f"| заглядывают вперёд (матрица дисс.) | {v.get('заглядывает', 0)} |", f"| чисто / неясно (матрица дисс.)    | {v.get('чист', 0)} / {v.get('неясно', 0)} |",
         f"| чисто / неясно (as-of pit_v3)     | {p.get('чист', 0)} / {p.get('неясно', 0)} |", f"| в чистом наборе S0-1              | {int((a['в_чистом_S0'] == 'да').sum())} |"]
    L += [f"| h22 {r['id'].split(' (')[0]:<27} | {r['M17']:.4f} ({r['эффект_%']:+.1f} %) |" for _, r in r22.iterrows()]
    L += [f"| h5 S0-1 {r['строка']:<23} | {r['М17 dev']:.4f} ({r['эффект dev, %']:+.0f} %) |" for _, r in r5.iterrows()]
    L += ["", "Эффект — к действующей версии (h22 ENS.K 0,4344; h5 H5-7.SREZ 0,3615), плюс — лучше. Ни одна строка не принята (`OTCHET_V16_S0b.md`, п. 6).", "",
          "Источники:", f"- аудит: `{S0D / 'AUDIT_S0.csv'}`, столбцы `вердикт`, `вердикт_pit_v3`, `в_чистом_S0`; сверка с М0 («135 из 211»): `AUDIT_SVERKA_M0.csv`",
          f"- h22: `{S0D / 'S0_DEV_H22.csv'}`; h5: `{S0D / 'S0_DEV_H5.csv'}`; отчёт `{S0D / 'OTCHET_V16_S0b.md'}`"]
    (DOC / "S0_ITOG.md").write_text("\n".join(L) + "\n")
    print("s0-itog: DONE")
    return 0


def dispatch(mode: str, o: dict) -> int:
    return {"--s0-fit": fit, "--s0-status": status, "--s0-score": score, "--s0-itog": itog, "--s0-known": score}[mode](o)

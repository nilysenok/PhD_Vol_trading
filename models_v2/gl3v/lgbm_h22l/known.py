"""Известные ответы (первая строка счёта) и сверка карточек с REGISTR.md. Переиспользуются `lgbm_h22r.known` (импорт, не правится): `base` — ENS.K 0,434424, H22-60.BAG 0,459742, BAG8 0,459145,
таблица H22-63 из рядов `h22s`; `same_as_saved` — ряд шага 2017 против сохранённого ряда действующего члена; `cards_bad` — sha файлов из REGISTR.md (маска рядов `H22-9*.json` покрывает H22-96 / 97).
`run`: при выключенных изменениях (gamma, IRAO, веса — всё `on = False`) путь обучения даёт действующий член побитно (шаг 2017, зерно 42, весь набор): `T3c3.NOES.h22.s42`, `T3c11.M22.h22.s42`.
"""
from __future__ import annotations

from pathlib import Path

from models_v2.gl3v.lgbm_h22l import define as D, store as ST, train
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import known as KR

REPO = ST.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h22_r18"


def base(root) -> int:
    return KR.base(root)


def run(root) -> int:
    pr, X, y, cols = panel.build_matrix(root)
    ok = True
    for stage in D.STAGES:
        for member in D.MEMBERS:
            res = train.fit_one(stage, member, pr, X, y, cols, 2017, 42, 0, on=False)
            d, keys_ok, bit, n = KR.same_as_saved(pr, res, root, member)
            print(f"known: {member} {stage} без изменений (gamma / IRAO / веса выключены), 234 столбца, шаг 2017 s42: строк {n}, деревьев {res['meta']['n_trees']}, цель {res['meta']['objective']}, "
                  f"max |Δ ln F| к сохранённому ряду = {d}, ключи: {keys_ok}, побитно: {bit}")
            ok = ok and keys_ok and bit and d == 0.0 and res["meta"]["n_irao"] == 0 and res["meta"]["weighted"] == 0
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def cards_bad(doc: Path = DOC, data_dir: Path = ST.OUT) -> list:
    return KR.cards_bad(doc, data_dir)

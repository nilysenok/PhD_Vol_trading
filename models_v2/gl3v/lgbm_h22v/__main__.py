"""CLI листа В16-RVI22. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22v --data-root R (--sums | --sdvig | --base | --known | --fit РЯД | --status | --need | --table | --check) [--budget МИН]
python3 -W ignore -m models_v2.gl3v.lgbm_h22v --check-cards

--sums — sha внешних файлов против SHA256SUMS.txt; --sdvig — проверка сдвига Д1 (сверка с SDVIG.csv, ничего не пишет); --base — первая строка счёта: ENS.K 0,434424; --known — известный ответ
обучения (код листа без блока, шаг 2017, зерно 42, побитно к сохранённым NOES / M22); --fit — обучение недостающих шагов ряда в пределах бюджета (по умолчанию 8 минут; код 3 — не всё готово,
повторить); --status — состояние рядов; --need — какие ряды ещё нужно обучить по правилам карточек (контроли, мир с исключением); --table — запись таблиц; --check — сверка с записанным.
Неизвестный аргумент, --full, --gate и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22v import fits, outputs, sdvig, vneshnie as V

MODES = ("--sums", "--sdvig", "--base", "--known", "--status", "--need", "--table", "--check", "--check-cards")
USAGE = "использование: --data-root R (--sums | --sdvig | --base | --known | --fit РЯД | --status | --need | --table | --check) [--budget МИН]; --check-cards"


def parse(a: list) -> tuple:
    """(режим, аргумент режима, data-root, бюджет секунд) или (None, сообщение, None, None)."""
    if "--full" in a or "--gate" in a:
        return None, "отказ: режимы --full и --gate в этом листе не запускаются (только dev)", None, None
    mode, arg, root, budget, i = [], None, None, 8 * 60.0, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--fit" and i + 1 < len(a) and a[i + 1] in fits.SPEC:
            mode.append("--fit")
            arg, i = a[i + 1], i + 1
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        elif a[i] == "--budget" and i + 1 < len(a) and a[i + 1].replace(".", "", 1).isdigit():
            budget, i = 60.0 * float(a[i + 1]), i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}", None, None
        i += 1
    if len(mode) != 1 or (root is None and mode[0] not in ("--check-cards", "--sums")):
        return None, USAGE, None, None
    return mode[0], arg, root, budget


def cmd_known(root) -> int:
    """Известный ответ: код листа без блока на шаге 2017, зерно 42 — F3 и MON побитно равны сохранённым рядам."""
    inp, ok = fits.inputs(root), True
    for name, rel in (("K_F3", "T3c3.NOES.h22.s42.parquet"), ("K_MON", "T3c11.M22.h22.s42.parquet")):
        X, cols, _ = fits.matrix(inp, name)
        mine = fits.fit_one(inp, name, X, cols, 2017, 42)["test"].set_index(["date", "ticker"])["f"]
        saved = load.read_series(root, load.T3 + rel).set_index(["date", "ticker"])["f"].reindex(mine.index)
        d = float(np.abs(np.log(mine.to_numpy()) - np.log(saved.to_numpy())).max()) if not saved.isna().any() else float("inf")
        bit = bool(np.array_equal(mine.to_numpy(), saved.to_numpy()))
        print(f"known: {name} год 2017 seed 42 против {rel}: строк {len(mine)}, max |Δ ln F| = {d}, побитно: {bit}")
        ok = ok and d == 0.0 and bit
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def cmd_sdvig(root) -> int:
    T = sdvig.table(V.market(root))
    T["сдвиг_сессий"] = T["сдвиг_сессий"].astype(str)
    old = pd.read_csv(outputs.DOC / "SDVIG.csv", dtype={"сдвиг_сессий": str})
    new = pd.read_csv(pd.io.common.StringIO(T.to_csv(index=False, float_format="%.6f")), dtype={"сдвиг_сессий": str})
    same = list(old.columns) == list(new.columns) and len(old) == len(new) and bool((old.drop(columns=["вердикт"]).round(6).equals(new.drop(columns=["вердикт"]).round(6))))
    print("sdvig:", sdvig.passed(T), "; сверка с SDVIG.csv:", "OK" if same else "РАСХОЖДЕНИЕ")
    return 0 if same and all(sdvig.passed(T).values()) else 1


def cmd_base(root) -> int:
    from models_v2.gl3v.lgbm_h22h import score as HSC
    e, S, _ = HSC.world(root, [])
    b = HSC.base_check(e, S)
    ok = abs(b["m17"] - HSC.M17_BASE) <= HSC.TOL and b["dlnf"] <= 1e-12
    print(f"base: М17 dev ENS.K {b['m17']:.6f} (сохранённый ряд {b['m17_file']:.6f}; в задании {HSC.M17_BASE:.6f}, допуск {HSC.TOL:g}); max |Δ ln F| {b['dlnf']:.1e}; строк {b['rows']}; max t⁺ {b['max_tp']}")
    print("base: DONE" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def main(a: list) -> int:
    mode, arg, root, budget = parse(a)
    if mode is None:
        print(arg)
        return 2
    if mode == "--check-cards":
        bad = outputs.cards_ok()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--sums":
        bad = V.check_sums()
        print("sums: OK (sha внешних файлов = SHA256SUMS.txt)" if not bad else f"sums: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--sdvig":
        return cmd_sdvig(root)
    if mode == "--base":
        return cmd_base(root)
    if mode == "--known":
        return cmd_known(root)
    if mode == "--fit":
        if outputs.cards_ok():
            print("отказ: карточки не зарегистрированы или изменены (--check-cards)")
            return 2
        done, total, sec = fits.run(arg, root, budget)
        print(f"{arg}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
        return 0 if done == total else 3
    if mode == "--status":
        for r in fits.status(root):
            print(r)
        return 0
    from models_v2.gl3v.lgbm_h22v import score
    if mode == "--need":
        need = score.need(root)
        print("need:", need if need else "ничего (все нужные ряды обучены)")
        return 0
    R = score.build(root)
    pd.set_option("display.width", 250)
    print(R["rows"][["id", "M17", "эффект_%", "лет_лучше", "бумаг_лучше", "p_DM", "без_2020_%", "контроли_%", "итог"]].to_string())
    print("принятые ступени:", R["accept"])
    if mode == "--table":
        print("write:", *[p.name for p in outputs.write(R)])
        return 0
    bad = outputs.check(R)
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

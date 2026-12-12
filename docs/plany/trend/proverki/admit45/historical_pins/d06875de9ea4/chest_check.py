"""Л12: `chest.py --check` — ничего не пишет. sha выходов против манифестов, реестр против пересборки показателей из позиций,
сверка с a_sprav (файлы и короткий пересчёт движка), документы против пересборки, данные не позже 27.02.2026."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_sprav as ASM  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_doc as CD  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

PAIRS = {"baza": "baza", "R-040-zap": "do_goda_Y", "R-005-zap": "do_goda_Y_kom_005"}


def _manifest(name, bad):
    d = CL.OUT / name
    mf = d / "manifest.json"
    if not mf.exists():
        bad.append(f"{name}: нет manifest.json")
        return None
    man = json.loads(mf.read_text())
    for fn, h in man["sha256"].items():
        if not (d / fn).exists() or CR.sha(d / fn) != h:
            bad.append(f"{name}: sha {fn} не совпал с манифестом")
    return man


def _reestr(bad):
    r = CL.read_reestr()
    if r["name"].duplicated().any():
        bad.append("реестр: повторяющиеся имена")
    allc = CL.all_cfgs()
    for x in r.itertuples():
        man = _manifest(x.name, bad)
        if man is None or x.name not in allc:
            bad.append(f"реестр: {x.name} без выхода или не из карточки")
            continue
        pos = CL.read_pos(CL.OUT / x.name / CR.OUTS[0])
        if pos["date"].max() > CL.AI.L.CUTOFF:
            bad.append(f"{x.name}: данные позже 2026-02-27")
        new = CL.reestr_row(allc[x.name], pos, x.seconds)
        old = r[r["name"] == x.name].iloc[0]
        for c in CL.REESTR_COLS:
            a, b = old[c], new[c]
            same = (abs(float(a) - float(b)) < 1e-9) if isinstance(b, (int, float, np.floating)) and c not in ("num",) else a == b
            if not same and c != "note":
                bad.append(f"реестр: {x.name}.{c}: {a} != пересборка {b}")
        if man["config"] != allc[x.name].describe():
            bad.append(f"{x.name}: конфигурация в манифесте не равна описанию варианта")
    return r


def _sprav(bad):
    sj = CL.OUT / "sverka.json"
    if not sj.exists() or not json.loads(sj.read_text()).get("all_equal"):
        bad.append("sverka.json: нет или не равна")
        return
    for name, ref in PAIRS.items():
        _manifest(name, bad)
        pos = pd.read_parquet(CL.OUT / name / CR.OUTS[0])
        old = pd.read_parquet(AS.OUT / ref / "daily_positions.parquet")
        ok, info = ASM.exact_equal(pos, old)
        if not ok:
            bad.append(f"{name} != a_sprav/{ref}: {info}")
        if (CL.OUT / name / "params.csv").read_text() != (AS.OUT / ref / "params.csv").read_text():
            bad.append(f"{name}/params.csv != a_sprav/{ref}/params.csv")
    import chest as C
    t = ["SBER", "MTLR"]
    pos, params, *_ = CR.run_group([CL.baza_code()], 2, t)["baza"]
    ok, info, p_ok = C._sprav_equal("baza", pos, CR.params_frame(CL.baza_code(), params), t)
    if not (ok and p_ok):
        bad.append(f"пересчёт движка (baza, {t}) != a_sprav/baza: {info}, params {p_ok}")


def _docs(bad):
    import chest_doc2 as D2
    import chest_doc3 as D3
    import chest_doc4 as D4
    import chest_itog_doc as ID
    import chest_krug as KR
    r = CL.read_reestr()
    later = [(f"CHEST_KRUG{n}.md", lambda n=n: KR.krug_md(n)) for n in CL.circles() if n >= KR.FIRST]      # круги 5, 6, 7, …: у не посчитанного — заголовок и «толкования» до счёта
    for fn, text in (("CHEST_RAZBOR.md", CD.razbor_md), ("CHEST_KRUG1.md", CD.krug1_md), ("CHEST_KRUG2.md", D2.krug2_md), ("CHEST_KRUG3.md", D3.krug3_md),
                     ("CHEST_KRUG4.md", D4.krug4_md), *later, ("CHEST_ITOG.md", ID.itog_md)):
        p = CD.TREND / fn
        if not p.exists() or p.read_text() != text():
            bad.append(f"{fn} не равен пересборке из выходов")


def _k4(bad):
    """Круг 4 и итог: META/OBSH пересобираются из выходов (sha сверены), таблица выбора и бутстрап/DSR/честная половина итога равны пересчёту."""
    import chest_itog as IT
    import chest_k4 as K4
    import chest_k6 as K6
    K4.check(bad)
    K6.check(bad)
    IT.check(bad)


def check():
    bad = []
    _reestr(bad)
    _sprav(bad)
    _k4(bad)
    _docs(bad)
    return bad

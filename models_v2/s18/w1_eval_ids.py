"""W12-INFRA (17.11.2026, роль I): идентификаторы команд из двух букв в разборе плана волны (`Wk-TEAMS: AG ME RK`) БЕЗ правки `w1_eval_cfg.py`:
sha этого файла входит в CODE выходов W5/W6/W6_DX и в допуски — любая его правка делает их шапки устаревшими.
Импорт модуля подменяет `w1_eval_cfg.plan_wave` обёрткой: идентификаторы — 1 или 2 заглавные латинские буквы, различные; волна из одиночных букв (W4…W11) разбирается прежним `plan_wave` без изменений;
волна с двухбуквенными идентификаторами — тем же `plan_wave` на временных одиночных именах, затем в `Wave.teams` ставятся настоящие идентификаторы.
Подключение: `w1_eval.py` (оценщик) и каждый модуль команды W12, обращающийся к `w1_eval_cfg` (тест `test_team_modules_that_use_eval_cfg_import_eval_ids`)."""
from __future__ import annotations

import re

from models_v2.s18 import w1_eval_cfg as C

ORIG = getattr(C, "_plan_wave_orig", None) or C.plan_wave
C._plan_wave_orig = ORIG
ID = re.compile(r"[A-Z]{1,2}")
HOLD = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def plan_wave(name: str, text: str, prev):
    """Как `w1_eval_cfg.plan_wave`; команды — 1–2 заглавные буквы. Иначе SystemExit."""
    m = re.findall(r"^%s-TEAMS:(.*)$" % re.escape(name), text, re.M)
    ids = tuple(m[0].split()) if len(m) == 1 else ()
    if not ids or any(not ID.fullmatch(t) for t in ids) or len(set(ids)) != len(ids):
        raise SystemExit("план %s: команды %s — отказ (нужна ровно одна строка `%s-TEAMS:` из 1–2 заглавных латинских букв, различных)" % (name, ids, name))
    if all(len(t) == 1 for t in ids):
        return ORIG(name, text, prev)
    w = ORIG(name, re.sub(r"^%s-TEAMS:.*$" % re.escape(name), "%s-TEAMS: %s" % (name, " ".join(HOLD[: len(ids)])), text, flags=re.M), prev)
    bad = [s[0] for s in w.saved if s[0] in ids] + [c for c in w.controls if c in ids]
    if bad:
        raise SystemExit("план %s: сохранённый ряд или контроль %s совпадает с командой — отказ" % (name, bad))
    w.teams = ids
    return w


C.plan_wave = plan_wave

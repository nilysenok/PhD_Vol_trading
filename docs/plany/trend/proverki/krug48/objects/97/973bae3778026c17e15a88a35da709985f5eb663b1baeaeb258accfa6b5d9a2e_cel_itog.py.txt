"""Т-004, Л26: итог — команды `cel.py --itog` (счёт на барах ворот только для пары открытия 13 и сборка `CEL_ITOG.md`) и проверка `--check` (пересборка из файлов, к барам ворот не ходит).
Лучший вариант — пара с наименьшей мерой среди открытий (по исправленной доле прибыльных дней, `vorota_dop.csv`; при равенстве — более раннее открытие)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_itog_doc as DOC  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

ITOG = R.CEL / "itog"
CACHE = ITOG / "gate_calc.json"
JOURNAL = R.CEL / "ustoj_prosmotry.csv"
DOC_PATH = D.ROOT / "docs" / "plany" / "trend" / "CEL_ITOG.md"


def best_num(dop_rows):
    """Номер открытия с наименьшей мерой пары `mera_pair_t`; равенство — раньше."""
    return int(min(dop_rows, key=lambda r: (round(float(r["mera_pair_t"]), 9), int(r["num"])))["num"])


N_OPEN_ITOG = 17        # итог Т-004 (`CEL_ITOG.md`, Л26) — по первым 17 открытиям (словари `ROLES`, `KRUG` в `cel_itog_doc` — на них); открытия 18+ (Т-005) в итог не входят, их сводка — `CEL_SVOD.md`


def inputs(vorota=None):
    """(строки открытий 1–17, строки vorota_dop открытий 1–17, номер лучшего, строка лучшего, сохранённые ряды лучшего); `vorota` — путь к `vorota.csv` (по умолчанию `V.VOROTA`; `vorota_dop.csv` — рядом)."""
    vorota = Path(V.VOROTA if vorota is None else vorota)
    rows = V.read_rows(vorota)[:N_OPEN_ITOG]
    dop = [d for d in V.read_dop(vorota.parent / V.DOP_NAME)[1] if int(d["num"]) <= N_OPEN_ITOG]
    num = best_num(dop)
    row = rows[num - 1]
    return rows, dop, num, row, L.load_pair(num, row, R.CEL / "vorota")


def calc_gate(row, saved, now=None):
    """Единственное место, где читаются бары ворот: пара открытия 13 целиком (воспроизведение, «без бумаги», сдвиги). Журнал просмотров уже непустой — отказ (дописывание, не повтор)."""
    if CALC.read_journal(JOURNAL):
        raise SystemExit(f"{JOURNAL}: журнал просмотров уже заполнен, а {CACHE} нет — повтор счёта запрещён (журнал только дополняется); разберись вручную")
    import chest_lib as CL
    with D.gate():
        mk = D3.load_market3("vorota")
    pts = {s: G7.all_by_name7()[row[s.lower()]] for s in ("S3", "S4")}
    return CALC.run_gate(mk, CL.kr_diss(), pts, saved, JOURNAL, now)


def cmd_itog():
    rows, dop, num, row, saved = inputs()
    if CACHE.exists():
        gc = json.loads(CACHE.read_text(encoding="utf-8"))
        print(f"счёт на барах ворот не повторяется: {CACHE} есть")
    else:
        gc = calc_gate(row, saved)
        ITOG.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(gc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"счёт на барах ворот выполнен: {len(gc['shifts'])} просмотров устойчивости, журнал {JOURNAL}")
    DOC_PATH.write_text(DOC.build(rows, dop, num, row, saved, gc, len(CALC.read_journal(JOURNAL))), encoding="utf-8")
    print(f"{DOC_PATH.name} собран (лучший — открытие {num})")


def check_itog():
    """Расхождения итога: документ не совпадает с пересборкой из файлов; журнал просмотров не равен сдвигам в счёте; счёт не воспроизводит сохранённые ряды."""
    if not CACHE.exists():
        return [f"{CACHE.name} нет (cel.py --itog)"]
    rows, dop, num, row, saved = inputs()
    gc = json.loads(CACHE.read_text(encoding="utf-8"))
    bad = []
    jr = CALC.read_journal(JOURNAL)
    if [(j["strat"], j["param"], j["to"], j["sharpe"]) for j in jr] != [(s["strat"], s["param"], str(s["to"]), str(s["sharpe"])) for s in gc["shifts"]]:
        bad.append("журнал просмотров устойчивости не равен сдвигам в gate_calc.json")
    if max(gc["reproduce_maxdiff"].values()) > 1e-9:
        bad.append("gate_calc.json: пересчёт не воспроизводил сохранённые ряды открытия")
    if not DOC_PATH.exists():
        return bad + ["CEL_ITOG.md нет"]
    if DOC_PATH.read_text(encoding="utf-8") != DOC.build(rows, dop, num, row, saved, gc, len(jr)):
        bad.append("CEL_ITOG.md не совпадает с пересборкой из файлов")
    return bad

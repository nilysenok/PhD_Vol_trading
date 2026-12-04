"""Лист H5: снимок живых файлов выпуска на момент сборки пакета (класс № 178 / 215 / 222 б: закрытый `--check` не краснеет от будущего выпуска).

`--write` читает живые файлы выпуска (`FIX/FIX_R4_SPEC.csv`, `KAL/KAL_OSN.csv`, `VERIFY_STATUS_ITOG.csv`, `FIX/FIX_h5.json`, `REESTR.csv`, код `common/fix_h*.py`) и записывает
`h5_snap.csv` (sha256 прочитанных файлов и нужные строки / факты) и `h5_snap_reestr.csv` (строки реестра пакета с позициями). Таблицы готовности, паритета, реестра и замыкания
выводятся только из снимка (`ready_rows`, `parity_rows`, `closure_rows`); `--check` живых файлов выпуска не читает. `--gotovnost` (`live_report`) — только чтение: ТЕКУЩЕЕ состояние шагов
по живым файлам и расхождения с снимком (изменённые после сборки файлы, в том числе `fix_h_src.py`). Файлов не пишет.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_xg5 import report as LR, spec as S
from models_v2.gl3v.xgbfix import h5_pack as P

H = 5
IDENT = "LAD.XG5.XL6.К1"  # кириллическая К (U+041A), как в реестре
IDS = ("LAD.XG5.XL6.К0", IDENT)
FX = S.ROOT / "docs/otchety/gl3v"  # живые файлы выпуска (тесты подменяют на временную копию)
G = S.G  # код выпуска `models_v2/gl3v` (тесты подменяют)
FX_READ = ("FIX/FIX_R4_SPEC.csv", "KAL/KAL_OSN.csv", "VERIFY_STATUS_ITOG.csv", "FIX/FIX_h5.json")
CODE_READ = ("common/fix_h.py", "common/fix_h_r4.py", "common/fix_h_src.py", "common/fix_h_ver.py", "common/fix_h_s12.py", "common/fix_h_s13.py", "common/fix_h_s15.py", "common/reestr.py")
MANIFEST_IDS = {"I5K1": "UPR8.XG5.I5", "D1K1": "T2S2.D1"}
NUMS = ("m17_dev", "m17_full", "d1_dev", "d1_full")
COLS = ["kind", "key", "value"]
RCOLS = ["pos", "kind", "id", "h", "time", "code_sha"]
RAW = ("h5_snap.csv", "h5_snap_reestr.csv", "h5_copies.csv")  # таблицы снимка: пишет только `--write`, `--check` читает их с диска
HEAD = {"h5_snap.csv": COLS, "h5_snap_reestr.csv": RCOLS, "h5_copies.csv": ["path", "in_git", "copies"]}


def _rows(p: Path) -> list:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _sha(p: Path) -> str:
    return P.sha256_file(p) if Path(p).is_file() else ""


def live_reestr() -> list:
    """Строки реестра пары `LAD.XG5.XL6.К0/К1` с позициями в живом файле (позиции — в ветке этой копии)."""
    return [{"pos": i, **{k: r.get(k, "") for k in RCOLS[1:]}} for i, r in enumerate(reestr.read(reestr.REESTR)) if r["id"] in IDS]


def _facts_files() -> list:
    out = [("file", f"docs/otchety/gl3v/{r}", _sha(FX / r)) for r in FX_READ] + [("file", f"models_v2/gl3v/{r}", _sha(G / r)) for r in CODE_READ]
    return out + [("file", "docs/otchety/gl3v/REESTR.csv", _sha(reestr.REESTR))]


def _facts_ready() -> list:
    """Факты для таблицы готовности: число строк версии в живых файлах выпуска, обработчик в `fix_h_r4.NEW`, номер выпуска, результат `lest_xg5.report.check()`."""
    spec = [r["series_id"] for r in _rows(FX / "FIX/FIX_R4_SPEC.csv")]
    kal = [r for r in _rows(FX / "KAL/KAL_OSN.csv") if "LAD" in (r["series"] + r["label"] + r["model"])]
    ver = [r for r in _rows(FX / "VERIFY_STATUS_ITOG.csv") if r["объект"] == IDENT]
    try:
        from models_v2.gl3v.common import fix_h_r4, fix_h_src  # noqa: PLC0415
        hand, nfiles, rel = str((IDENT, H) in fix_h_r4.NEW), len(fix_h_src.raw_files(IDENT, H)), fix_h_r4.RELEASE
    except Exception as e:  # noqa: BLE001
        hand, nfiles, rel = "None", 0, f"{type(e).__name__}"
    try:
        chk = LR.check()
        st, ev = ("выполнен", "check: ok") if not chk else ("красный", "; ".join(chk)[:200])
    except Exception as e:  # noqa: BLE001
        st, ev = "красный", f"{type(e).__name__}: {str(e)[:160]}"
    return [("fact", "spec_rows_ident", spec.count(IDENT)), ("fact", "kal_rows_lad", len(kal)), ("fact", "verify_rows_ident", len(ver)), ("fact", "new_handler", hand),
            ("fact", "raw_files_n", nfiles), ("fact", "release", rel), ("fact", "lest_check_status", st), ("fact", "lest_check_text", ev)]


def _facts_numbers() -> list:
    man = {v["series_id"]: v["numbers"] for v in json.loads((FX / "FIX/FIX_h5.json").read_text(encoding="utf-8"))["versions"]}
    return [("fix_number", f"{mid}|{k}", repr(float(man[mid][k]))) for mid in MANIFEST_IDS.values() for k in NUMS]


def _facts_closure() -> list:
    files = P.closure(root=S.ROOT)
    return [("closure_file", f, _sha(S.ROOT / f)) for f in files] + [("closure_sha", "sha", P.closure_sha(files, S.ROOT))]


def take(extra: list | None = None) -> dict:
    """Снимок с живых файлов: {имя csv: (столбцы, строки-словари)}. `extra` — дополнительные факты (`h5_rel`, `h5_more`): тройки (kind, key, value)."""
    trip = _facts_files() + _facts_ready() + _facts_numbers() + _facts_closure() + list(extra or [])
    rows = [{"kind": k, "key": a, "value": str(v)} for k, a, v in trip]
    return {"h5_snap.csv": (COLS, rows), "h5_snap_reestr.csv": (RCOLS, live_reestr())}


def facts(rows: list) -> dict:
    """{(kind, key): value} из строк `h5_snap.csv`."""
    return {(r["kind"], r["key"]): r["value"] for r in rows}


def fact(F: dict, key: str, kind: str = "fact") -> str:
    return F[(kind, key)]


# ---- таблицы, выведенные только из снимка --------------------------------------------------------------------------------------------------------------------------------
def ready_rows(F: dict, reg_ok: bool, have: bool) -> tuple:
    """Сухая проверка готовности (шаги §G карты входов) по фактам снимка `F`; `reg_ok` — `reg` раньше `res` у обеих пар; `have` — есть ли локальные ряды XL6."""
    f = lambda k: fact(F, k)  # noqa: E731
    ident, spec_in, kal, ver, hand = IDENT, int(f("spec_rows_ident")) > 0, int(f("kal_rows_lad")), int(f("verify_rows_ident")), f("new_handler")
    chk_s, chk_e = f("lest_check_status"), f("lest_check_text")
    rows = [(1, "ряды XL6 посчитаны; регистрации К0/К1 (`reg`) раньше `res`", "выполнено" if reg_ok and have else "не выполнено", "h5_reestr.csv; h5_sha.csv"),
            (2, "строка в `FIX/FIX_R4_SPEC.csv` через наложение `FIX_R<N>_SPEC.csv` (роль версии)", "остаётся" if not spec_in else "выполнено", f"в FIX_R4_SPEC.csv {'нет' if not spec_in else 'есть'} строки {ident}; заготовка — ZAMOROZKA.md"),
            (3, "числа версии в `KAL/KAL_OSN.csv` или `FIX_READY.md` (М17 dev / full, D1)", "остаётся" if not kal else "выполнено", f"строк LAD в KAL_OSN.csv: {kal}; заготовка чисел — ZAMOROZKA.md"),
            (4, "независимая проверка: строка в `VERIFY_STATUS_ITOG.csv` и `VERIFY_*.md`", "остаётся" if not ver else "выполнено", f"строк {ident} в VERIFY_STATUS_ITOG.csv: {ver}; проверка H5 — отдельный агент (PRAVILA п. 0.11)"),
            (5, "метаданные и критерий: `RESHENIE.csv`, `REZULTAT.md`, `MANIFEST.json` есть; `lest_xg5.run --check` зелёный в этой копии", "выполнено" if chk_s == "выполнен" else "не выполнено", f"`lest_xg5.report.check()` ({chk_s}): {chk_e}"),
            (6, "обработчик версии в `common/fix_h_r4.NEW` (образец `fix_h_s12.NEW`): без него `fix_h --plan 5` версию не видит", "остаётся" if hand != "True" else "выполнено",
             f"({ident!r}, {H}) в fix_h_r4.NEW: {hand}; `fix_h_src.raw_files`: {f('raw_files_n')} файлов (имена рядов LEST.XG5.XL6_* другого образца)"),
            (7, "`fix_h --plan 5` («Готово к заморозке: да»), затем `--freeze 5 REV` и `--check 5`", "остаётся", "plan() файлов не пишет (запись — freeze и merge_overlay); XL6 в план не входит, пока нет шагов 2, 3, 4, 6; `--freeze` — дирижёр основной линии")]
    cols = ("step", "what", "status", "evidence")
    return list(cols), [dict(zip(cols, r)) for r in rows]


def parity_pairs() -> tuple:
    """Пары (ряд, id манифеста R14, окно, ключ чисел манифеста) таблицы паритета."""
    return tuple((sid, mid, w, k) for sid, mid in MANIFEST_IDS.items() for w in ("dev", "full"))


def manifest_number(F: dict, mid: str, key: str) -> float:
    return float(F[("fix_number", f"{mid}|{key}")])


def closure_rows(F: dict) -> list:
    """[(файл, sha256 на момент сборки)] и sha замыкания из снимка."""
    return sorted((k, v) for (kind, k), v in F.items() if kind == "closure_file")


def closure_listing_sha(F: dict) -> str:
    return F[("closure_sha", "sha")]


# ---- --gotovnost: ТЕКУЩЕЕ состояние по живым файлам (только чтение) --------------------------------------------------------------------------------------------------------------
def _reg_ok(rows: list, reg_before_res) -> bool:
    return all(reg_before_res(rows, i)["ok"] for i in IDS)


def drift(F: dict) -> list:
    """Строки о файлах, изменённых после сборки пакета: прочитанные файлы выпуска и код выпуска (sha в снимке ≠ текущему)."""
    out = []
    for (kind, key), v in sorted(F.items()):
        if kind != "file":
            continue
        now = _sha(reestr.REESTR if key.endswith("REESTR.csv") else FX / key[len("docs/otchety/gl3v/"):] if key.startswith("docs/otchety/gl3v/")
                   else G / key[len("models_v2/gl3v/"):] if key.startswith("models_v2/gl3v/") else S.ROOT / key)
        if now != v:
            tag = " (реестр только дополняется)" if key.endswith("REESTR.csv") else ""
            out.append(f"изменён после сборки: {key}: sha256 в снимке {v[:12] or '—'}…, сейчас {now[:12] or '—'}…{tag}")
    rec = {k: v for k, v in closure_rows(F)}
    hard, soft = P.closure_drift(rec, S.ROOT)
    return out + [f"замыкание кода: {x}" for x in hard + soft]


def live_report(disk: dict, reg_before_res) -> list:
    """Строки отчёта `--gotovnost`: статус шага сейчас и при сборке, расхождения. Ничего не пишет."""
    F = facts(disk["h5_snap.csv"])
    live = take()
    Fl, reg = facts(live["h5_snap.csv"][1]), live["h5_snap_reestr.csv"][1]
    have = all(S.series_path("XL6", st, s).exists() for st in ("dev", "add") for s in S.SEEDS3)
    cols, now = ready_rows(Fl, _reg_ok(reg, reg_before_res), have)
    was = {r["step"]: r for r in disk["h5_gotovnost.csv"]}
    ln = ["Готовность к заморозке `LAD.XG5.XL6.К1`: ТЕКУЩЕЕ состояние по живым файлам выпуска (в скобках — при сборке пакета)", ""]
    for r in now:
        w = was[str(r["step"])]
        ln.append(f"шаг {r['step']}: {r['status']} ({w['status']}){'  <- изменилось' if w['status'] != r['status'] or w['evidence'] != r['evidence'] else ''}: {r['evidence']}")
    d = drift(F)
    return ln + ["", "Расхождения с снимком (файлы выпуска и код, прочитанные при сборке):"] + (d or ["нет"])

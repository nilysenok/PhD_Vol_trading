"""Лист H5: что нужно в коде выпуска (`common/fix_h*.py`) для id `LAD.*` — читающие пробы и таблица `h5_release.csv`. Код выпуска НЕ правится (основная линия).

`probes()` вызывает код выпуска только на чтение (функции без записи; временный каталог для проб наложения), возвращает факты `release`/`line` для снимка `h5_snap.csv`.
Таблица `table(F)` собирается из фактов снимка; `--check` код выпуска не вызывает (класс № 178), `--gotovnost` показывает расхождение фактов с текущим кодом.
"""
from __future__ import annotations

import ast
import csv
import tempfile
from pathlib import Path

from models_v2.gl3v.xgbfix import h5_snap as SN

COLS = ["n", "item", "place", "observed", "verdict", "need", "check"]
LATIN = SN.IDENT.replace("К", "K")  # латинская K: другая пара в реестре
OVERLAY_ROW = {"h": "5", "team": "T2", "model": "XGBoost", "role": "simple", "series_id": SN.IDENT, "kl": "KL1", "rec": "да", "source": "new", "decision": "проба"}


def lineof(path: Path, frag: str, after: int = 0) -> int:
    """Номер строки (с 1) первой строки файла после `after`, содержащей фрагмент; нет — 0."""
    for i, ln in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if i > after and frag in ln:
            return i
    return 0


def func_span(path: Path, name: str) -> tuple:
    """(первая, последняя строка) функции верхнего уровня; нет — (0, 0)."""
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n.lineno, n.end_lineno
    return 0, 0


def _lines() -> list:
    g = SN.G / "common"
    a, b = func_span(g / "fix_h_r4.py", "accepted_42")
    v0, v1 = func_span(g / "fix_h_r4.py", "_validate")
    return [("acc_from", a), ("acc_to", b), ("validate_from", v0), ("validate_to", v1), ("validate_verify", lineof(g / "fix_h_r4.py", "S9.IDS + S12.IDS + S13.IDS + S14.IDS", v0)),
            ("build_verify", lineof(g / "fix_h_r4.py", '"verify": S2.verify(')), ("build_nums", lineof(g / "fix_h_r4.py", "nm = {}")), ("apply", lineof(g / "fix_h_r4.py", "def apply(")),
            ("apply_overlay", lineof(g / "fix_h_r4.py", "S15.overlay(S13.overlay(")), ("release", lineof(g / "fix_h_r4.py", "RELEASE = ")), ("teams", lineof(g / "fix_h_src.py", "TEAMS = {")),
            ("code_files", lineof(g / "fix_h_src.py", "def code_files")), ("plan_kal", lineof(g / "fix_h.py", "S.read_kal()")), ("id_in", lineof(g / "fix_h_ver.py", "def _id_in")),
            ("registry_status", lineof(g / "fix_h_ver.py", "def registry_status")), ("reestr_eq", lineof(g / "reestr.py", 'r["id"] == id and r.get("h") == h'))]


def _overlay_delta(name: str) -> str:
    """Сколько строк добавляет наложение, лежащее в `FIX/<name>`, в `R4.apply`-цепочке наложений (читается `S15.overlay`∘`S13`∘`S12`); без записи в проект."""
    from models_v2.gl3v.common import fix_h_r4 as R4, fix_h_s12 as S12, fix_h_s13 as S13, fix_h_s15 as S15  # noqa: PLC0415
    base = R4._read(SN.FX / R4.SPEC) if (SN.FX / R4.SPEC).exists() else []
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "FIX"
        d.mkdir()
        with open(d / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(OVERLAY_ROW), lineterminator="\n")
            w.writeheader()
            w.writerow(OVERLAY_ROW)
        try:
            return str(len(S15.overlay(S13.overlay(S12.overlay(base, Path(td)), Path(td)), Path(td))) - len(base))
        except ValueError as e:
            return f"ValueError: {str(e)[:80]}"


def _validate_blockers(force_accepted: bool) -> str:
    """Препятствия `fix_h_r4._validate` для версии из заготовки (рекомендованная простая, проверка в состоянии PENDING); `force_accepted` — решение (42) подменено на True (в памяти, на время вызова)."""
    from models_v2.gl3v.common import fix_h_r4 as R4  # noqa: PLC0415
    v = {"model": "XGBoost", "recommended": True, "role": "simple", "series_id": SN.IDENT, "kl": "KL1", "problems": [], "verify": {"raw": R4.PENDING, "kl": R4.PENDING, "required": R4.PENDING}, "numbers": {"m17_dev": 0.0}}
    orig = R4.accepted_42
    if force_accepted:
        R4.accepted_42 = lambda *a, **k: True
    try:
        return " | ".join(x.split(": ", 1)[-1] for x in R4._validate("T2", SN.H, [v], SN.FX))
    finally:
        R4.accepted_42 = orig


def _cyr_probes() -> list:
    from models_v2.gl3v.common import fix_h_ver as V  # noqa: PLC0415
    rows = [(SN.IDENT, V.map_verdict("воспроизведено с замечаниями"), "воспроизведено с замечаниями", "x")]
    ok = lambda ids: V.registry_status(rows, ids) is not None  # noqa: E731
    return [("id_in_cyr", V._id_in(f"`{SN.IDENT}`", SN.IDENT)), ("id_in_lat", V._id_in(f"`{SN.IDENT}`", LATIN)), ("status_cyr", ok((SN.IDENT,))), ("status_lat", ok((LATIN,))),
            ("codepoint", f"U+{ord(SN.IDENT[-2]):04X}")]


def probes() -> list:
    """Тройки (kind, key, value) для снимка: пробы кода выпуска и номера строк (kind `line`)."""
    from models_v2.gl3v.common import fix_h_r4 as R4, fix_h_src as FS, fix_h_s12 as S12, fix_h_s13 as S13, fix_h_s15 as S15  # noqa: PLC0415
    from models_v2.gl3v.m7z import frz  # noqa: PLC0415
    grp = {frz.rel(f) for f in FS.code_files("T2", True)}
    ids = R4.S9.IDS + R4.S12.IDS + R4.S13.IDS + R4.S14.IDS
    rel = [("acc_lad", R4.accepted_42(FS.DOCS, SN.H, SN.IDENT, "KL1")), ("acc_i5", R4.accepted_42(FS.DOCS, SN.H, "UPR8.XG5.I5", "KL1")), ("in_ids", SN.IDENT in ids),
           ("blockers_plain", _validate_blockers(False)), ("blockers_forced", _validate_blockers(True)), ("overlay_files", " ".join((S12.SPEC12, S13.SPEC13, S15.SPEC14))),
           ("delta_r14", _overlay_delta("FIX_R14_SPEC.csv")), ("delta_r15", _overlay_delta("FIX_R15_SPEC.csv")), ("release_no", R4.RELEASE), ("teams_t2", " ".join(FS.TEAMS["T2"][1])),
           ("group_lest_files", sum(f.startswith("models_v2/gl3v/lest_xg5/") for f in grp)), ("group_t2s5_calc", "models_v2/gl3v/t2s5/calc.py" in grp), ("group_n", len(grp))]
    return [("release", k, v) for k, v in rel + _cyr_probes()] + [("line", k, v) for k, v in _lines()]


def table(F: dict) -> tuple:
    """Таблица `h5_release.csv` из фактов снимка: пункт, место в коде выпуска (путь:строки на момент сборки), что вернул код, вердикт, что нужно, чем проверить."""
    r = lambda k: SN.fact(F, k, "release")  # noqa: E731
    ln = lambda k: SN.fact(F, k, "line")  # noqa: E731
    p = lambda f, a, b=None: f"models_v2/gl3v/common/{f}:{ln(a)}" + (f"–{ln(b)}" if b else "")
    yes = lambda c, no: "подтверждено" if c else no  # noqa: E731
    ID = SN.IDENT
    rows = [
        (1, "решение (42): `accepted_42` для `LAD.*`", p("fix_h_r4.py", "acc_from", "acc_to") + f"; вызов {ln('validate_from')}–{ln('validate_to')}",
         f"accepted_42({ID!r}, h=5) = {r('acc_lad')}; у `UPR8.XG5.I5` = {r('acc_i5')}; `_validate` с этой версией: «{r('blockers_plain')}»",
         yes(r("acc_lad") == "False", "опровергнуто: код выпуска изменён после сборки"), "ветка для префикса `LAD.` с источником решения (Ж-348 п. 4, `lestnicy/XG5/rezultat/RESHENIE.csv`)",
         f"`fix_h_r4.accepted_42(DOCS, 5, {ID!r}, 'KL1')` → True"),
        (2, "вердикт проверки для `LAD.*` не читается", p("fix_h_r4.py", "build_verify") + f"; {ln('validate_verify')}",
         f"{ID!r} в списках `IDS` (S9+S12+S13+S14): {r('in_ids')}; `_validate` при подменённом (42): «{r('blockers_forced') or 'препятствий нет'}» — статус остаётся «ждёт проверки (Р4-V)»",
         yes(r("in_ids") == "False" and r("blockers_forced") == "", "опровергнуто: версия в `IDS` или проверка вердикта сработала"),
         "`verify(sid)` и `IDS` для версии; строка `VERIFY_STATUS_ITOG.csv` без этого не читается", "`fix_h_r4.build_new` → `verify.required.status` ∈ {«воспроизведено», «с замечаниями»}"),
        (3, "наложения читаются только R12–R14; `RELEASE`", p("fix_h_r4.py", "apply_overlay") + f"; {ln('release')}",
         f"имена файлов: {r('overlay_files')}; `RELEASE` = {r('release_no')}; проба: файл `FIX_R14_SPEC.csv` с заготовкой добавляет {r('delta_r14')} строк, `FIX_R15_SPEC.csv` — {r('delta_r15')}",
         yes(r("delta_r15") == "0" and r("delta_r14") == "1", "опровергнуто: код наложений изменён после сборки"), "модуль наложения следующего выпуска (образец `fix_h_s15`), подключение в `apply`, `RELEASE`",
         "проба в `h5_main --gotovnost` не пишет; после правки `delta_r<N>` = 1"),
        (4, "код обучения XL6 не входит в группу кода T2", p("fix_h_src.py", "teams") + f"; fix_h_src.py:{ln('code_files')} (code_files)",
         f"пакеты группы T2: {r('teams_t2')}; в замыкании группы файлов `lest_xg5/`: {r('group_lest_files')}; `t2s5/calc.py`: {r('group_t2s5_calc')} (файлов группы {r('group_n')})",
         yes(r("group_lest_files") == "0" and r("group_t2s5_calc") == "False", "опровергнуто: группа кода изменена после сборки"), "`lest_xg5`, `t2s5` в `TEAMS['T2']` или `code_sha_closure` пакета в версию манифеста",
         "`fix_h_src.code_files('T2', True)` содержит `lest_xg5/run.py` и `t2s5/calc.py`"),
        (5, "шаг про `KAL_OSN.csv` к версии `source = new` не относится", p("fix_h_r4.py", "build_nums") + f"; fix_h.py:{ln('plan_kal')}",
         "числа новой версии берёт обработчик `NEW[(id, h)](h)` (`m17_*`, `d1_*` из его результата); `read_kal()` — только план прежних версий", "подтверждено по коду (статически)",
         "шаг 3 заменяется обработчиком `NEW` (шаг 6): числа версии = пересчёт из рядов", "`fix_h_r4.build_new` не обращается к `KAL_OSN.csv`"),
        (6, "кириллическая «К» в id", f"common/fix_h_ver.py:{ln('id_in')}, :{ln('registry_status')}; common/reestr.py:{ln('reestr_eq')}",
         f"код символа {r('codepoint')}; `_id_in` находит id в тексте: кириллица {r('id_in_cyr')}, латиница {r('id_in_lat')}; `registry_status` по строке заготовки: кириллица {r('status_cyr')}, латиница {r('status_lat')} (None = «ждёт проверки»); реестр сравнивает id побуквенно (`==`), латинская K — другая пара",
         yes(r("id_in_cyr") == "True" and r("id_in_lat") == "False" and r("status_cyr") == "True" and r("status_lat") == "False", "опровергнуто: поиск по id изменён после сборки"),
         "в заготовках и реестре — только U+041A; проверка кода символа в `--g5` пакета", "`h5_main --g5` и `h5_release.csv` (пробы)")]
    return COLS, [dict(zip(COLS, row)) for row in rows]

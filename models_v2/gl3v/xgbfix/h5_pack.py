"""Лист H5: пакет заморозки — замыкание кода расчёта ступени, файл порядка строк, версия xgboost, файл независимой проверки.

Чистые функции (тесты на синтетике с мутантами); таблицы пакета собирает `h5_calc.compute`, документы — `h5_doc` только из csv.
Замыкание импортов — статический разбор `ast` (включая импорты внутри функций и относительные), только файлы `models_v2/gl3v/**`.
"""
from __future__ import annotations

import ast
import hashlib
from importlib import metadata
from pathlib import Path

PKG = "models_v2.gl3v"
ENTRIES = ("models_v2.gl3v.lest_xg5.run", "models_v2.gl3v.lest_xg5.report")  # расчёт ступени (`run`) и отчёт лестницы (`report`, как у расширенного sha)
VERIFY_REL = "docs/plany/xgb/proverki/VERIFY_H5.md"  # регистр как у файла (на Linux важен)
VERDICTS = ("воспроизведено с замечаниями", "не воспроизведено", "воспроизведено")  # длинное — раньше короткого
TABLE_SECTIONS = ("Числа",)  # разделы проверки, чья таблица «число автора — число проверяющего» цитируется целиком


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def xgboost_version() -> str:
    return metadata.version("xgboost")


# ---- замыкание импортов -------------------------------------------------------------------------------------------------------------------------------------------------
def _file_of(root: Path, name: str) -> Path | None:
    p = root.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").is_file() else None


def _imported(path: Path, root: Path) -> list:
    """Имена модулей `models_v2.gl3v.*`, на которые ссылается файл: `import a.b`, `from a import b` (и `a.b`, если b — модуль), относительные импорты; в том числе внутри функций."""
    pkg = list(path.relative_to(root).with_suffix("").parts[:-1])
    out = []
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                base = ".".join(pkg[: len(pkg) - (n.level - 1)] + ([n.module] if n.module else []))
            out += [base] + [f"{base}.{a.name}" for a in n.names]
    return [m for m in out if m == PKG or m.startswith(PKG + ".")]


def _with_parents(name: str) -> list:
    """Сам модуль и его пакеты от `models_v2.gl3v` (их `__init__.py` исполняются при импорте)."""
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(len(PKG.split(".")), len(parts) + 1)]


def closure(entries=ENTRIES, root: Path | None = None) -> list:
    """Отсортированные пути (от корня, через `/`) файлов `models_v2/gl3v/**`, достижимых по импортам от `entries`."""
    root = Path(root)
    seen, todo = set(), list(entries)
    while todo:
        for name in _with_parents(todo.pop()):
            p = _file_of(root, name)
            if p is None or p in seen:
                continue
            seen.add(p)
            todo += _imported(p, root)
    return sorted(p.relative_to(root).as_posix() for p in seen)


def closure_sha(files: list, root: Path) -> str:
    """sha256 замыкания: `<путь>:<байты файла>` по отсортированным путям (формат — как у `lest_xg5.spec.code_sha`)."""
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f"{f}:".encode() + (Path(root) / f).read_bytes())
    return h.hexdigest()


TOOLING = "models_v2/gl3v/common/fix_h"  # инструменты выпуска: в замыкание попали через ленивый импорт; их правка основной линией — замечание, а не красное


def closure_drift(rec: dict, root: Path) -> tuple:
    """Живое замыкание против записанного {файл: sha256}: (жёсткие, мягкие) строки. Мягкие — файлы `common/fix_h*.py` (инструменты выпуска), жёсткие — всё остальное (код расчёта и данные ступени)."""
    live = closure(root=root)
    diff = [(f, "нет в пакете") for f in live if f not in rec] + [(f, "нет в замыкании") for f in rec if f not in live]
    diff += [(f, "sha256 изменился") for f in live if f in rec and (Path(root) / f).is_file() and sha256_file(Path(root) / f) != rec[f]]
    hard = [f"{f}: {why}" for f, why in diff if not f.startswith(TOOLING)]
    return hard, [f"{f}: {why}" for f, why in diff if f.startswith(TOOLING)]


# ---- файл независимой проверки ------------------------------------------------------------------------------------------------------------------------------------------
def verdict_of(text: str) -> str:
    """Вердикт — начало первой строки файла проверки (одно из `VERDICTS`); иначе пусто."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    return next((v for v in VERDICTS if first.startswith(v)), "")


def _sections(text: str) -> list:
    """[(заголовок раздела `## …`, строки раздела без заголовка)]."""
    out = []
    for ln in text.splitlines():
        if ln.startswith("## "):
            out.append((ln[3:].strip(), []))
        elif out:
            out[-1][1].append(ln)
    return out


def _first_block(lines: list) -> list:
    """Первый непрерывный блок непустых строк раздела, не являющихся строками таблицы."""
    blk = []
    for ln in lines:
        if ln.strip() and not ln.startswith("|"):
            blk.append(ln)
        elif blk:
            break
    return blk


def verify_rows(text: str, sha: str) -> list:
    """Строки `h5_verify.csv` (kind, section, text): файл, sha256, вердикт, первая строка, по каждому нумерованному разделу — первый блок (и таблица сравнения чисел — у «Числа»),
    разделы «Замечания» и «Что не проверено» — дословно. Пустой `text` (файла нет) — строка kind=file без sha и вердикта."""
    rows = [{"kind": "file", "section": "", "text": VERIFY_REL}, {"kind": "sha256", "section": "", "text": sha}, {"kind": "verdict", "section": "", "text": verdict_of(text)},
            {"kind": "head", "section": "", "text": text.strip().splitlines()[0] if text.strip() else ""}]
    for title, lines in _sections(text):
        if "Замечания" in title:
            rows += [{"kind": "remark", "section": title, "text": ln} for ln in lines if ln.strip()]
        elif "Что не проверено" in title:
            rows += [{"kind": "notchecked", "section": title, "text": ln} for ln in lines if ln.strip()]
        else:
            rows += [{"kind": "block", "section": title, "text": ln} for ln in _first_block(lines)]
            if any(t in title for t in TABLE_SECTIONS):
                rows += [{"kind": "table", "section": title, "text": ln} for ln in lines if ln.startswith("|")]
    return rows


def status_row(rows: list) -> dict:
    """Заготовка строки `VERIFY_STATUS_ITOG.csv` из `verify_rows`: вердикт и sha256 — как посчитал генератор; время вносит дирижёр при записи строки."""
    g = lambda k: next((r["text"] for r in rows if r["kind"] == k), "")  # noqa: E731
    head = g("head")
    return {"вердикт": g("verdict"), "sha256": g("sha256"), "время": "<ДД.ММ ЧЧ:ММ — время записи строки дирижёром>",
            "примечание": f"{VERIFY_REL}: " + (head.split(" — ", 1)[1] if " — " in head else head)}


def verify_drift(rows: list, current_sha: str) -> str | None:
    """Понятная строка, если файл проверки изменился после сборки пакета (sha256 в `h5_verify.csv` ≠ текущему), иначе None."""
    rec = next((r["text"] for r in rows if r["kind"] == "sha256"), "")
    if rec == current_sha:
        return None
    return (f"файл проверки {VERIFY_REL} изменился после сборки пакета (sha256 в пакете {rec[:12] or '—'}…, сейчас {current_sha[:12] or '—'}…): "
            "пересоберите пакет (`h5_main --write`) и сверьте вердикт и числа проверяющего с карточкой")

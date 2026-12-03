"""Материалы презентации (лист Р4-PRES): `SLAJD_<н>.md` по слайдам 3–7, 13, 14, 16, 24, 25, `PRES_INDEX.md`, снимок входов.

CLI: `python3 -W ignore -m models_v2.gl3v.pres.build --write | --check`.
`--write` строит все слайды в памяти, проверяет правила подписи (`claims`), затем пишет файлы и `PRES_SNAPSHOT.json` (sha входов и выходов).
`--check` ничего не пишет: входы с иным sha, чем в снимке, — «нужен --write» (класс № 178); иначе пересборка должна совпасть с файлами побайтно.
Любой иной флаг или вызов без флага — отказ rc 2 без записи.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from . import claims
from .s_oth import slide14, slide16, slide24, slide25
from .s_res import SIMPLE, slide7, slide13
from .s_text import slide3, slide4, slide5, slide6
from .simple import problems7
from .src import GL, ROOT, BuildError, Src

SLIDES = ((3, slide3), (4, slide4), (5, slide5), (6, slide6), (7, slide7), (13, slide13), (14, slide14), (16, slide16), (24, slide24), (25, slide25))
NEED_SIMPLE = {7: 5, 25: 3}  # носители «HAR-J (простая)»: слайд 7 — график 1 + таблица М17 full h1, h5 (2) + таблица статуса цели h1, h5 (2); слайд 25 — по метрике (3)
WIDE_ROWS = {7: 1, 25: 3}  # из них строк сразу по трём горизонтам (график; метрики слайда 25); остальные — с горизонтом в подписи: h1, h5 дважды на слайде 7
SNAP_NAME = "PRES_SNAPSHOT.json"
INDEX = "PRES_INDEX.md"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def need_simple(num: int, text: str) -> list[str]:
    """(142): на слайдах 7 и 25 рядом с гибридом есть строки «HAR-J (простая)» на h1 и h5 (в таблице слайда 7 и графике — строкой, в слайде 25 — по метрике), на h22 их нет."""
    if num not in NEED_SIMPLE:
        return []
    bad, labelled, wide = [], [], []
    for ln in text.splitlines():
        if not ln.startswith("|") or SIMPLE not in ln:
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells[0].startswith(f"{SIMPLE} h"):  # строка таблицы с горизонтом в подписи
            labelled.append(cells[0][len(SIMPLE) + 2:])
        elif SIMPLE in cells[:2]:  # график (слайд 7) и таблица метрик (слайд 25): три пары «было / итог» после подписи
            wide.append(cells[cells.index(SIMPLE) + 1:][:6])
    want_lab = ["1", "1", "5", "5"] if num == 7 else []
    if sorted(labelled) != want_lab:
        bad.append(f"(142): строки «{SIMPLE} h…» — {sorted(labelled)}, нужно {want_lab} (h1 и h5, h22 нет)")
    if len(wide) != WIDE_ROWS[num]:
        bad.append(f"(142): строк «{SIMPLE}» по трём горизонтам {len(wide)}, нужно {WIDE_ROWS[num]}")
    for w in wide:
        if len(w) < 6 or w[1] == "—" or w[3] == "—" or w[4] != "—" or w[5] != "—":
            bad.append(f"(142): строка «{SIMPLE}» — число на h1 и h5, прочерк на h22; получено {w}")
    return bad


def render_all(src: Src) -> dict[str, str]:
    """Все выходы в памяти; нарушение правил подписи или пустой вход — BuildError (запись не начинается)."""
    out, meta = {}, []
    for num, fn in SLIDES:
        s = fn(src)
        text = s.render()
        bad = claims.check_text(text) + claims.check_window(text) + claims.check_ceiling(text)
        bad += need_simple(num, text)
        if num == 7:  # (144) в: числа простой строки — по ряду роли simple манифеста, не по пути построения слайда
            bad += problems7(text, src, SIMPLE)
        if bad:
            raise BuildError(f"слайд {num}: " + "; ".join(bad))
        out[f"SLAJD_{num}.md"] = text
        meta.append((num, s.title, s.status))
    out[INDEX] = render_index(meta)
    return out


def render_index(meta: list) -> str:
    cnt = Counter(m[2] for m in meta)
    rows = [f"| {n} | {t} | {st} | `SLAJD_{n}.md` |" for n, t, st in meta]
    return "\n".join([
        "# PRES — материалы презентации (лист Р4-PRES, волна 4f)", "",
        "Генерируется `models_v2/gl3v/pres/build.py --write`; руками не править. Числа — только из ячеек-источников (указаны в каждом слайде). "
        "PPTX в проекте нет: первоначальные утверждения — по `ORIGINAL.md`; карта слайдов — блок Ж-314 п. 13.", "",
        "| слайд | тема | статус | файл |", "|---|---|---|---|", *rows, "",
        f"Слайдов в комплекте: {len(meta)}. Статусы: " + ", ".join(f"{k} — {v}" for k, v in sorted(cnt.items())) + ".", "",
        "Слайды со стратегиями, портфелями, МСП и экономической ценностью не пересчитывались; помечены «требует обновления главы 4».",
        "Гибрид — каналы выпуска FIX (по одному на h; id — в блоке `hybrid` манифеста и в подписи каждого слайда, (114)); статус H1 по горизонтам — по `STAT/FINAL_ZH5.csv`, не по достижению цели.", ""])


def snapshot(src: Src, out: dict[str, str]) -> str:
    return json.dumps({"inputs": dict(sorted(src.used.items())), "outputs": {k: sha(v) for k, v in sorted(out.items())}},
                      ensure_ascii=False, indent=1) + "\n"


def write(root: Path = ROOT, out_dir: Path | None = None, overlay: dict | None = None) -> list[str]:
    src = Src(root, overlay)
    out = render_all(src)
    d = Path(out_dir) if out_dir else Path(root) / GL / "PRES"
    d.mkdir(parents=True, exist_ok=True)
    for name, text in out.items():
        (d / name).write_text(text, encoding="utf-8")
    (d / SNAP_NAME).write_text(snapshot(src, out), encoding="utf-8")
    return sorted(out)


def check(root: Path = ROOT, out_dir: Path | None = None, overlay: dict | None = None) -> list[str]:
    """Расхождения (пусто — всё совпало). Ничего не пишет."""
    d = Path(out_dir) if out_dir else Path(root) / GL / "PRES"
    snap_path = d / SNAP_NAME
    if not snap_path.exists():
        return [f"нет {SNAP_NAME}: нужен --write"]
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    src = Src(root, overlay)
    try:
        out = render_all(src)
    except BuildError as e:
        return [f"сборка отказала: {e}"]
    probs = [f"вход изменился после снимка: {k} — нужен --write" for k, v in src.used.items() if snap["inputs"].get(k) != v]
    probs += [f"вход снимка не читается сборкой: {k}" for k in snap["inputs"] if k not in src.used]
    for name, text in out.items():
        f = d / name
        if not f.exists():
            probs.append(f"нет файла {name}")
        elif f.read_text(encoding="utf-8") != text:
            probs.append(f"{name}: файл не совпадает с пересборкой из входов")
    return probs


def main(argv: list[str]) -> int:
    args = argv[1:]
    if args not in (["--write"], ["--check"]):
        sys.stderr.write("usage: python3 -m models_v2.gl3v.pres.build --write | --check\n")
        return 2
    try:
        if args == ["--write"]:
            names = write()
            print("записано: " + ", ".join(names))
            return 0
        probs = check()
    except BuildError as e:
        sys.stderr.write(f"отказ: {e}\n")
        return 1
    for p in probs:
        print("КРАСНОЕ:", p)
    print("OK" if not probs else f"расхождений: {len(probs)}")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

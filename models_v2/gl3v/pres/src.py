"""Входы листа Р4-PRES: чтение CSV/MD с учётом источника, форматирование ячеек, цитаты первоначальных слайдов."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GL = "docs/otchety/gl3v"
FINAL = f"{GL}/STAT/FINAL_ZH5.csv"
BLOCK = "docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md"
V8 = "moex_volatility/scripts/create_presentation_v8.py"
ORIG = f"{GL}/PRES/ORIGINAL.md"
SOSTAV = f"{GL}/DATA/SOSTAV_17.md"
DATA_PY = "models_v2/gl3v/common/data.py"


class BuildError(RuntimeError):
    """Вход отсутствует, неоднозначен или нарушает правило подписи (отказ без записи)."""


def tab(n: str) -> str:
    return f"{GL}/TAB/TAB_ITOG_{n}.csv"


def tab_md(n: str) -> str:
    return f"{GL}/TAB/TAB_ITOG_{n}.md"


def fig(n: str) -> str:
    return f"{GL}/FIG/FIG_ITOG_{n}.csv"


def cm(s: str) -> str:
    """Десятичная запятая; строка источника не округляется."""
    return (s or "").strip().replace(".", ",")


def nd(s: str, k: int) -> str:
    """Число из источника с k знаками; пусто — «нет»; не число — как есть."""
    s = (s or "").strip()
    if not s:
        return "нет"
    try:
        return f"{float(s):.{k}f}".replace(".", ",")
    except ValueError:
        return cm(s)


def q4(s: str) -> str:
    return nd(s, 4)


def q3(s: str) -> str:
    return nd(s, 3)


def q2(s: str) -> str:
    return nd(s, 2)


class Src:
    """Файлы входов. `overlay` подменяет текст файла (для тестов-мутантов); `used` — реально прочитанное."""

    def __init__(self, root: Path = ROOT, overlay: dict | None = None):
        self.root = Path(root)
        self.overlay = overlay or {}
        self.used: dict[str, str] = {}
        self.touched: dict = {}  # строки R11, прочитанные текущим слайдом (окно 2022–2025); слайд сбрасывает при создании

    def text(self, rel: str) -> str:
        t = self.overlay[rel] if rel in self.overlay else (self.root / rel).read_text(encoding="utf-8")
        self.used[rel] = hashlib.sha256(t.encode("utf-8")).hexdigest()
        return t

    def rows(self, rel: str) -> list[dict]:
        return list(csv.DictReader(io.StringIO(self.text(rel))))

    def row(self, rel: str, starts: dict | None = None, **eq) -> dict:
        """Ровно одна строка: eq — точное равенство столбцов, starts — начало значения столбца."""
        starts = starts or {}
        hit = [r for r in self.rows(rel)
               if all(r.get(k) == v for k, v in eq.items()) and all((r.get(k) or "").startswith(v) for k, v in starts.items())]
        if len(hit) != 1:
            raise BuildError(f"{rel}: условию {eq} {starts} соответствует строк: {len(hit)} (нужна одна)")
        return hit[0]

    def lines(self, rel: str) -> list[str]:
        return self.text(rel).splitlines()

    def quotes(self, num: int) -> list[tuple[str, str]]:
        """Цитаты первоначального слайда `num` из ORIGINAL.md; каждая обязана дословно быть в своём файле."""
        out = []
        for ln in self.lines(ORIG):
            parts = [p.strip() for p in ln.split("|", 2)]
            if len(parts) == 3 and parts[0].isdigit() and int(parts[0]) == num:
                if parts[2] not in self.text(parts[1]):
                    raise BuildError(f"{ORIG}: цитаты нет дословно в {parts[1]}: {parts[2][:50]}")
                out.append((parts[1], parts[2]))
        if not out:
            raise BuildError(f"{ORIG}: нет цитат слайда {num}")
        return out

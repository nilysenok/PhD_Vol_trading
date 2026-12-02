"""Чтение входов генератора OTD: каждый прочитанный файл запоминается с sha256 (для шапки таблицы)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = "docs/otchety/gl3v/"
DASH = "—"


class OtdError(Exception):
    """Источник не найден или не проходит правила: сборка отказывает, ничего не пишет."""


def fmt(x, nd: int = 4) -> str:
    """Число с десятичной запятой; нет числа — тире."""
    if x is None or x == "" or x != x:
        return DASH
    return f"{float(x):.{nd}f}".replace(".", ",")


def fp(x) -> str:
    """p-значение: четыре знака, малые — в экспоненциальной записи."""
    v = num(x)
    if v is None:
        return DASH
    return fmt(v, 4) if v >= 1e-3 or v == 0 else f"{v:.1e}".replace(".", ",")


def num(s):
    """Строка источника -> float или None (пусто, тире, не число)."""
    try:
        return float(str(s).replace(",", ".").strip())
    except ValueError:
        return None


def cell(s) -> str:
    """Ячейка таблицы markdown: без переводов строки и вертикальных черт."""
    return str(s).replace("\n", " ").replace("|", "¦")


class Src:
    """Корень данных + журнал прочитанного. `scope()` собирает входы одной таблицы."""

    def __init__(self, root: Path = ROOT, closed: int | None = None):
        """`closed` — номер закрытого выпуска: манифесты FIX берутся из архива `FIX/arhiv/` этого выпуска, прочие входы — из `OTD/arhiv/R<n>/` (если файл там есть), иначе живые. Во входы пишется прежний путь."""
        self.root = Path(root)
        self.closed = closed
        self._scopes: list = []

    def real(self, rel: str) -> str:
        """Путь, который читается вместо `rel` для закрытого выпуска (класс № 178/215); живой выпуск — `rel`."""
        if self.closed is None:
            return rel
        m = re.fullmatch(re.escape(P) + r"FIX/FIX_h(\d+)\.json", rel)
        if m:
            for p in sorted((self.root / P / "FIX/arhiv").glob(f"FIX_h{m.group(1)}_*.json")):
                if json.loads(p.read_text(encoding="utf-8")).get("release") == self.closed:
                    return str(p.relative_to(self.root))
            raise OtdError(f"нет архива FIX_h{m.group(1)}_*.json выпуска R{self.closed}")
        if rel.startswith(P):
            a = f"{P}OTD/arhiv/R{self.closed}/{rel[len(P):]}"
            if (self.root / a).is_file():
                return a
        elif rel.startswith("docs/zadaniya/"):  # постановка владельца вне `docs/otchety/gl3v/`: копия в архиве выпуска (`OTD/arhiv/R<n>/ZADANIYA/`)
            a = f"{P}OTD/arhiv/R{self.closed}/ZADANIYA/{rel[len('docs/zadaniya/'):]}"
            if (self.root / a).is_file():
                return a
        return rel

    def text(self, rel: str) -> str:
        p = self.root / self.real(rel)
        if not p.is_file():
            raise OtdError(f"нет файла {rel}")
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        for sc in self._scopes:
            sc[rel] = sha
        return data.decode("utf-8")

    def text_part(self, rel: str, pick, label: str) -> str:
        """Часть текстового файла, выбранная `pick(текст)`; во входы идёт sha256 только выбранной части: файл дописывают чужие листы (класс № 178 / 215)."""
        p = self.root / self.real(rel)
        if not p.is_file():
            raise OtdError(f"нет файла {rel}")
        out = pick(p.read_text(encoding="utf-8"))
        sha = hashlib.sha256(out.encode("utf-8")).hexdigest()
        for sc in self._scopes:
            sc[f"{rel} [{label}]"] = sha
        return out

    def git_text(self, rev: str, rel: str) -> str:
        """Файл `rel` в коммите `rev` (`git show`): выход закрытого выпуска, которого нет в живом дереве; sha256 записывается во входы."""
        r = subprocess.run(["git", "-C", str(self.root), "show", f"{rev}:{rel}"], capture_output=True)
        if r.returncode != 0:
            raise OtdError(f"нет файла {rel} в коммите {rev}")
        sha = hashlib.sha256(r.stdout).hexdigest()
        for sc in self._scopes:
            sc[f"{rel} @ git {rev}"] = sha
        return r.stdout.decode("utf-8")

    def raw_sha(self, rel: str) -> str | None:
        """sha256 байтов бинарного файла (ряд parquet) во входы; файла нет — None (проверка по рядам тогда не выполняется)."""
        p = self.root / self.real(rel)
        if not p.is_file():
            return None
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        for sc in self._scopes:
            sc[rel] = sha
        return sha

    def csv(self, rel: str) -> list:
        return list(csv.DictReader(io.StringIO(self.text(rel))))

    def csv_part(self, rel: str, pick, label: str) -> list:
        """Строки csv, выбранные `pick(строка)`; во входы идёт sha256 только выбранных строк: файл дописывают чужие листы (класс № 178 / 215)."""
        p = self.root / self.real(rel)
        if not p.is_file():
            raise OtdError(f"нет файла {rel}")
        rows = [r for r in csv.DictReader(io.StringIO(p.read_text(encoding="utf-8"))) if pick(r)]
        sha = hashlib.sha256(repr([sorted((str(k), str(v)) for k, v in r.items()) for r in rows]).encode()).hexdigest()
        for sc in self._scopes:
            sc[f"{rel} [{label}]"] = sha
        return rows

    def json(self, rel: str):
        return json.loads(self.text(rel))

    def lines(self, rel: str) -> list:
        return self.text(rel).split("\n")

    def scope(self):
        src = self

        class _S:
            def __enter__(s):
                s.used = {}
                src._scopes.append(s.used)
                return s.used

            def __exit__(s, *a):
                src._scopes.remove(s.used)
        return _S()


def release(src: Src) -> int:
    """Номер выпуска — из манифестов FIX (для закрытого выпуска — из его архива); манифесты разных выпусков или без номера — отказ. Номер выпуска в текст не вписывается литералом."""
    rels = {h: src.json(P + f"FIX/FIX_h{h}.json").get("release") for h in (1, 5, 22)}
    got = set(rels.values())
    if len(got) != 1 or not isinstance(next(iter(got)), int):
        raise OtdError(f"манифесты FIX разных выпусков или без номера выпуска: {rels}")
    return next(iter(got))


def need(rows: list, what: str, **kw) -> dict:
    """Ровно одна строка списка dict с равенством по ключам kw; иначе отказ."""
    got = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    if len(got) != 1:
        raise OtdError(f"{what}: нужна одна строка {kw}, найдено {len(got)}")
    return got[0]


def md_row(text: str, first: str, start: int = 0) -> list | None:
    """Первая строка таблицы markdown после строки `start` с первой ячейкой == first -> список ячеек."""
    for ln in text.split("\n")[start:]:
        if ln.startswith("|"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if c and c[0] == first:
                return c
    return None


def line_after(text: str, pattern: str) -> int:
    """Номер (с 0) первой строки, где есть регулярное выражение; нет — отказ."""
    for i, ln in enumerate(text.split("\n")):
        if re.search(pattern, ln):
            return i
    raise OtdError(f"нет строки по образцу {pattern!r}")

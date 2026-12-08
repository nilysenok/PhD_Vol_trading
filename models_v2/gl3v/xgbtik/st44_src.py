"""Лист ЗК-Л3 (блок X-032): источники приложения `PRILOZHENIE.md` — только csv и тексты пакета; чисел здесь нет. Пути собраны в `Doc`: тесты подменяют каталог копией с изменёнными числами.
Данные после 27.02.2026 не читаются, новые пары не открываются."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .consts import DOC
from .st40_exact import fix
from .st40_src import num, rows

FILES = {"tri": "zakrytie/TRI_STROKI.csv", "stroki": "zakrytie/STROKI_SRAVNENIYA.csv", "vyhod": "zakrytie/VYHODNYE.csv", "popytki": "POPYTKI.csv", "prosm": "PROSMOTRY.csv",
         "godam": "itog_x026/PO_GODAM.csv", "tikery": "itog_x026/TIKERY.csv", "period": "itog_x026/PERIOD2.csv", "sravn": "itog_x026/SRAVNENIE_K14.csv", "vybor": "krug_11/VYBOR_K11.csv",
         "umol11": "krug_11/UMOLCHANIYA.md", "umol10": "krug_10/UMOLCHANIYA.md", "zhurnal": "../ZHURNAL.md", "blok": "zadaniya/X032_blok.md"}
CSV = ("tri", "stroki", "vyhod", "popytki", "prosm", "godam", "tikery", "period", "sravn", "vybor")


@dataclass(frozen=True)
class Doc:
    doc: Path = DOC

    def path(self, key: str) -> Path:
        return (self.doc / FILES[key]).resolve()

    def rows(self, key: str, delim: str = ";") -> list:
        return fix(key, rows(self.path(key), delim), self.path(key))

    def text(self, key: str) -> str:
        return self.path(key).read_text(encoding="utf-8")

    def sha(self, key: str) -> str:
        return hashlib.sha256(self.path(key).read_bytes()).hexdigest()


def n(s) -> float:
    return num(s)

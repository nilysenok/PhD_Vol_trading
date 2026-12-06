"""HARJ-PRIL: оформление файлов приложения к главе 3. Число — десятичная запятая, минус «−»; таблица — не шире 60 знаков; у каждой таблицы подпись «Таблица П.<буква>.<n>. …» и ровно одна фраза вывода строкой «Вывод: …».
Документ собирает `Doc`; разбор готового текста обратно (`parse`) нужен проверкам формы и чисел (`pr_forma`, `pr_chisla`)."""
from __future__ import annotations

import re

WIDTH = 60
MINUS = "−"
CAPTION = re.compile(r"^\*\*Таблица П\.(?P<f>[а-з])\.(?P<n>\d+)\. (?P<t>.+)\*\*$")
CONCL = "Вывод: "


def num(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",").replace("-", MINUS)


def pct(x: float, nd: int = 1) -> str:
    """Со знаком (+/−); число, округляемое до нуля, — «0,0» без знака."""
    if round(x, nd) == 0:
        return num(0.0, nd)
    return f"{x:+.{nd}f}".replace(".", ",").replace("-", MINUS)


def plain(x: float, nd: int = 2) -> str:
    """Без знака плюс (доли, D)."""
    return num(x, nd)


def dnum(x: float, nd: int = 3) -> str:
    """D, %: `nd` знаков; если округление совпало бы с границей планки (1; 1,5; 2), хотя число её не достигает (1,99996), — пять знаков."""
    if any(f"{x:.{nd}f}" == f"{t:.{nd}f}" and abs(x - t) > 1e-9 for t in (1.0, 1.5, 2.0)):
        return num(x, 5)
    return num(x, nd)


def val(cell: str) -> float:
    """Обратно: «−1,41» → -1.41 (для проверок)."""
    return float(cell.replace(MINUS, "-").replace(",", ".").replace("+", ""))


def md_table(head: list, rows: list) -> list:
    """Строки таблицы; ширина > 60 — ошибка сборки (таблицу надо делить, а не сокращать молча)."""
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    bad = [x for x in L if len(x) > WIDTH]
    if bad:
        raise ValueError(f"таблица шире {WIDTH}: {len(bad[0])} знаков: {bad[0]}")
    return L


def one_phrase(s: str) -> bool:
    """Ровно одна фраза: непустая, оканчивается точкой, внутри нет «. » / «? » / «! », нет переводов строки."""
    return s.endswith(".") and "\n" not in s and not re.search(r"[.!?]\s", s[:-1]) and len(s) > 3


class Doc:
    """Файл приложения: заголовок, шапка (статус, версия, источники), абзацы и таблицы «подпись — таблица — вывод»."""

    def __init__(self, letter: str, title: str, head: list):
        self.letter, self.n, self.lines = letter, 0, [f"# {title}", ""] + [x for h in head for x in (h, "")]

    def para(self, text: str) -> None:
        self.lines += [text, ""]

    def table(self, caption: str, head: list, rows: list, conclusion: str) -> None:
        if not one_phrase(conclusion):
            raise ValueError(f"вывод — не одна фраза: {conclusion!r}")
        self.n += 1
        self.lines += [f"**Таблица П.{self.letter}.{self.n}. {caption}**", ""] + md_table(head, rows) + ["", CONCL + conclusion, ""]

    def text(self) -> str:
        return "\n".join(self.lines).rstrip("\n") + "\n"


def parse(text: str) -> list:
    """[{'letter', 'n', 'caption', 'head', 'rows', 'conclusions'}]: таблицы файла и строки «Вывод:» между подписью и следующей подписью."""
    L, out, i = text.splitlines(), [], 0
    while i < len(L):
        m = CAPTION.match(L[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while j < len(L) and not L[j].startswith("|"):
            j += 1
        k = j
        while k < len(L) and L[k].startswith("|"):
            k += 1
        cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in L[j:k]]
        end = next((q for q in range(k, len(L)) if CAPTION.match(L[q])), len(L))
        out.append({"letter": m["f"], "n": int(m["n"]), "caption": m["t"], "head": cells[0], "rows": cells[2:],
                    "conclusions": [x for x in L[k:end] if x.startswith(CONCL)], "after": [x for x in L[k:end] if x.strip()]})
        i = k
    return out

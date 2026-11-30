"""Р7-K11V, Г-пары направлений Б (h5) и В2 (h22): отчёты `B/C11B_G.md` и `V2/C11V2_G.md` генератором с `--check`. Г-пара — строка реестра (kind = reg) «посчитано до регистрации», без счёта и без ряда; входит в N программы, не в N Холма.

  python3 -W ignore -m models_v2.gl3v.t4c11v.repg11 --write [B|V2]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c11v.repg11 --check [B|V2]   пересобирает и сверяет с файлами, ничего не пишет

Числа берутся из файлов: пометка регистрации — из ЗАПИСИ в реестре (время, code_sha, params_sha группы, описание-потолок); таблицы Б — из `B/LENS_h5.csv` (линза: `lens --check` сверяет его с пересчётом); таблица В2 — из `V2/diag/out/d4_hyp.txt`.
Подмена числа в файле выхода диагностики или правка скрипта после регистрации не проходит: `--check` и `--write` сверяют текущий `params_sha` группы (скрипты и выходы) с записью реестра (`Drift`, № 182 (б))."""
from __future__ import annotations

import hashlib
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import kadr11 as K, ladder11 as LD, reg11 as RG
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c9 import rep9 as R9

ROOT = chan.ROOT
DOC = ROOT / LD.DOC
DIRS = {"B": DOC / "B", "V2": DOC / "V2"}
GROUP = {"B": LD.G_B, "V2": LD.G_V2}
OUTNAME = {"B": "C11B_G.md", "V2": "C11V2_G.md"}
GOAL = {"B": 0.600, "V2": 0.700}


class Drift(Exception):
    """Скрипты, карточки или выходы группы изменены после регистрации Г-пары."""


def record(group: str, path=reestr.REESTR) -> dict:
    rid = GROUP[group]["id"]
    r = next((x for x in reestr.read(path) if x["kind"] == "reg" and x["id"] == rid), None)
    if r is None:
        raise Drift(f"{rid}: Г-пара не зарегистрирована")
    if r["params_sha"] != RG.params_sha(group):
        raise Drift(f"{rid}: params_sha записи ≠ текущему (скрипты, карточки или выходы группы {group} изменены после регистрации)")
    return r


def n_program(path=reestr.REESTR) -> int:
    rows = reestr.read(path)
    last = max(i for i, r in enumerate(rows) if r["kind"] == "reg" and r["id"].startswith(RG.PREFIXES))
    upto = {(r["id"], r.get("h")) for r in rows[: last + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return len(upto) + reestr.n_prior()


def files_table(group: str) -> pd.DataFrame:
    return pd.DataFrame([dict(файл=str(p.relative_to(DOC)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()[:16], байт=p.stat().st_size) for p in RG.inputs_of(group)])


def lens_tables() -> dict:
    d = pd.read_csv(DIRS["B"] / "LENS_h5.csv")
    return {b: d[d["block"] == b].drop(columns=["block"]).reset_index(drop=True) for b in ("m17", "lens", "conc", "sens")}


def parse_d4(path) -> pd.DataFrame:
    """Первая таблица `d4_hyp.txt` (до пустой строки): «ряд | база | М17 | … | p | … |»."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith("ряд | база"))
    j = next((k for k in range(i, len(lines)) if not lines[k].strip()), len(lines))
    head = [c.strip() for c in lines[i].split(" | ")]
    rows = [[c.strip() for c in s.split(" | ")] for s in lines[i + 1: j]]
    d = pd.DataFrame(rows, columns=head)
    keep = ["ряд", "база", "М17", "М17 базы", "Δ %", "лет лучше", "худший год %", "бумаг", "SE %", "MDE %", "p"]
    return d[keep]


def header(group: str, r: dict, path=reestr.REESTR) -> list:
    g = GROUP[group]
    return [f"Статус: **исследовательский результат, диагностика «посчитано до регистрации»**: строка реестра `{g['id']}` (h = {g['h']}) зарегистрирована {r['time']}, code_sha {r['code_sha'][:12]}, params_sha {r['params_sha'][:12]} "
            f"(из записи регистрации, не из живого модуля, № 230 а). Счёта ступеней нет, ряда нет, числа реестра нет. Г-пара входит в N программы (на момент регистрации = {n_program(path)}), не в N Холма "
            f"(Холм В1 и В2 раздельно, (125); у направления ступеней нет). Все числа SBER — потолок (114): просмотр dev до регистрации, окно 2022–2025 просмотрено. FIX не выпускается.", "",
            f"Описание из записи реестра: {r['note']}", ""]


def md_b(r: dict, path=reestr.REESTR) -> str:
    t = lens_tables()
    m, lens, conc, sens = t["m17"], t["lens"], t["conc"], t["sens"]
    f5 = lambda sc: float(m[(m["scope"] == sc) & (m["series"] == "F5c")]["value"].iloc[0])  # noqa: E731
    body = ["# Гибрид (команда 4), цикл 11, направление Б, h = 5: Г-пара `T4C11B.G` — отказ с доводом (F ≡ F5c C9); линза шоковых дат", ""] + header("B", r, path)
    body += ["## Решение", "", "Ступеней нет: **F ≡ F5c цикла 9** (база основной ветки, (122)); ни одна гипотеза Г1–Г4 не имеет потолка (а) ≥ 0,5 % при (в) ≥ 10/17 (карточка `C11_CARD_h5.md` разд. 2, 4.1). "
             "Ветка Б-P (база P5½) — только при «да» владельца (класс A, ❓ 1 ARH11_B); без него не считается. "
             f"Ориентир цели {GOAL['B']:.3f}: М17 F5c full {f5('full'):.4f} ({100 * (f5('full') / GOAL['B'] - 1):+.2f} % к цели), dev {f5('dev'):.4f} — по линзе ниже (числа CSV). Решение по full — только после принятия на dev.", "",
             "## Линза шоковых дат (печатный инструмент `lens.py`, не ступень и не решение; `LENS_h5.csv`)", "",
             "Шоковые даты — 1 % дат d с наибольшей суммой QLIKE БАЗЫ P5½; adv_шоковые / adv_остальные = 100·(1 − М17_ряда / М17_P5½) на подмножестве строк (плюс — ряд лучше P5½).", "",
             "### М17 рядов (dev, full)", R9.md(m, 5), "", "### Линза: преимущество ряда к P5½ на шоковых датах (value) и на остальных (value2), %", R9.md(lens, 3), "",
             "### Концентрация (full): доля 2022 года (по d) и крупнейшей даты t⁺ в М17 (value — доля, value2 — вклад)", R9.md(conc, 4), "",
             "### Чувствительность full P5½: прогноз ×k на парах с t⁺ ∈ [2022-02-22; 2022-03-24] (value — М17, value2 — прирост %); мера хрупкости метрики, не модель", R9.md(sens, 4), "",
             "## Входы Г-пары (sha256 на момент записи отчёта; совпадают с записью реестра — `--check` отказывает при расхождении)", "", R9.md(files_table("B")), ""]
    return "\n".join(body) + "\n"


def md_v2(r: dict, path=reestr.REESTR) -> str:
    d4 = parse_d4(DIRS["V2"] / "diag/out/d4_hyp.txt")
    fr = K.frame("full")
    dev = K.frame("dev")
    mf, md = K.m17_of(fr, fr["b0"]), K.m17_of(dev, dev["b0"])
    body = ["# Гибрид (команда 4), цикл 11, направление В2, h = 22: Г-пара `T4C11V2H22.G` — отказ с доводом (счёт не открыт по (73)); F ≡ HS22", ""] + header("V2", r, path)
    body += ["## Решение", "", "Ступеней нет: **F ≡ HS22 (B0)**. Ни одно из семейств H-A…H-D не проходит R1 по потолку просмотра (мощность недостаточна или знак против); счёт ступеней не открыт по (73), прецедент C10 h5 (карточка `C11_CARD_h22_V2.md` разд. 3). "
             f"Ориентир цели {GOAL['V2']:.3f}: М17 HS22 full {mf:.4f} ({100 * (mf / GOAL['V2'] - 1):+.2f} % к цели), dev {md:.4f} (ряд цикла 9, PIN; пересчитан кадром `kadr11`).", "",
             "## Таблица потолков просмотра (dev, против HS22; `V2/diag/out/d4_hyp.txt`, первая таблица)", "", "adv = Δ % (плюс — гипотеза лучше базы); p — односторонний DM STAT_CARD; MDE — 2,123·SE.", "", R9.md(d4, 5), "",
             "## Входы Г-пары (sha256: карточка, ARH, скрипты и выходы `diag/out`; совпадают с записью реестра — подмена числа в выходе не проходит `--check`)", "", R9.md(files_table("V2")), ""]
    return "\n".join(body) + "\n"


def outputs(group: str, path=reestr.REESTR) -> dict:
    r = record(group, path)
    return {OUTNAME[group]: md_b(r, path) if group == "B" else md_v2(r, path)}


def main(argv: list) -> None:
    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in DIRS):
        raise SystemExit(__doc__)
    chk = flags[0] == "--check"
    bad = []
    for g in (rest or list(DIRS)):
        try:
            out = outputs(g)
        except Drift as e:
            raise SystemExit(f"расхождение: {e}") from e
        bad += R9.sync(out, chk, DIRS[g])
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Р7-R9: значимость гибрида против сильнейших самостоятельных моделей выпуска FIX R9 (Ж-320 п. 3; STAT_CARD, толкования (98), (121)).

`python3 -W ignore -m models_v2.gl3v.stat.r9_znach --write | --check`. Ничего не считает заново: берёт строки `STAT/FINAL_ZH1.csv` (гибрид против точных версий), `FINAL_ZH1R.csv`
(против рекомендованных простых), `FINAL_ZH2.csv` (GJR / LSTM / GRU — справочное семейство, отдельный Холм) — их считает `stat.final` (DM Харви–Ледбеттера–Ньюбольда с лагом,
односторонний «гибрид лучше», бутстрап `boot.B_MAIN`, Холм по объявленному семейству: число строк семейства и окна = m, N — по своим строкам, не по живому реестру и не по максимуму по ключам, № 178).
Входы снимаются в `STAT/INPUTS/r9_znach_ZH.json` при `--write`; `--check` пересобирает отчёт из снимка (закрытый выпуск не зависит от последующих пересборок живых таблиц), расхождение живых
таблиц со снимком — предупреждение, не отказ. Числа в тексте не вписываются: все — из ячеек источника; вердикт — столбец статуса источника.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = "docs/otchety/gl3v/"
SRC = {"ZH1": P + "STAT/FINAL_ZH1.csv", "ZH1R": P + "STAT/FINAL_ZH1R.csv", "ZH2": P + "STAT/FINAL_ZH2.csv"}
SNAP = P + "STAT/INPUTS/r9_znach_ZH.json"
OUT_MD, OUT_CSV = P + "STAT/R9_ZNACH.md", P + "STAT/R9_ZNACH.csv"
FAM = {"main": "точная (основное семейство, Холм m = число строк)", "recommended": "рекомендованная простая (отдельное семейство)", "reference": "справочное: GJR / LSTM / GRU (отдельный Холм)"}
COLS = ["Окно", "h", "Семейство", "Гипотеза", "Канал гибрида", "База", "М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "DM (HLN)", "p (односторонний)", "p Холма", "p бутстрапа с Холмом", "m семейства", "Статус"]


class ZnachError(Exception):
    pass


def _f(x, nd: int = 4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return f"{v:.{nd}f}".replace(".", ",")


def _p(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return _f(v, 4) if v >= 1e-3 or v == 0 else f"{v:.1e}".replace(".", ",")


def read_live(root: Path) -> dict:
    out = {}
    for k, rel in SRC.items():
        p = root / rel
        if not p.is_file():
            raise ZnachError(f"нет файла {rel} (сначала `stat.final --write`)")
        data = p.read_bytes()
        out[k] = {"sha": hashlib.sha256(data).hexdigest(), "rows": list(csv.DictReader(io.StringIO(data.decode("utf-8"))))}
    return out


def build_rows(inp: dict) -> list:
    rows = []
    for k, fam in (("ZH1", "main"), ("ZH1R", "recommended"), ("ZH2", "reference")):
        sub = [r for r in inp[k]["rows"] if r["data"] == "да"] if "data" in inp[k]["rows"][0] else inp[k]["rows"]
        if not sub:
            raise ZnachError(f"{SRC[k]}: нет строк")
        for w in ("dev", "full"):
            g = [r for r in sub if r["window"] == w]
            m = len(g)
            for r in sorted(g, key=lambda r: (int(r["h"]), r["hyp"])):
                rows.append([w, r["h"], FAM[fam], r["hyp"], r["hybrid"].split(":")[0], r["base"], _f(r["m17_new"]), _f(r["m17_base"]), _f(r["delta_pct"], 3), _f(r["dm_hln"], 3),
                             _p(r["p1"]), _p(r["p_holm"]), _p(r["p_boot_holm"]), str(m), r["status"]])
    return rows


def strongest(inp: dict) -> list:
    """Для каждого h на full — сильнейшая (наименьшая М17) самостоятельная версия среди точных и рекомендованных и значимость гибрида против неё (строка источника)."""
    out = []
    for h in ("1", "5", "22"):
        cand = [r for k in ("ZH1", "ZH1R") for r in inp[k]["rows"] if r["window"] == "full" and r["h"] == h and r.get("data", "да") == "да"]
        b = min(cand, key=lambda r: float(r["m17_base"]))
        out.append(["full", h, b["base"], _f(b["m17_base"]), b["hyp"], r_ch(b), _f(b["m17_new"]), _f(b["delta_pct"], 3), _p(b["p1"]), _p(b["p_holm"]), b["status"]])
    return out


def r_ch(r: dict) -> str:
    return r["hybrid"].split(":")[0]


def text(inp: dict, head: str) -> tuple:
    rows = build_rows(inp)
    st = strongest(inp)
    L = ["# R9 — значимость гибрида против сильнейших самостоятельных моделей (Ж-320 п. 3)", "",
         "Статус: **разработка, после аудита.** Окно full — 2017–2025 (просмотр); окно dev — 2017–2021. Гибрид — канал блока `hybrid` манифеста FIX R9 (подпись канала — в `STAT/FINAL_ZH1.csv`).",
         f"Код: git {head}; модуль `models_v2/gl3v/stat/r9_znach.py`. Генератор: `python3 -W ignore -m models_v2.gl3v.stat.r9_znach --write | --check`.",
         "Входы (sha256, 12 знаков): " + "; ".join(f"`{SRC[k]}` {v['sha'][:12]}" for k, v in sorted(inp.items())) + f"; снимок `{SNAP}`.", "",
         "Методика — `STAT/STAT_CARD.md`: DM Харви–Ледбеттера–Ньюбольда на разности потерь QLIKE (по бумаге-дню, лаг по горизонту), одностороннее «гибрид лучше», бутстрап по блокам; "
         "Холм — внутри семейства и окна, m — число строк семейства в этом окне (по своим строкам). Основное семейство — точные версии (толкование (98), (121)); рекомендованные простые — отдельное семейство; "
         "GJR, LSTM, GRU — справочное семейство с отдельным Холмом (в основное не входит). Статус — столбец источника.", "",
         "## Сильнейшая самостоятельная версия по М17 full на каждом горизонте", "",
         "| Окно | h | Сильнейшая самостоятельная | М17 базы | Гипотеза | Канал гибрида | М17 гибрида | Δ, % | p (односторонний) | p Холма | Статус |", "|" + "---|" * 11]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in st]
    L += ["", "## Все сравнения", "", "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    L += ["| " + " | ".join(str(c).replace("|", "¦") for c in r) + " |" for r in rows]
    L += [""]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    w.writerows(rows)
    return "\n".join(L), buf.getvalue()


def head_sha(root: Path) -> str:
    import subprocess  # noqa: PLC0415
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else "нет git"
    except (OSError, subprocess.SubprocessError):
        return "нет git"


def norm(t: str) -> str:
    import re  # noqa: PLC0415
    return re.sub(r"Код: git [0-9a-f]{40}|Код: git нет git", "Код: git HEAD", t)


def cmd_write(root: Path) -> int:
    try:
        inp = read_live(root)
    except ZnachError as e:
        print(f"ОТКАЗ: {e}")
        return 1
    md, cs = text(inp, head_sha(root))
    (root / SNAP).parent.mkdir(parents=True, exist_ok=True)
    (root / SNAP).write_text(json.dumps(inp, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (root / OUT_MD).write_text(md, encoding="utf-8")
    (root / OUT_CSV).write_text(cs, encoding="utf-8")
    print(f"записаны: {OUT_MD}, {OUT_CSV}, {SNAP}")
    return 0


def cmd_check(root: Path) -> int:
    for rel in (SNAP, OUT_MD, OUT_CSV):
        if not (root / rel).is_file():
            print(f"ОТКАЗ: нет файла {rel} (нужен --write)")
            return 1
    inp = json.loads((root / SNAP).read_text(encoding="utf-8"))
    md, cs = text(inp, "нет git")
    bad = []
    if norm((root / OUT_MD).read_text(encoding="utf-8")) != norm(md):
        bad.append(f"{OUT_MD} расходится с пересборкой из снимка")
    if (root / OUT_CSV).read_text(encoding="utf-8") != cs:
        bad.append(f"{OUT_CSV} расходится с пересборкой из снимка")
    try:
        live = read_live(root)
        if any(live[k]["sha"] != inp[k]["sha"] for k in inp):
            print("предупреждение: живые таблицы FINAL_ZH* изменены после снимка (закрытый выпуск сверяется со снимком)")
    except ZnachError:
        pass
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("сверка ок")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: python3 -W ignore -m models_v2.gl3v.stat.r9_znach --write | --check", file=sys.stderr)
        return 2
    return cmds[argv[0]](ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

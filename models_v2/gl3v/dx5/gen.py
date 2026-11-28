"""Генератор Р5-DX: `--write` (снимок входов + таблицы + отчёты), `--check` (ничего не пишет: sha входов и побайтная сверка выходов), `--check-sections`.

Неизвестный флаг и запуск без флага — отказ rc 2 без записи (класс № 212 в). Запуск: `python3 -m models_v2.gl3v.dx5.gen --write` из корня репозитория.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from . import build, inputs as I, render

OUT = I.OUT
SNAP = OUT / "DX5_INPUTS.json"
FLAGS = ("--write", "--check", "--check-sections")


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def snap_text(snap: dict) -> str:
    return json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def outputs(snap: dict) -> dict:
    """{имя файла: текст} — все выходы листа из снимка входов."""
    F = build.compute(snap)
    hdr = {"inputs_sha": hashlib.sha256(snap_text(snap).encode()).hexdigest(), "code_sha": code_sha()}
    out = {f"DX5_{k}.csv": v.to_csv(index=False, float_format="%.6f", lineterminator="\n") for k, v in F.items()}
    out.update({f"DX5_h{h}.md": render.render(F, h, hdr) for h in (1, 5, 22)})
    return out


def do_write() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    snap = I.take_snapshot()
    SNAP.write_text(snap_text(snap), encoding="utf-8")
    for name, text in outputs(json.loads(SNAP.read_text(encoding="utf-8"))).items():
        (OUT / name).write_text(text, encoding="utf-8")
    print("записано:", ", ".join(sorted(p.name for p in OUT.glob("DX5_*"))))
    return 0


def do_check() -> int:
    snap = json.loads(SNAP.read_text(encoding="utf-8"))
    bad = I.verify(snap)
    if bad or snap_text(snap) != SNAP.read_text(encoding="utf-8"):
        print("ОТКАЗ: входы не совпали со снимком:", *bad[:5], sep="\n  ")
        return 1
    print("входы совпали со снимком")
    diff = [n for n, t in outputs(snap).items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    if diff:
        print("ОТКАЗ: выходы расходятся с пересборкой:", *diff, sep="\n  ")
        return 1
    print("выходы совпали")
    return 0


def do_sections() -> int:
    miss = [(h, s) for h in (1, 5, 22) for s in render.SECTIONS if s not in (OUT / f"DX5_h{h}.md").read_text(encoding="utf-8")]
    print("все разделы есть в трёх отчётах" if not miss else f"ОТКАЗ: нет разделов {miss}")
    return 1 if miss else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in FLAGS:
        print(f"ОТКАЗ: ожидается ровно один флаг из {FLAGS}, получено {argv}; ничего не записано")
        return 2
    return {"--write": do_write, "--check": do_check, "--check-sections": do_sections}[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

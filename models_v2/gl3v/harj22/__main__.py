"""CLI листа: `--write` (пишет выходы в docs/plany/harj/H22), `--check` (пересборка и сверка, без записи), `--check-known` (синтетика)."""
from __future__ import annotations

import sys

from . import build, known, render, spec, src


def _write() -> int:
    outs = render.outputs(build.compute())
    spec.OUT.mkdir(parents=True, exist_ok=True)
    for name, text in outs.items():
        (spec.OUT / name).write_text(text, encoding="utf-8")
        print("записан", name)
    return 0


def _check() -> int:
    """Пересборка из ряда и сверка с файлами; ничего не пишет."""
    outs = render.outputs(build.compute())
    bad = [n for n, t in outs.items() if not (spec.OUT / n).exists() or (spec.OUT / n).read_text(encoding="utf-8") != t]
    print("ПРОВАЛЕНО: расходятся или нет файлов: " + ", ".join(bad) if bad else f"--check: ok ({len(outs)} файлов совпали с пересборкой)")
    return 1 if bad else 0


def _known() -> int:
    bad = known.run() + known.boot_check()
    print("\n".join(f"FAIL {b}" for b in bad) if bad else "--check-known: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    return 1 if bad else 0


def main(argv: list) -> int:
    cmd = {"--write": _write, "--check": _check, "--check-known": _known}
    if len(argv) != 1 or argv[0] not in cmd:
        print("Использование: python3 -m models_v2.gl3v.harj22 --write | --check | --check-known", file=sys.stderr)
        return 2  # неизвестный флаг не пишет ничего (№ 212 в)
    try:
        return cmd[argv[0]]()
    except src.Stop as e:
        print(f"СТОП (Ц0): {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

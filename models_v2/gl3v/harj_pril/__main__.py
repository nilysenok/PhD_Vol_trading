"""`python3 -m models_v2.gl3v.harj_pril …` — материалы приложения к главе 3:
  --build            собрать восемь файлов и README в docs/plany/harj/PRILOZHENIE/
  --check            пересборка в памяти и побайтная сверка с диском (код 1 при расхождении)
  --forma            ширина ≤ 60, подпись и ровно одна фраза вывода у каждой таблицы (G2)
  --chisla           числа файлов против источников (G3; включает пересчёт справочного счёта)
  --ohrana           счётчики отбора, даты, пути (G6)
  --spravka          справочный счёт (шесть чисел базовой без исключения IRAO) → PRILOZHENIE/SCHET_SPRAVKA.json и ряды в data/regen/gl3v/HARJ/PRIL/
  --spravka --check  пересчёт справочного счёта и сверка с записанным
Новых кругов отбора нет: `harj_centr --reg` и `--all` не вызываются. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys

USAGE = "использование: python3 -m models_v2.gl3v.harj_pril (--build | --check | --forma | --chisla | --ohrana | --spravka [--check])"


def run(argv: list) -> int:
    from . import pr_build as B, pr_chisla as C, pr_ohrana as O, pr_spravka as SP  # noqa: PLC0415

    if argv == ["--build"]:
        print("\n".join(B.cmd_build()))
        return 0
    if argv == ["--spravka"]:
        r = SP.write()
        print("записано", SP.FILE, "; просмотров", r["просмотров"], "; контроль", r["контроль"])
        return 0
    if argv == ["--spravka", "--check"]:
        bad = SP.check()
        print("\n".join(bad) or "ok: справочный счёт пересчитан, числа и sha рядов совпали")
        return 1 if bad else 0
    cmds = {"--check": B.cmd_check, "--forma": B.cmd_forma, "--chisla": C.run, "--ohrana": O.run}
    if len(argv) == 1 and argv[0] in cmds:
        ok, lines = cmds[argv[0]]()
        print("\n".join(lines))
        return 0 if ok else 1
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))

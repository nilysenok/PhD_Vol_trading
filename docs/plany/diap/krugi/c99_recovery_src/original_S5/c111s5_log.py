"""Запуск скрипта с копией вывода в лог scratchpad: python3 c111s5_log.py <скрипт.py> <лог.txt> [аргументы]."""
import sys, runpy


class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, s):
        for x in self.f:
            x.write(s); x.flush()

    def flush(self):
        for x in self.f:
            x.flush()


skr, log = sys.argv[1], sys.argv[2]
with open(log, "w", encoding="utf-8") as fh:
    sys.stdout = Tee(sys.__stdout__, fh); sys.stderr = Tee(sys.__stderr__, fh)
    sys.argv = [skr] + sys.argv[3:]
    runpy.run_path(skr, run_name="__main__")

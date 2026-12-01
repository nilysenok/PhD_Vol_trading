"""G1: входы существуют, sha совпали с пином начала работы; docx не открывается (только проверка наличия)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402


def check():
    bad = []
    for p, pin in lib.PIN.items():
        full = lib.COPY + "/" + p
        if not os.path.exists(full):
            bad.append("нет файла " + p)
        elif lib.sha(p)[:16] != pin:
            bad.append("sha расходится " + p)
    for h in lib.HS:  # архив R11 нужен для столбца «было»
        if not os.path.exists(lib.G + lib.ARCH_R11.format(h=h)):
            bad.append("нет архива R11 h%d" % h)
    return bad


if __name__ == "__main__":
    bad = check()
    docx = "присутствует, не открывался" if os.path.exists(lib.DOCX) else "недоступен"
    print("входов %d, sha совпали: %s; docx: %s, умолчание применено (текст docx не используется)" % (len(lib.PIN), "да" if not bad else "НЕТ " + "; ".join(bad), docx))
    sys.exit(1 if bad else 0)

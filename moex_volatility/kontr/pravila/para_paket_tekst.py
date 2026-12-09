"""K67 (К-071 п. 3, 6): текст пакета пары — `PARA_<s1>_<s2>_paket.md` и `PARA_<s1>_<s2>_paket_schetchiki.csv` в каталоге `pravila/`.
Только из готовых файлов этого каталога (цены и `out/` не читаются, ничего не пересчитывается, в `PROSMOTRY.csv` не пишется); повторный запуск даёт те же файлы побайтно.
Разделы 1–2 — `para_paket_tekst_r12`, 3–4 — `_r34`, 5 — `_r5`, 6 — `_r6`.
Запуск: `python3 -m moex_volatility.kontr.pravila.para_paket_tekst --s1 BG11 --s2 BI03 --out docs/plany/kontr/pravila`."""
import argparse
import re
import subprocess
from pathlib import Path

from . import para_paket_tekst_r12 as r12, para_paket_tekst_r34 as r34, para_paket_tekst_r5 as r5, para_paket_tekst_r6 as r6
from .paket import proverit_shirinu
from .para_paket_tekst_obshee import Kat


class Para:
    """Пара S1 из варианта s1, S2 из варианта s2 и имена её файлов."""

    def __init__(self, s1, s2):
        self.s1, self.s2 = s1, s2

    def f(self, hvost):
        return f"PARA_{self.s1}_{self.s2}_{hvost}"


def versiya_koda():
    """Короткий git-хэш HEAD; не git-копия — «не определён»."""
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "не определён"
    except (OSError, subprocess.SubprocessError):
        return "не определён"


def sostav(K, s):
    """Строка состава стратегии `- S1 = …` из `PARA_PAKET_do_scheta.md` (запись до счёта); нет — «нет в файлах»."""
    try:
        m = re.search(rf"^- {s} = (.+)$", K.tekst("PARA_PAKET_do_scheta.md"), re.M)
    except FileNotFoundError:
        m = None
    return m[1].strip() if m else "состав в файлах каталога не найден"


def razdel0(K, P):
    pr = K.csv("PROSMOTRY")
    para = r6.chteniya_pary(pr, P.s2)
    dan = ", ".join(f"`{x}`" for x in sorted(set(para["sha_dannyh"]))) or "нет строк пакета пары"
    kod = ", ".join(f"`{x}`" for x in sorted(set(para["sha_koda"]))) or "нет строк пакета пары"
    return [f"# Пакет пары: S1 варианта {P.s1} и S2 варианта {P.s2} (К-071 п. 3, 6)", "",
            "**Статус:** 2022–03.02.2026 — выборка отбора; параметры подобраны по ней; отложенная выборка не открывалась. Все цифры этого периода — потолок, не оценка вне выборки.", "",
            "Состав пары:", f"- S1 ({P.s1}): {sostav(K, 'S1')}", f"- S2 ({P.s2}): {sostav(K, 'S2')}", "",
            f"Версия кода: git `{versiya_koda()}` (HEAD копии, на которой построен файл). Хэш данных — `sha_dannyh` строк `PROSMOTRY.csv` пакета пары ({len(para)} строк): {dan}; "
            f"`sha_koda` тех же строк: {kod}.",
            f"Построено `para_paket_tekst.py` из готовых файлов каталога `pravila/`: ничего не пересчитывалось, цены не читались, `PROSMOTRY.csv` не менялся. Периоды: разработка 27.03.2015–30.12.2021; "
            "основной 03.01.2022–03.02.2026; рядом 2022–2025. Определение — с дивидендами, избыточный Шарп годовой, календарная шкала, цели — `mera.CELI`. "
            "Исполнение — по карточкам (внутридневной член — следующий бар, дневной — закрытие t). Под каждой таблицей — период, определение, исполнение и файл-источник.", ""]


def sobrat(K, P):
    """(текст md, таблица счётчиков)."""
    md = razdel0(K, P) + r12.razdel1(K, P) + r12.razdel2(K, P) + r34.razdel3(K, P) + r34.razdel4(K, P) + r5.razdel5(K, P)
    m6, schet = r6.razdel6(K, P)
    return "\n".join(md + m6) + "\n", schet


def postroit(kat, out, s1, s2):
    K, P = Kat(kat), Para(s1, s2)
    tekst, schet = sobrat(K, P)
    proverit_shirinu(tekst)
    out = Path(out)
    (out / f"{P.f('paket')}.md").write_text(tekst, encoding="utf-8")
    for c in ("variantov", "popytok", "otkrytij", "prosmotrov", "narast_popytok", "narast_otkrytij", "narast_prosmotrov"):
        schet[c] = schet[c].astype("Int64")
    schet.to_csv(out / f"{P.f('paket_schetchiki')}.csv", index=False)
    return tekst, schet


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s1", required=True, help="вариант S1 пары, например BG11")
    ap.add_argument("--s2", required=True, help="вариант S2 пары, например BI03")
    ap.add_argument("--out", default="docs/plany/kontr/pravila", help="каталог готовых файлов и результата")
    a = ap.parse_args(argv)
    postroit(a.out, a.out, a.s1, a.s2)


if __name__ == "__main__":
    main()

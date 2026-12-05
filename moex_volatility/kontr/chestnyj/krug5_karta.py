"""K10: карта круга 5 (KARTOCHKA_4_5_6.md, Z01–Z09): набор — 50 лучших по критерию, усреднение. Определения — KRUG_5_opredeleniya.md.

Свои `Variant` (датакласс `krug_varianty.Variant` не правится): poisk = "krug5", kriterij — имя критерия; окно расширяющееся, комиссия отбора 0,40 % (ic = 0), без фильтра.
"""
from .krug_varianty import Variant

TOP = 50
POPYTOK_PROSHLYH = 159          # попытки 1–159 до круга 5 (карточка: до круга 4 — 129, круг 4 — 130–159); Z01 — № 160
N_POPYTOK = 186                 # по карточке: после круга 5
POPYTOK_IZVESTNYH = 129         # попытки кругов 1–3, известные кругу 5 (круг 4 считается параллельно и не читается)

KRITERII = ("sortino", "kalmar", "t_godov", "dolya_let", "mediana_sharpe", "hudshij_god", "vtoraya_polovina", "ves_let", "srednij_rang")
IMENA = ("Сортино", "Кальмар", "t годовых сумм", "доля прибыльных лет", "медиана годовых Шарпов", "худший год", "Шарп второй половины окна", "Шарп с весами лет", "средний ранг по годам")

KARTA_5 = tuple(Variant(f"Z{i + 1:02d}", f"50 лучших: {IMENA[i]}", poisk="krug5", kriterij=k, filtr=False, sborka="usr", top=TOP) for i, k in enumerate(KRITERII))

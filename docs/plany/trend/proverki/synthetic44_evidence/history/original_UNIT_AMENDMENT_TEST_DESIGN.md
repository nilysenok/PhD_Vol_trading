# Независимые проверки будущей unit-amendment44 — до её кода/чисел

ПРОЕКТ тестов по CARD44_AMEND_UNIT_DRAFT, публикация/код/runtime HOLD.
Не меняет исходные known answers, source44 или старые C02/shadow.
После root commit/API эти случаи станут отдельными NEW tests.

1. Pairwise units: IRAO до/до=True,после/после=True,до/после=False;
   другая бумага не получает необъявленную границу. Присутствие
   calendar gap не превращает собственный cross-unit return в валидный.
2. Level windows HH126/rank63|126/abs63: все использованные close
   в одной единице; окно со старым/новым уровнем отказывает. В f на
   boundary ДО первого нового quote нельзя заглядывать в текущий день.
3. Rank normalization всех3families: исключённый unit-invalid IRAO
   НЕ влияет на percentile places остальных, даже если его raw-level
   сменить на огромный/маленький. Economic abs/WPA false != unit-invalid:
   обычный economic отказ не меняет старый состав rank-нормировки.
4. WPA — точный frozen scalar/mask: использовать старые first-bar-long
   и finite-return. Cross-unit daily scalar с oldmaskTrue блокирует
   новую44 точку, не меняет oldshadow numerator/denominator. Тот же
   scalar с oldmaskFalse не использован и не блокирует WPA. Корректные
   pre/post unitless outcomes вместе допустимы, прежние min20 и
   усечённый504 сохраняются. Мутант нового505warmup обязан ловиться.
5. Tail C: каждый изW logloss pairs comparable, W+1own close;
   cross-unit положительный скачок нельзя считать известным ell0.
   Не выкидывать pair из окна/не сжимать время, отказ исходнойфазы.
6. Общий phase latch: исходный b1 до границы, первый доступный новый
   H4close блокирует доoriginalb0; новая post-фаза разрешает новыйF.
   Future b0/gap length неизвестны, seat не reset. B F/H не сравниваются
   в разных единицах ДОguard; не re-anchor и не изобретать earlierexit.
7. Cashlegs, отдельный scalar oracle: s_eff=s*cm, close p=s_eff_prev,
   nextgap pp=s_eff_prevprev*(1-xc_prev), intraday next p. Ненулевой
   cross-unit HELD leg => отказ до bar_series. Нулевой gap + новые
   сопоставимые O/C intraday legs допустимы. Нельзя объявить весь день
   неизвестным только по daily endpoints, если cash реально gap не держал.
   Одна и та же tape может быть invalid close и valid next; требование
   обоих исполнений тогда блокирует модель, не лечит close G задним числом.
8. Денежный refuse protocol: один unpriceablepoint останавливает весь
   scientific run доappend24; appendspy0,oldprefix exact. Отдельный
   ledger сохраняет реально начатые/выполненные попытки и причины,
   без fake0/NaN/partialskip и исчезновения попытки из счётчика.
9. Hypothetical removed=b&~q может crossunit приactualp0. Структурные
   counts определены, financialattribution UNKNOWN. Пример:10известных
   дней с60% и10unknown дают60% по известному scope, не30% через
   None→0; отчёт обязан показать известный/unknown denominator отдельно.
10. Old C02/control/WPA сохранены exact, floor51.882352941176464%
    прежний, labels/цели/admission неизменны. Новый guard работает только44.

Каждый пункт требует known answer и отдельный убирающий guard mutant.
Никакого реального IRAO/рынка/новых44 данных для этих тестов не нужно.
Синтетический PASS не заменяет будущий independent market audit и
отложенный fullcopy/canonical integration после actual44.

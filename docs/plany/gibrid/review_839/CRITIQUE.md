# Предкритика prospective839: только математика и синтетика

Исторические значения, support rank, ответы, fit и качество839 не
читались. Прочитаны MATH_DRAFT/pure.py; основной --check и независимая
math_synthetic.py прошли под Werror. Это не допуск карточки или истории:
точная common support/fallback политика запрошена у автора и root.

## Согласованная алгебра

Matched I содержит те же private intercept a и centered private c3,
что S, с теми же weights, centers и penalty. Поэтому добавление source
не сравнивается только с бедной личной калибровкой. C при буквально
одинаковых A/rows/weights/z/c/q/masks/penalty является V838; это надо
проверить численно, а не только объявить или назвать похожим контролем.

Helmert H ортонормален в zero-sum пространстве active имён. Штрафы eta,
Xi,Theta совпадают с суммой квадратов соответствующих a,kappa,delta.
Для t_i=gamma_q+delta_i/2 source penalty действительно равен
11||mean(t)||²+(44/17)sum||t_i−mean(t)||². Это hierarchical ridge,
не новая информация; centering также меняет intercept-параметризацию
и весь совместный penalty нельзя сводить только к source части.

Размерности C/I/S=3m+6,7m+2,9m корректны. Free Hessian>=22/17,
fixed17D и bounded centered source/2 согласованы. При разных календарях
mu_i/nu_i различаются; средний absolute private head не обязан быть0.
Каждый centered interaction имеет mean0 по собственным train rows.
Inactive centers нельзя использовать через0*NaN. При смене A нельзя
переносить Helmert coordinates напрямую; сравнивать name-level slopes.

S−K доcap равен delta_i·(q−q0)/2; common source остаётся фактическим
у обоих. На полном ready A structural сумма0 и geometric mean ratio1,
не arithmetic forecast sum и не sumQLIKEgain0. При subset ready или
cap это равенство для actual ratio не гарантировано. Renormalization
запрещена. Новый private state contrast — не causal intervention.

## Существенное уточнение rank gate до карточки

Условия residual rank=2(m−1), rcond1e−12 пока недостаточно: масштаб
порога не определён. В независимой exact-confounding синтетике
q=2c[:2]−1 residual sigma_max=2.02e−15. Порог относительно sigma_max
самого остатка ошибочно даёт полный rank16. Порог относительно исходного
weighted augmented design (sigma_max=7.37) даёт корректный rank0.
Численный мусор нельзя объявлять новой source вариацией.

Зафиксировать общий reference scale для weighted X_I/X_D до projection,
точное SVD/lstsq правило и threshold residual singular values относительно
этого масштаба; вывести все singular values и rank nuisance/augmented.
Не менять порог, basis или отдельные имена после просмотра rank.
Near-collinearity остаётся даже после корректного full-rank gate.
Unique ridge minimum не означает data identification или мощность.

Pure draft проверяет только синхронные календарные centers. Независимая
синтетика дополнительно проверила asynchronous mu_i/nu_i, literal C=R1,
matched I columns, weighted fixed17 measure, zero-sum penalty и нарушение
sum-state identity после subset/cap. Первый локальный BLAS matmul warning
сохранён STOP_PURE_BLAS0; explicit einsum устранил его без suppress и
без изменения алгебры/порогов. Ни optimizer, ни source/model history нет.

## Требуемый точный контракт support/fallback

До карточки определить:

1. A, training/common source mask и centers строго те же зрелые пары,
   что838. m<9 — все C/I/S/K=L_J. Для noncold rank failure выбрать
   один STOP контракт: вся проба до новых fit либо заранее заданный
   block/global policy. Нельзя молча fallback толькоS, удалять имена
   или портить C=V838 ради «общей» маски. Предпочтителен явный inputSTOP
   до fit, если зарегистрированная residual идентификация не проходит.
2. Одна query common/private-ready маска всех четырёх голов. Inactive
   получает common-only как838; active unknown KGE даёт всемL_J.
   Дополнительный extrapolation/source-age refusal не вводить после
   исходов. Если нужен новый фильтр, определить его сейчас для всех.
3. Source stale означает ровно последний admitted Friday vintage/last
   observation с тем же D+2 и c-age. Никакого daily backfill, future
   revision, замены providerNA старым finite или тихого нового max-age.
   NO_COLLECTION — технический STOP, не fallback поNA.
4. Определить >=22 eligible query и раздельные >=22 actual capped
   различия S/I,S/K для >=9 ACTIVE имён, exact numerical threshold;
   common-only не заменяет breadth. Прежние3/4,9/12,outer,6/6 сохраняются.
5. Зафиксировать полный comparator list и RMSE/MAE правило до fit;
   C,I,K и сильные старые опоры обязательны. S/I refit не изолирует
   только delta. Numerical C=V838 identity должна пережить весь support,
   а не только training-price сравнение.

Новизна только условная NF heterogeneity в новом source. FX621/810,
VVIX836 и JOINT уже покрывают private slopes/hierarchical методику.
Final HYBRID_COMPATIBILITY_PENDING остаётся. Пока вердикт — алгебра
согласована, но карточка/history не допущены до точного rank/support
контракта. Никаких новых гипотез или fit здесь не выполнено.

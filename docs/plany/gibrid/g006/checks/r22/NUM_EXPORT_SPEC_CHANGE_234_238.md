# История изменения проекта NUM_EXPORT

После передачи на рецензию были внесены четыре
уточнения интерфейса без запуска кода. Рецензия
автора относится к 234 строкам, не к 238.
Первоначальная версия восстановлена точным
обращением этих четырёх правок из журнала инструментов.
238 строк далее не редактируются.

SHA256 исходной 234-строчной версии:

    bd3287c9c138e6a247f58f70d1b628f9f9f05155ed5c66828a971a5c74afab63

SHA256 238-строчной версии:

    fa35e4fc24eddaaaab2437307ba996e8377f882103c87dc7a484c0cce03707d0

Точная разница:

```diff
--- reviewed_234
+++ current_238
@@ -27,7 +27,8 @@
 
 models: ключ branch,block,cut,ticker, 306 строк
 (85 E2016,221 E2018), coarse и три нагрузки
-внутри одной строки. training: тот же ключ
+внутри одной строки: coarse и loadings={S,M,F}.
+training: тот же ключ
 и model из coarse,S,M,F, ровно 1224 строки,
 включая холодные/пустые. daily и geometry:
 ключ branch,block,s, 2192 строки на файл
@@ -131,9 +132,10 @@
 
 ## 6. Дневные значения и сертификаты
 
-daily хранит B,X,mu_saved[17] из исходного S,
+daily хранит B[17],X[17],mu_saved[17] исходного S,
 mu_ideal[17] с гарантией RN64, ready_D/U/S,
-все 17 pi_saved[17]. Для каждой из11 политик
+pi_saved={имя политики: RN64[17]} для всего меню.
+ready — три общих bool, не векторы. Для 11 политик
 в certificates: precision,active_indices,rank,
 z_raw[17],z_effective[17],delta_ideal[17],
 pi_ideal[17],pi_saved[17],complement_saved[17],
@@ -209,7 +211,9 @@
 знак каждой ideal delta с доказательством,
 zero_D/U,sign_flips,unresolved_signs. Нулевая
 норма даёт cosine=null с reason, не0.
-Cold: ready=false и все геометрические числа NA.
+Cold: ready=false, нормы/dot/cosine=null,
+zero_D=zero_U=17, sign_flips=null,
+unresolved_signs=0, reason=public_not_ready.
 Сравнивать из ideal delta, не округлённых pi.
 
 ## 9. Старые печати, ресурсы, разрешения
```

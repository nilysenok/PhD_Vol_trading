# Accepted missing announce: targeted RED

Root отдельный GO, одинCPU, source FILESccacc23ec6fd9d4a7046b628993c75becde6dafa6891e6fc428e7bb490fb5f5a.
Все12SHA exact до/после; реальных данных/моделей44:0. Source/ROOT не менялись.

UNIT44_SOURCE=/tmp/trend44_impl/scripts/trend python3 -m pytest
/tmp/test44/test_trend_cel44_metadata_nat.py -q
--basetemp=/tmp/test44_metadata_nat_red_tmp

pytest exit1:2failed,6passed,1.49s. Два отказа возникают на accepted optional
announce=pd.NaT в svod и mk.ev, именно ValueError в _typed44 datetimearray.
Шесть отрицательных контрольных проб требуемых clock полей bar.day/report
rate.index/mk.cal с NaT или future2022 продолжают успешно требовать ValueError.
Это не ImportError/fixture gap: cause — смешение identity serialization
допустимых missing metadata и validation обязательных pricing clocks.

Исходные requiredclock assertions не ослаблялись, full trace metadata_nat_red.log.
Root/автор получили RED ДО исправления. Следующий GREEN после нового freeze/GO.

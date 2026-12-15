# К688. Ошибка первых синтетических срезов

11 тестов прошли, test_exposure и test_branch остановились на строгой проверке физического обрезания. В воспроизведении на позиции 220 максимальное расхождение 6,94·10⁻¹⁸, на 259 около 8,67·10⁻¹⁹. Только индексы полей 42,50,54 (VU, AR, AU). При замене einsum явной суммой произведений в порядке координат обе проверки дают точный ноль. Порог не менялся, истории на этом этапе не было.

```sh
python3 -W error - <<'PY'
import runpy,numpy as np
ctx=runpy.run_path("tests/gl3v_gibrid/test_queue685.py")
_,_,days,(q,has)=ctx["build"]()
m=ctx["proj"]
for alt in [False,True]:
 if alt:
  def project(f,c):
   z=sum(f[:,k,None]*c[None,:,k] for k in range(f.shape[1]))
   return m.nearest(z.min(1),z.max(1))
  m.project=project
 a=m.raw_features(q[:259],has[:259],220,np.arange(220,260),22)[0]
 for j in [220,259]:
  b=m.raw_features(q[:j],has[:j],220,np.array([j]),22)[0]
  diff=b[0]-a[j-220]
  print(alt,j,abs(diff).max(),np.unique(np.nonzero(diff)[1]))
PY
```

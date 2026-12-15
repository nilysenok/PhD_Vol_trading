from generate744 import *
def run():
 sig=hashlib.sha256();size=0;rows=[]
 for meta,s,f,w,a,tail in generate():
  sig.update(f.astype('<f8',copy=False).tobytes());size+=f.nbytes
  rows.append(dict(**meta,requests=len(s)*17,sha256=digest(f),tail=tail))
 assert len(rows)==810
 output('freeze',rows)
 print('PASS',size,sig.hexdigest())
if __name__=='__main__':run()

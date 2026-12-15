"""Preserve first K596 artifacts; repeat checks require identical bytes."""
def store_csv(frame,path,index=True):
 data=frame.to_csv(index=index).encode('utf-8')
 if path.exists():
  if path.read_bytes()!=data:raise AssertionError('existing independent artifact differs: '+str(path))
 else:
  with path.open('xb') as f:f.write(data)

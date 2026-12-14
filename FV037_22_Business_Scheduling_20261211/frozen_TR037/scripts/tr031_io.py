"""Immutable checkpoints and bounded Windows status-file retries."""
from pathlib import Path
import os,json,csv,random,time,uuid
import numpy as np
import torch

def cpu(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu(v) for v in x)
 return x
def rng_state():
 n=np.random.get_state();return dict(python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],numpy=dict(name=n[0],keys=n[1].tolist(),position=n[2],gauss=n[3],cached=n[4]))
def set_rng(s):
 random.setstate(s['python']);torch.set_rng_state(s['torch']);n=s['numpy'];np.random.set_state((n['name'],np.asarray(n['keys'],np.uint32),n['position'],n['gauss'],n['cached']))
 if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])
def replace_retry(temp,file):
 for delay in [0,.05,.1,.2,.4,.8,1.,1.]:
  if delay:time.sleep(delay)
  try:temp.replace(file);return
  except PermissionError:continue
 raise PermissionError('Cannot update status file: '+str(file))
def json_save(file,value):
 file=Path(file);temp=file.with_name(file.name+'.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');replace_retry(temp,file)
def csv_save(file,rows):
 if not rows:return
 file=Path(file);temp=file.with_name(file.name+'.'+uuid.uuid4().hex+'.tmp');keys=list(dict.fromkeys(k for r in rows for k in r))
 with temp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 replace_retry(temp,file)
def read_csv(file):
 with Path(file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

class Store:
 def __init__(self,folder,signature,model,seed):
  self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True);self.signature=signature;self.model=model;self.seed=seed
 @staticmethod
 def write_new(file,cp):
  with file.open('xb') as f:torch.save(cp,f);f.flush();os.fsync(f.fileno())
 def save(self,cp,snapshot=False):
  n=cp['trained_episodes'];p=self.folder/f'resume_{n:06d}_{uuid.uuid4().hex[:12]}.pt';self.write_new(p,cp)
  if snapshot:
   permanent=self.folder/f'episode_{n:06d}.pt'
   if not permanent.exists():self.write_new(permanent,cp)
  older=sorted([f for f in self.folder.glob('resume_*.pt') if f!=p],reverse=True)
  for f in older[2:]:
   try:f.unlink()
   except OSError:pass
 def load(self):
  paths=list(self.folder.glob('resume_*.pt'))+list(self.folder.glob('episode_*.pt'))
  # Counts are in the filenames; load high counts first and reject torn writes.
  paths.sort(key=lambda f:(int(f.stem.split('_')[1]),f.name),reverse=True)
  for f in paths:
   try:
    cp=torch.load(f,map_location='cpu',weights_only=True)
    n=cp['trained_episodes']
    if cp['signature']!=self.signature or cp['model']!=self.model or cp['seed']!=self.seed:continue
    if n<0 or n%4 or len(cp['records']['training'])!=n or len(cp['records']['updates'])!=n//4:continue
    if not all(torch.isfinite(v).all() for k in ['actor','critic'] for v in cp[k].values()):continue
    return cp
   except Exception as exc:print('Skipping unreadable checkpoint',f.name,type(exc).__name__,flush=True)
  if paths:raise RuntimeError('No complete matching checkpoint in '+str(self.folder))
  return None

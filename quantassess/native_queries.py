"""Optional C contraction with explicit NumPy fallback and shared validation."""
from pathlib import Path
import ctypes as ct
import subprocess,time,json,hashlib,sys,shutil,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def library_path():
 return Path(__file__).resolve().parent/('_contract_kernel.dll' if sys.platform=='win32' else '_contract_kernel.dylib' if sys.platform=='darwin' else '_contract_kernel.so')

def build(require_native=False):
 start=time.perf_counter();compiler=shutil.which('cc');source=Path(__file__).with_name('contract_kernel.c')
 meta={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
 try:
  if compiler is None:raise OSError('C99 compiler cc is unavailable')
  cmd=[compiler,'-O3','-std=c99','-shared']+([] if sys.platform=='win32' else ['-fPIC'])+[str(source),'-o',str(library_path())]
  result=subprocess.run(cmd,capture_output=True,text=True)
  if result.returncode:raise OSError(result.stderr.strip() or 'C compiler failed')
  return {**meta,'status':'native','backend':'native','seconds':time.perf_counter()-start,'command':cmd,'compiler':subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]}
 except OSError as e:
  if require_native:raise RuntimeError('Native build required: '+str(e)) from e
  return {**meta,'status':'numpy_fallback','backend':'numpy','seconds':time.perf_counter()-start,'reason':str(e)}

def validate_inputs(n,eq_ticks,rain_ticks,fraction):
 try:eq=np.asarray(eq_ticks,dtype=float);rain=np.asarray(rain_ticks,dtype=float);f=float(fraction)
 except (TypeError,ValueError,OverflowError) as e:raise ValueError('Numeric integer payout ticks required') from e
 if any(x.shape!=(n,) or not np.all(np.isfinite(x)) or np.any(x!=np.floor(x)) or np.any(x<1) or np.any(x>10000) for x in [eq,rain]):raise ValueError('One finite positive integer tick per country, at most 10000, required')
 if not np.isfinite(f) or not 0<=f<=1:raise ValueError('threshold fraction must be 0..1')
 return np.ascontiguousarray(eq,dtype=np.int32),np.ascontiguousarray(rain,dtype=np.int32),f

class NativeQueries:
 def __init__(self,cores,allow_fallback=True,path=None):
  self.cores=[np.ascontiguousarray(c,dtype=np.float64) for c in cores];self.n=len(cores)
  if not self.n or any(c.ndim!=3 or c.shape[1]!=10 or not np.all(np.isfinite(c)) for c in self.cores):raise ValueError('Finite three-axis ten-state cores required')
  self.bonds=np.array([c.shape[0] for c in self.cores]+[1],dtype=np.int32)
  if self.bonds[0]!=1 or np.any(self.bonds<1) or not all(c.shape==(self.bonds[i],10,self.bonds[i+1]) for i,c in enumerate(self.cores)):raise ValueError('inconsistent cores or boundary ranks')
  self.ptrs=(ct.POINTER(ct.c_double)*self.n)(*[c.ctypes.data_as(ct.POINTER(ct.c_double)) for c in self.cores]);self.backend='native';self.fallback_reason=None
  # Tests and diagnostics can force portable execution without deleting binaries.
  target=Path(path) if path is not None else library_path()
  try:
   if os.environ.get('QUANTASSESS_FORCE_NUMPY')=='1':raise OSError('NumPy fallback explicitly requested')
   self.lib=ct.CDLL(str(target));self.fn=self.lib.qa_contract
   self.fn.argtypes=[ct.c_int,ct.POINTER(ct.POINTER(ct.c_double)),ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.POINTER(ct.c_int),ct.c_double,ct.POINTER(ct.c_double),ct.POINTER(ct.c_size_t)];self.fn.restype=ct.c_int
  except (OSError,AttributeError) as e:
   if not allow_fallback:raise RuntimeError('Native kernel required; fallback was disabled: '+str(e)) from e
   self.backend='numpy';self.fallback_reason=str(e);self.fn=None
 def query(self,eq_ticks,rain_ticks,threshold_fraction=.5):
  eq,rain,f=validate_inputs(self.n,eq_ticks,rain_ticks,threshold_fraction)
  planned=(2*(int(np.sum(4*eq.astype(np.int64)+rain))+1)*int(max(self.bonds))+4*int(max(self.bonds)))*8
  if planned>256*1024**2:raise MemoryError('Query exceeds the 256 MiB accumulator planning guard')
  if self.backend=='numpy':
   from .compressed_queries import query
   values,diag=query(self.cores,eq,rain,f)
   return values,{**diag,'backend':'numpy','fallback_reason':self.fallback_reason,'native_workspace_bytes':None}
  out=np.zeros(7);size=ct.c_size_t()
  rc=self.fn(self.n,self.ptrs,self.bonds.ctypes.data_as(ct.POINTER(ct.c_int)),eq.ctypes.data_as(ct.POINTER(ct.c_int)),rain.ctypes.data_as(ct.POINTER(ct.c_int)),f,out.ctypes.data_as(ct.POINTER(ct.c_double)),ct.byref(size))
  if rc:raise MemoryError('native query allocation failed')
  return out[:5],{'mass_error':out[5],'negative_mass':out[6],'native_workspace_bytes':size.value,'backend':'native'}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--build',action='store_true');p.add_argument('--require-native',action='store_true');a=p.parse_args()
 if a.build:print(json.dumps(build(a.require_native),indent=2))

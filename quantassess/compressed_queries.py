"""Revision 6 research: one-time TT compression for changing payout contracts.
Exact and truncated classical count-state DP get identical caching and contractions.
"""
import numpy as np
from scipy.linalg import expm
from .exact_network import build_network,local_conditionals,capped_weights
from .tensor_engine import inputs,rounding,product_cores,mass,dense

def classical_cache(n,topology='adjacent',max_count=4):
 e,ev,r,rv=inputs(n,topology=topology);et,es,_=local_conditionals(e,ev);rt,rs,_=local_conditionals(r,rv)
 ew=capped_weights(es[0][0],3,max_count) if es else np.eye(1,max_count+1,0).ravel()
 rw=capped_weights(rs[0][0],3,1) if rs else np.array([1.,0.]);w=np.outer(ew,rw).ravel()
 states=np.array([(a,b) for a in range(max_count+1) for b in range(2)]);b=len(states);cores=[]
 for i in range(n):
  nl=1 if i==0 else b;nr=1 if i==n-1 else b
  if topology=='global':
   local=(et[i][states[:,0],:,None]*rt[i][states[:,1],None,:]).reshape(b,10);q=np.zeros((nl,10,nr))
   if i==0:q[0]=(local*w[:,None]).T
   elif i==n-1:q[:,:,0]=local
   else:q[np.arange(b),:,np.arange(b)]=local
  else:
   left=states[:nl] if i else np.zeros((1,2),int);right=states[:nr] if i<n-1 else np.zeros((1,2),int)
   counts=np.minimum(left[:,None,:]+right[None,:,:],[4,1]);q=(et[i][counts[:,:,0],:,None]*rt[i][counts[:,:,1],None,:]).reshape(nl,nr,10).transpose(0,2,1)
   if i<n-1:q=q*w[None,None,:]
  cores.append(q)
 return cores

def tensor_cache(n,topology='adjacent',rank=2):
 e,ev,r,rv=inputs(n,topology=topology);E,_=build_network(e,ev);R,_=build_network(r,rv);E,res=rounding(E,rank,tol=0)
 before=mass(E);E[0]/=before
 return product_cores(E,R),{'eq_cores':E,'rain_cores':R,'raw_mass':before,'rounding_residual':res}

def query(cores,eq_ticks,rain_ticks,threshold_fraction=.5):
 dp=np.ones((1,1));att=np.ones(1);ex=np.ones(1);principal=0
 for core,a,b in zip(cores,eq_ticks,rain_ticks):
  ticks=np.array([a*k+b*r for k in range(5) for r in range(2)]);cap=4*a+b;principal+=cap
  nxt=np.zeros((len(dp)+cap,core.shape[2]))
  for j,t in enumerate(ticks):nxt[t:t+len(dp)]+=dp@core[:,j,:]
  dp=nxt;att=att@core[:,ticks>0,:].sum(axis=1);ex=ex@core[:,9,:]
 h=dp[:,0];money=np.arange(len(h))*2.5e6;threshold=principal*threshold_fraction*2.5e6
 return np.array([h@money,att[0],h[money>threshold].sum(),h@np.maximum(money-threshold,0),ex[0]]),{'mass_error':abs(h.sum()-1),'negative_mass':float(-h[h<0].sum())}

def contracts(n,count,seed=9182):
 rng=np.random.default_rng(seed);return [(rng.integers(4,11,n),rng.integers(2,9,n),float(rng.choice([.25,.5,.75]))) for _ in range(count)]

def positive_rank2_gauge(cores,tolerance=1e-12):
 """Find a nonnegative rank-2 gauge using 2D conic extreme rays, or reject.
 Tiny roundoff negatives are clipped only after measuring their total core change.
 The resulting network is structurally nonnegative; normalization and output
 comparison are performed after this change, never before.
 """
 C=[a.copy() for a in cores];clipped=0.
 for i in range(len(C)-1,0,-1):
  l,m,r=C[i].shape
  if l!=2:raise ValueError('rank-2 gauge required')
  flat=C[i].reshape(2,-1);norm=np.linalg.norm(flat,axis=0);v=flat[:,norm>1e-300];angles=np.arctan2(v[1],v[0]);idx=np.argsort(angles);aa=angles[idx];gaps=np.diff(np.r_[aa,aa[0]+2*np.pi]);gap=int(np.argmax(gaps));span=2*np.pi-gaps[gap]
  if span>=np.pi-1e-10:raise ValueError('no pointed nonnegative cone')
  first=idx[(gap+1)%len(idx)];last=idx[gap];B=v[:,[first,last]];B=B/np.linalg.norm(B,axis=0)
  if np.linalg.cond(B)>1e10:raise ValueError('ill-conditioned gauge')
  new=np.linalg.solve(B,flat).reshape(l,m,r)
  if new.min() < -tolerance:raise ValueError('negative core beyond roundoff')
  clipped+=float(-new[new<0].sum());C[i]=np.maximum(new,0);C[i-1]=np.tensordot(C[i-1],B,axes=(2,0))
 if C[0].min() < -tolerance:raise ValueError('negative boundary')
 clipped+=float(-C[0][C[0]<0].sum());C[0]=np.maximum(C[0],0);z=mass(C);C[0]/=z
 return C,{'core_negative_mass':0.,'roundoff_core_change_l1':clipped,'normalization_before':z}

def weighted_tensor_cache(n,topology='adjacent',theta=.25):
 e,ev,r,rv=inputs(n,topology=topology);E,_=build_network(e,ev);R,_=build_network(r,rv);w=np.exp(theta*np.arange(5))
 W=[c*w[None,:,None] for c in E];W,res=rounding(W,2,tol=0);U=[c/w[None,:,None] for c in W];U,g=positive_rank2_gauge(U)
 return product_cores(U,R),{'theta':theta,'rank':2,'weighted_residual':res,**g}

def binned_classical_cache(n,bins=2,tilt=0.):
 """Classical bin aggregation; preserves local marginals only when tilt=0.
 Shared EQ counts below bins-1 are separate; the remaining exact count states
 are averaged within that bin (optionally tilted). Residual dependence between
 neighboring countries is discarded. No tensor decomposition is used.
 """
 e,ev,r,rv=inputs(n,topology='adjacent');et,es,_=local_conditionals(e,ev);rt,rs,_=local_conditionals(r,rv)
 ew=capped_weights(es[0][0],3,4);rw=capped_weights(rs[0][0],3,1)
 groups=[np.array([k]) for k in range(bins-1)]+[np.arange(bins-1,5)]
 bw=np.array([ew[g].sum() for g in groups]);mix=np.zeros((bins,5))
 for j,g in enumerate(groups):
  tilted=ew[g]*np.exp(tilt*g);mix[j,g]=tilted/tilted.sum()
 states=np.array([(a,b) for a in range(bins) for b in range(2)]);w=np.outer(bw,rw).ravel();out=[]
 for i in range(n):
  left=states if i else np.zeros((1,2),int);right=states if i<n-1 else np.zeros((1,2),int)
  lm=mix[left[:,0]] if i else np.eye(1,5,0);rm=mix[right[:,0]] if i<n-1 else np.eye(1,5,0)
  eq=np.einsum('lk,rj,kjs->lrs',lm,rm,et[i][np.minimum(np.arange(5)[:,None]+np.arange(5)[None,:],4)])
  rain=rt[i][np.minimum(left[:,None,1]+right[None,:,1],1)]
  c=(eq[:,:,:,None]*rain[:,:,None,:]).reshape(len(left),len(right),10).transpose(0,2,1)
  if i<n-1:c=c*w[None,None,:]
  out.append(c)
 return out

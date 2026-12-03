"""Does a transition-retrieval prior ADD to a trained sequence model?
Trains SASRec (standard init, books, 20ep), then sweeps the fusion weight
on val between the model logits and the train-derived transition KNN
prior over the context.  Decides whether 'retrieval + sequence model' is a
real contribution or just item-KNN in disguise."""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.baselines import SASRec
from scripts.focused_run import DEV

dom="amazon_books"; EPOCHS=20
torch.manual_seed(0); np.random.seed(0)
tr,va,te,vocab=load_all(DataConfig(domain=dom,recent_len=10,bank_max=256),seed=0)
V=vocab
rows=[];cols=[]
for s in tr:
    hist=[h for h in torch.cat([s.context,s.bank[s.bank_mask]]).tolist() if h>0]
    if hist: rows.extend(hist); cols.extend([s.target]*len(hist))
R=sp.coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(V,V)).tocsr()
m=SASRec(vocab).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0,0.02); m.embedding.weight[0].zero_()
opt=torch.optim.Adam(m.parameters(),lr=5e-4)
best=-1; bestsd=None
for ep in range(1,EPOCHS+1):
    m.train(); rng=np.random.default_rng(ep); idx=list(range(len(tr))); rng.shuffle(idx)
    for i in range(0,len(idx),1024):
        b=[tr[j] for j in idx[i:i+1024]]
        ctx=torch.stack([s.context for s in b]).to(DEV); tgt=torch.tensor([s.target for s in b],dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx,None,None,tgt).backward(); opt.step()
    v=multi_k_metrics(m,va,DEV,ks=(10,),batch_size=512)["hr@10"]
    if v>best: best,bestsd=v,{k:t.clone() for k,t in m.state_dict().items()}
    if ep%5==0: print(f"  ep{ep} val={v:.4f} best={best:.4f}",flush=True)
m.load_state_dict(bestsd); m.eval()
# model scores + knn prior on val
def fused(lam, k=10, bs=1000):
    hits=[]
    for i in range(0,len(va),bs):
        b=va[i:i+bs]
        ctx=torch.stack([s.context for s in b]).to(DEV)
        tgt=torch.tensor([s.target for s in b],device=DEV)
        with torch.no_grad():
            h=m.last_hidden(ctx); sm=torch.mm(h,m.embedding(torch.arange(1,V,device=DEV)).t()).cpu().numpy()
            sm=np.hstack([np.full((len(b),1),-1e9,dtype=np.float32),sm])
            sm=sm/np.maximum(np.abs(sm).max(1,keepdims=True),1e-9)
        H=sp.lil_matrix((len(b),V),dtype=np.float32)
        for r,s in enumerate(b):
            for j in [x for x in s.context.tolist() if x>0]: H[r,j]=1.0
        sk=np.asarray((H.tocsr()@R).todense()); sk=sk/np.maximum(sk.max(1,keepdims=True),1e-9)
        s=sm+lam*sk; s[:,0]=-1e9
        top=np.argpartition(-s,k,axis=1)[:,:k]
        hits.append((top==tgt.cpu().numpy()[:,None]).any(1))
    return float(np.concatenate(hits).mean())
for lam in [0.0,0.2,0.5,1.0,2.0,4.0]:
    print(f"lambda={lam:4.1f} val HR@10={fused(lam):.4f}",flush=True)

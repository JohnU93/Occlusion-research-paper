"""Oxford-IIIT Pet: Swin+Mixup baseline, architecture continuations, and evaluation."""
import argparse, csv, json, random, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import timm
MODEL='swin_base_patch4_window7_224.ms_in1k'
MEAN=(.485,.456,.406); STD=(.229,.224,.225)

def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)

class Modified(nn.Module):
    def __init__(self, backbone, variant):
        super().__init__(); self.backbone=backbone; self.variant=variant
        if variant=='attention':
            self.scorer=nn.Sequential(nn.Linear(1024,128),nn.Tanh(),nn.Linear(128,1,bias=False))
            nn.init.zeros_(self.scorer[-1].weight)
        if variant=='stage3':
            for p in backbone.parameters(): p.requires_grad=False
            self.extra=nn.Linear(512,37); nn.init.zeros_(self.extra.weight); nn.init.zeros_(self.extra.bias)
            backbone.layers[2].blocks[-1].register_forward_hook(self.capture)
    def capture(self, module, args, out): self.stage3=out
    def train(self, mode=True):
        super().train(mode)
        if self.variant=='stage3': self.backbone.eval()
        return self
    def forward(self,x):
        features=self.backbone.forward_features(x)
        if self.variant=='attention':
            tokens=features.flatten(1,2)
            weights=self.scorer(tokens).float().softmax(1)
            features=(tokens.float()*weights).sum(1).to(features.dtype)[:,None,None,:]
        z=self.backbone.forward_head(features)
        if self.variant=='stage3': z=z+self.extra(self.stage3.mean((1,2)))
        return z

def model(variant, pretrained=False):
    b=timm.create_model(MODEL,pretrained=pretrained,num_classes=37)
    if variant=='overlap':
        old=b.patch_embed.proj; new=nn.Conv2d(3,old.out_channels,7,stride=4)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:,:,1:5,1:5].copy_(old.weight); new.bias.copy_(old.bias)
        b.patch_embed.proj=nn.Sequential(nn.ZeroPad2d((1,2,1,2)),new)
    return Modified(b,variant) if variant in ('attention','stage3') else b

def adapt(state, variant):
    b=model('baseline'); b.load_state_dict(state)
    if variant in ('attention','stage3'): return Modified(b,variant)
    if variant=='overlap':
        m=model('overlap'); mapped=dict(state)
        w=torch.zeros_like(m.patch_embed.proj[1].weight);w[:,:,1:5,1:5]=mapped.pop('patch_embed.proj.weight')
        mapped['patch_embed.proj.1.weight']=w
        mapped['patch_embed.proj.1.bias']=mapped.pop('patch_embed.proj.bias');m.load_state_dict(mapped);return m
    return b

def dataset(args, split, training=False):
    steps=[transforms.Resize((224,224),interpolation=InterpolationMode.BICUBIC)]
    if training:steps.append(transforms.RandomHorizontalFlip())
    steps.append(transforms.ToTensor())
    return datasets.OxfordIIITPet(args.data,split=split,target_types='category',download=True,transform=transforms.Compose(steps))

def splits(args):
    d=dataset(args,'trainval'); groups={}
    # Read official annotation order, which torchvision uses for its indices.
    lines=(Path(args.data)/'oxford-iiit-pet/annotations/trainval.txt').read_text().splitlines()
    for i,line in enumerate(lines):groups.setdefault(int(line.split()[1])-1,[]).append(i)
    rng=random.Random(args.seed);tr=[];va=[]
    for ids in groups.values():
        rng.shuffle(ids);n=max(1,round(len(ids)*.1));va+=ids[:n];tr+=ids[n:]
    return {'train':sorted(tr),'validation':sorted(va),'classes':d.classes,'seed':args.seed}

def loader(d,args,shuffle=False):
    return DataLoader(d,batch_size=args.batch,shuffle=shuffle,num_workers=args.workers,pin_memory=torch.cuda.is_available())

def normalize(x):
    return (x-x.new_tensor(MEAN)[None,:,None,None])/x.new_tensor(STD)[None,:,None,None]

def occlude(x,coverage,cell):
    if coverage==0:return x
    tile=torch.tensor({25:[[1,0],[0,0]],50:[[1,0],[0,1]],75:[[1,1],[0,1]]}[coverage],device=x.device,dtype=torch.bool)
    mask=tile.repeat_interleave(cell,0).repeat_interleave(cell,1).repeat(224//(2*cell),224//(2*cell))
    return x.masked_fill(mask[None,None],127/255)

@torch.no_grad()
def score(m,dl,device,coverage=0,cell=1):
    m.eval();correct=torch.zeros(37,device=device);total=correct.clone()
    for x,y in dl:
        x=x.to(device);y=y.to(device)
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            pred=m(normalize(occlude(x,coverage,cell))).argmax(1)
        total+=torch.bincount(y,minlength=37);correct+=torch.bincount(y[pred==y],minlength=37)
    return float(100*correct.sum()/total.sum()),float(100*(correct[total>0]/total[total>0]).mean()),int(total.sum())

def train(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    dest=out/args.variant;dest.mkdir(exist_ok=True)
    if (dest/'best.pt').exists():raise RuntimeError('Run already exists. Use another --out folder to avoid overwriting results.')
    sp=splits(args);sf=out/'splits.json'
    if sf.exists() and json.loads(sf.read_text())!=sp:raise RuntimeError('Split settings differ from this experiment.')
    sf.write_text(json.dumps(sp,indent=2));seed(args.seed)
    if args.variant=='baseline':m=model('baseline',True)
    else:
        ck=torch.load(out/'baseline/best.pt',map_location='cpu',weights_only=True)
        if ck['splits']!=sp:raise RuntimeError('Baseline split mismatch.')
        m=adapt(ck['model'],args.variant)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');m.to(device)
    tr=loader(Subset(dataset(args,'trainval',True),sp['train']),args,True)
    va=loader(Subset(dataset(args,'trainval'),sp['validation']),args)
    epochs=args.epochs or (50 if args.variant=='baseline' else 5)
    lr=args.lr or (.001 if args.variant in ('baseline','stage3') else .0001)
    opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=lr,momentum=.9,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');best=-1;history=[]
    for epoch in range(1,epochs+1):
        m.train();opt.zero_grad();loss_sum=0
        for i,(x,y) in enumerate(tr):
            x=normalize(x.to(device));y=y.to(device);lam=float(np.random.beta(.2,.2));perm=torch.randperm(len(y),device=device)
            group_start=(i//args.accum)*args.accum; group_size=min(args.accum,len(tr)-group_start)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                z=m(lam*x+(1-lam)*x[perm]);loss=lam*F.cross_entropy(z,y)+(1-lam)*F.cross_entropy(z,y[perm])
            loss_sum+=float(loss.detach());scaler.scale(loss/group_size).backward()
            if (i+1)%args.accum==0 or i+1==len(tr):scaler.step(opt);scaler.update();opt.zero_grad()
        top,macro,n=score(m,va,device)
        row={'epoch':epoch,'loss':loss_sum/len(tr),'validation_top1':top};history.append(row);print(args.variant,row,flush=True)
        state={'model':m.state_dict(),'variant':args.variant,'epoch':epoch,'splits':sp,'settings':vars(args),'model_name':MODEL,'lr':lr,'epochs':epochs,'torch':str(torch.__version__),'timm':str(timm.__version__)}
        if top>best:best=top;torch.save(state,dest/'best.pt')
        # Last checkpoint contains optimizer state for recordkeeping; automatic resume is not implemented.
        torch.save({**state,'optimizer':opt.state_dict(),'scaler':scaler.state_dict()},dest/'last.pt')
        (dest/'history.json').write_text(json.dumps(history,indent=2))

def evaluate(args):
    out=Path(args.out);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dl=loader(dataset(args,'test'),args);rows=[]
    for variant in ['baseline','control','attention','overlap','stage3']:
        path=out/variant/'best.pt'
        if not path.exists():raise FileNotFoundError(f'Train all variants first: missing {path}')
        ck=torch.load(path,map_location='cpu',weights_only=True);m=model(variant);m.load_state_dict(ck['model']);m.to(device)
        for cov,cell in [(0,1)]+[(c,s) for c in [25,50,75] for s in [1,2,4,8,16]]:
            top,macro,n=score(m,dl,device,cov,cell)
            row=dict(model=variant,condition='ordinary' if cov==0 else f'diffuse_{cov}pct_{cell}px',coverage=cov,block_pixels=cell,images=n,top1_pct=top,macro_pct=macro,epoch=ck['epoch']);rows.append(row);print(row,flush=True)
        del m
        if device.type=='cuda':torch.cuda.empty_cache()
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={v:sum(r['top1_pct'] for r in rows if r['model']==v and r['coverage'])/15 for v in ['baseline','control','attention','overlap','stage3']}
    (out/'diffuse_means.json').write_text(json.dumps(summary,indent=2));print(summary)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['train','eval'])
    p.add_argument('--variant',choices=['baseline','control','attention','overlap','stage3'],default='baseline')
    p.add_argument('--data',default='pet_data');p.add_argument('--out',default='pet_runs');p.add_argument('--epochs',type=int);p.add_argument('--lr',type=float)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.batch<1 or a.accum<1 or (a.epochs is not None and a.epochs<1):p.error('Batch, accumulation and epochs must be positive.')
    train(a) if a.command=='train' else evaluate(a)
if __name__=='__main__':main()

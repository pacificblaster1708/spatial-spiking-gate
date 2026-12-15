"""Optional refresh of numeric inputs for native TikZ figures.
The TeX project ships with all inputs and compiles independently.
Run at package root: python export_tex_data.py data/mesh10.npz
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from data import load,partitions
from backbone import build,forward,edge_values,mpr

D=Path('paper/figures/data')
def write(name,items):
    (D/(name+'.tex')).write_text('\n'.join(items)+'\n',encoding='ascii')

def points(name,p,width,height,values=None,angle=.55):
    # Orthographic projection. Store coordinates in TeX points relative to the panel center.
    a,b,z=p.numpy().T
    u=a*math.cos(angle)-b*math.sin(angle)
    dep=b*math.cos(angle)+a*math.sin(angle)
    v=z*.916+dep*.4
    s=min(width/np.ptp(u),height/np.ptp(v))
    u=(u-u.min()-np.ptp(u)/2)*s
    v=(v-v.min()-np.ptp(v)/2)*s
    if values is None:
        tone=np.rint(32*(dep-dep.min())/np.ptp(dep))
    else:
        q=np.quantile(np.abs(values),.95)
        tone=np.rint(32+32*np.clip(values/q,-1.,1.))
    lines=['% x in pt, y in pt, palette index. Back to front.']
    for i in np.argsort(-dep):
        lines.append(r'\CloudPoint{%.3f}{%.3f}{%d}'%(u[i],v[i],tone[i]))
    write(name,lines)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('cache',help='ModelNet10 file prepared using mesh10, in pilot order')
    args=p.parse_args()
    torch.set_num_threads(2)
    D.mkdir(parents=True,exist_ok=True)
    x,y,test=load(args.cache)
    t,v,e=partitions(y,test)
    r=np.load('results/refit/scores.npz')
    net=build(weights='results/pilot/best.pt').eval()
    w=torch.load('results/refit/joint.pt',weights_only=True,map_location='cpu')
    assert np.array_equal(r['ids'],e.numpy()) and np.array_equal(y[e].numpy(),r['labels'])
    points('chair',x[e[153]],52,65)
    cases=[]
    names=['Bathtub','Bed','Chair','Desk','Dresser','Monitor','Nightstand','Sofa','Table','Toilet']
    for j,idx in enumerate([525,298,370]):
        z=r['base'][idx]
        new=r['refit'][idx]
        truth=int(r['labels'][idx])
        other=int(z.argmax() if z.argmax()!=truth else new.argmax())
        pos=x[e[idx]].reshape(8,128,3)
        tr={}
        out=forward(net,pos,trace=tr)
        h=torch.cat(tr['bits'],-1)
        u=pos-pos.mean(1,keepdim=True)
        u/=u.norm(dim=-1,keepdim=True).amax(1,keepdim=True).clamp_min(1e-6)
        a,b,d=(1-(u.unsqueeze(-1)-u.new_tensor([-1.,0.,1.])).abs()).clamp_min(0).unbind(2)
        phi=(a[...,None,None]*b[...,None,:,None]*d[...,None,None,:]).flatten(2)
        W=(w['weight'][:,truth]-w['weight'][:,other]).view(27,512)
        vals=w['gain']*torch.einsum('bnv,vc,bnc->bn',phi,W,h)
        change=vals.mean()+w['gain']*(w['bias'][truth]-w['bias'][other])
        pre=z[truth]-z[other]
        post=new[truth]-new[other]
        assert abs(float(change)-(post-pre))<1e-3 and np.max(abs(out.mean(0).numpy()-z))<1e-3
        print('Checked case',idx,'true',names[truth],'margin',pre,post)
        points('case'+str(idx),pos.reshape(-1,3),122,78,vals.flatten().numpy(),[.58,.47,.55][j])
        cases.append(r'\CasePanel{%d}{%s}{%d}{%s}{%s}{%s}{%+.2f}{%+.2f}{%s}'%(
              80+160*j,chr(97+j),idx,names[truth],names[z.argmax()],names[new.argmax()],pre,post,
              'spTeal' if new.argmax()==truth else 'spRed'))
    write('cases',cases)
    pos=x[v[:24],:128]
    m=net.model
    index=m.knn(pos.transpose(1,2),m.k)
    p,q=edge_values(pos,index,m.conv1,False)
    current=p.max(2).values+q
    rectified=mpr(4*current)
    ratio=rectified/(1+.5*current.sigmoid()+1.e-6)
    for name,z in zip(['current','rectified','voltage'],[current,rectified,ratio]):
        h,_=np.histogram(z.numpy(),bins=80,range=(-2,3))
        write(name,['% Bins on [-2,3], each height divided by its panel maximum.']+
              [r'\HistBin{%d}{%.7f}'%(i,a) for i,a in enumerate(h/h.max())])
    d=json.loads(Path('results/probe128.json').read_text())
    f=[100*z for z in d['permutation_hamming']['factor']]
    g=[100*n/den for n,den in d['probes']]
    write('probes',[r'\ProbeRow{%d}{%.6f}{%.2f}{%.6f}{%.2f}'%(i+1,a,a,b,b) for i,(a,b) in enumerate(zip(f,g))])
    labels=r['labels']
    base=r['base'].argmax(1)
    post=r['refit'].argmax(1)
    good=np.bincount(labels[(base!=labels)&(post==labels)],minlength=10)
    bad=np.bincount(labels[(base==labels)&(post!=labels)],minlength=10)
    assert sum(good)==43 and sum(bad)==8
    write('repairs',[r'\RepairRow{%d}{%d}{%s}{%d}{%d}'%(col,row,names[i],good[i],bad[i])
          for col,ids in enumerate([[6,3,8,4,0],[5,9,2,1,7]]) for row,i in enumerate(ids)])
if __name__=='__main__':main()


"""Training value of the two training-only storms: saved fits (with) against refits (without), same encoder, split and cells."""
import os, glob, numpy as np, pandas as pd
os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", ".")); pd.set_option("display.width",250,"display.max_columns",40,"display.max_rows",200)
from concurrent.futures import ProcessPoolExecutor
import sys; sys.path.insert(0,".")
def met(y,p):
    y,p=y.astype(float),p.astype(float); a,b=y>.5,p>.5; w=y>.5
    return dict(n=len(y),r2=1-((p-y)**2).sum()/((y-y.mean())**2).sum(),csi=(a&b).sum()/max((a|b).sum(),1),rmse_wet=np.sqrt(((p-y)[w]**2).mean()),bias=(p-y).mean(),deep_bias=(p-y)[y>4].mean() if (y>4).sum()>50 else np.nan)
from utils.micro import build_blocks, load_pool
b=build_blocks(load_pool()); area=np.asarray(b["s_area"]);
out=[]
for g in (1,2):
    A=pd.read_parquet(f"img/preds/l12_target/OursL2_log1p_g{g}.parquet")
    fs=glob.glob(f"diag/trainonly/drop_g{g}_*.parquet"); B=pd.concat([pd.read_parquet(f) for f in fs]) if fs else pd.DataFrame()
    if not len(B): print("none yet",g); continue
    for (e,s,h),x in B[B["drop"]].groupby(["enc","seed","held"],observed=True):
        z=A[(A.enc==e)&(A.seed==s)&(A.held.astype(str)==h)].set_index("row").reindex(x.row); assert np.allclose(z.y_ft,x.y_ft,atol=1e-3)
        y=x.y_ft.to_numpy(); ar=area[x.row]
        for a in ["all"]+sorted(set(ar)):
            m=np.ones(len(y),bool) if a=="all" else ar==a
            for tag,p in (("with",z.pred.to_numpy()),("without",x.pred.to_numpy())): out.append(dict(g=g,enc=e,seed=s,held=h,area=str(a),version=tag,**met(y[m],p[m])))
    q=B[~B["drop"]]
    for (e,s,h),x in q.groupby(["enc","seed","held"],observed=True):
        z=A[(A.enc==e)&(A.seed==s)&(A.held.astype(str)==h)].set_index("row").reindex(x.row); print("refit check",g,h,"saved r2 %.4f refit %.4f max|diff| %.4f"%(met(x.y_ft.to_numpy(),z.pred.to_numpy())["r2"],met(x.y_ft.to_numpy(),x.pred.to_numpy())["r2"],np.abs(z.pred.to_numpy()-x.pred.to_numpy()).max()))
O=pd.DataFrame(out); O.to_csv("diag/trainonly/training_value.csv",index=False)
T=O.groupby(["g","held","area","version"])[["r2","csi","rmse_wet","bias","deep_bias"]].mean().unstack("version"); print(T.round(3).to_string())
W=O.pivot_table(index=["g","held","area","enc","seed"],columns="version",values="r2"); W["d"]=W["with"]-W["without"]; print("fits where training with the storm is better (R2):"); print(W.d.groupby(level=[0,1,2]).agg(["mean","min","max",lambda v:f"{(v>0).sum()}/{len(v)}"]).round(3).to_string())
Z=O[(O.area=="all")&(O.held!="Harvey 2017")].groupby(["g","version","held"])[["r2","csi"]].mean().groupby(level=[0,1]).median(); print("median over test storms\n",Z.round(3).to_string()); print("ANA_END")

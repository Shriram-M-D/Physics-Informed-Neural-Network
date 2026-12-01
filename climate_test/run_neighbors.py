import os; os.environ["OMP_NUM_THREADS"]="4"
import numpy as np, pandas as pd, warnings, json, time; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
R="/Users/raghottamgirishnadgoudar/RVCE/AA EL/"
exec(open(R+"climate_test/run_tests.py").read().split("rng=np.random")[0])   # df, tr, va, te, sets, nse, med
# ---- neighbour features: only TRAIN wells' readings, leave-one-out for train rows ----
st=df.drop_duplicates("station_id")[["station_id","lat","lon"]].set_index("station_id")
xy=np.c_[st.lat.values*111.2, st.lon.values*111.2*np.cos(np.radians(15))]; sidx={s:i for i,s in enumerate(st.index)}
D=np.sqrt(((xy[:,None,:]-xy[None,:,:])**2).sum(-1))   # km, 1542x1542
trs=np.array([sidx[s] for s in tr.station_id.unique()])
df["si"]=df.station_id.map(sidx); df["cmo"]=df.month.str[5:].astype(int)
NB=[]
def nb_feats(group_mask_cols):
    pass
out=np.full((len(df),12),np.nan)
cols=["nb_m25","nb_m50","nb_m100","nb_knn5","nb_n50","nb_cl50","nb_cl100","nb_cl_knn10","nb_amp50","nb_bas","nb_dist1","nb_mstate"]
trdf=df[df.split=="train"]
# same-month lookup: month -> (si array, dh array) of train readings
bym={m:(g.si.values,g.dh_m.values) for m,g in trdf.groupby("month")}
# calendar-month climatology per train well: mean dh by (si, cmo)
clim=trdf.groupby(["si","cmo"]).dh_m.mean().unstack().reindex(columns=range(1,13))
climM=np.full((len(st),12),np.nan); climM[clim.index.values]=clim.values
amp=np.nanmax(climM,1)-np.nanmin(climM,1)
basin=df.drop_duplicates("station_id").set_index("station_id").basin.reindex(st.index).values
bas_codes=pd.factorize(basin)[0]
pos={i:k for k,i in enumerate(df.index)}
for m,g in df.groupby("month"):
    sA,yA=bym.get(m,(np.array([],int),np.array([])))
    for idx,row in zip(g.index,g.itertuples()):
        i=row.si; k=pos[idx]
        msk=sA!=i; s=sA[msk]; y=yA[msk]
        if len(s)==0: continue
        d=D[i,s]
        for c,r in zip((0,1,2),(25,50,100)):
            w=np.exp(-0.5*(d/r)**2); out[k,c]=(w*y).sum()/w.sum() if w.sum()>1e-6 else np.nan
        o=np.argsort(d)[:5]; out[k,3]=y[o].mean(); out[k,10]=d[o[0]]
        out[k,4]=(d<50).sum(); out[k,11]=y.mean()
        same=bas_codes[s]==bas_codes[i]; out[k,9]=y[same].mean() if same.any() else np.nan
        # climatology of neighbours for this calendar month, other train wells
        others=trs[trs!=i]; dc=D[i,others]; cv=climM[others,row.cmo-1]; ok=~np.isnan(cv)
        for c,r in ((5,50),(6,100)):
            w=np.exp(-0.5*(dc[ok]/r)**2); out[k,c]=(w*cv[ok]).sum()/w.sum() if w.sum()>1e-6 else np.nan
        o=np.argsort(np.where(ok,dc,np.inf))[:10]; out[k,7]=cv[o].mean()
        av=amp[others]; ok2=~np.isnan(av); w=np.exp(-0.5*(dc[ok2]/50)**2); out[k,8]=(w*av[ok2]).sum()/w.sum() if w.sum()>1e-6 else np.nan
for j,c in enumerate(cols): df[c]=out[:,j]
tr,va,te=[df[df.split==s] for s in ("train","val","test")]
print("neighbour feature nan frac:",df[cols].isna().mean().round(3).to_dict(),flush=True)
print("corr with target (test):",{c:round(float(np.corrcoef(te[c].fillna(te[c].mean()),te.dh_m)[0,1]),3) for c in cols},flush=True)
NBC=cols
sets2={
 "N0 baseline F0":sets["F0 baseline: location, month, calendar time, GRACE"],
 "N1 F0 + neighbour same-month (leave-one-out)":sets["F0 baseline: location, month, calendar time, GRACE"]+["nb_m25","nb_m50","nb_m100","nb_knn5","nb_n50","nb_bas","nb_dist1","nb_mstate"],
 "N2 F0 + neighbour seasonal climatology":sets["F0 baseline: location, month, calendar time, GRACE"]+["nb_cl50","nb_cl100","nb_cl_knn10","nb_amp50"],
 "N3 F0 + all neighbour features":sets["F0 baseline: location, month, calendar time, GRACE"]+NBC,
 "N4 F3 (climate) + all neighbour features":sets["F3 + rainfall + POWER"]+NBC,
 "N5 neighbours + month + location only":LOC+["cm"]+NBC,
}
rng=np.random.default_rng(1)
grid=[dict(learning_rate=float(rng.choice([0.02,0.04,0.08])),max_leaf_nodes=int(rng.choice([8,15,31,63])),min_samples_leaf=int(rng.choice([20,40,80,160])),l2_regularization=float(rng.choice([0,1,10])),max_iter=int(rng.choice([200,400,800])),max_features=float(rng.choice([0.4,0.7,1.0]))) for _ in range(14)]
res={};P={}
for name,F in sets2.items():
    best=None
    for cfg in grid:
        m=HistGradientBoostingRegressor(random_state=0,**cfg).fit(tr[F],tr.dh_m); v=nse(va.dh_m.values,m.predict(va[F]))
        if best is None or v>best[0]: best=(v,cfg,m)
    v,cfg,m=best; p=m.predict(te[F]); P[name]=p
    res[name]=dict(val_pooled=v,test_pooled=nse(te.dh_m.values,p),test_median=med(te,p),cfg=cfg)
    print(f"{name:50s} val {v:.3f} | TEST pooled {res[name]['test_pooled']:.3f} median/well {res[name]['test_median']:.3f} {cfg}",flush=True)
json.dump(res,open(R+"climate_test/results_neighbors.json","w"),indent=1)
np.save(R+"climate_test/test_preds_neighbors.npy",P,allow_pickle=True)
te[["station_id","month","dh_m"]].to_csv(R+"climate_test/test_rows.csv",index=False)

import os; os.environ["OMP_NUM_THREADS"]="4"
import numpy as np, pandas as pd, warnings, json, time; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
R="/Users/raghottamgirishnadgoudar/RVCE/AA EL/"
w=pd.read_csv(R+"backend/data/processed/wells/wells_monthly.csv")
cf=pd.read_csv(R+"climate_test/climate_features.csv.gz")
g=pd.read_csv(R+"backend/data/processed/grace/mascon_series_karnataka.csv").pivot_table(index="month",columns="mascon_id",values="tws_mm",aggfunc="mean")
g.index=pd.PeriodIndex(g.index,freq="M"); g=g.reindex(pd.period_range("2011-01","2022-04",freq="M")).interpolate(limit_direction="both")
V=[2,3,5,6,8,9]; g=g[V]; g.columns=[f"tws{c}" for c in V]; g.index=g.index.astype(str)
df=w.merge(cf,on=["station_id","month"]).join(g,on="month")
df["mi"]=pd.PeriodIndex(df.month,freq="M").astype("int64"); df["cm"]=df.month.str[5:].astype(int)
tr,va,te=[df[df.split==s] for s in ("train","val","test")]
nse=lambda y,p:1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def med(d,p): return d.assign(p=p).groupby("station_id").apply(lambda s:nse(s.dh_m.values,s.p.values)).median()
RAIN=["rain","rain_l1","rain_l2","rain_l3","rain_s3","rain_s6","rain_s12","rain_anom","rain_anom_s3","rain_anom_s6","rain_anom_s12","rain_lastmonsoon","rain_lastmonsoon_anom","clim_rain_mean"]
PW=[c for p in ["GWETROOT","GWETTOP","T2M","EVLAND","RH2M"] for c in (p,p+"_l1",p+"_l3",p+"_r3",p+"_r6")]
LOC=["lat","lon","ground_elev_m"]; TW=[c for c in df.columns if c.startswith("tws")]
sets={
 "F0 baseline: location, month, calendar time, GRACE":LOC+["cm","mi"]+TW,
 "F1 + rainfall (CHIRPS)":LOC+["cm","mi"]+TW+RAIN,
 "F2 + wetness/temperature/ET/humidity (POWER)":LOC+["cm","mi"]+TW+PW,
 "F3 + rainfall + POWER":LOC+["cm","mi"]+TW+RAIN+PW,
 "F4 rainfall + POWER, no GRACE":LOC+["cm","mi"]+RAIN+PW,
 "F5 rainfall + POWER + GRACE, no calendar time":LOC+["cm"]+TW+RAIN+PW,
 "F6 rainfall only, no GRACE, no calendar time":LOC+["cm"]+RAIN,
}
rng=np.random.default_rng(0)
grid=[dict(learning_rate=float(rng.choice([0.02,0.04,0.08])),max_leaf_nodes=int(rng.choice([8,15,31,63])),min_samples_leaf=int(rng.choice([20,40,80,160])),l2_regularization=float(rng.choice([0,1,10])),max_iter=int(rng.choice([200,400,800])),max_features=float(rng.choice([0.4,0.7,1.0]))) for _ in range(14)]
res={};preds={}
for name,F in sets.items():
    t0=time.time();best=None
    for cfg in grid:
        m=HistGradientBoostingRegressor(random_state=0,**cfg).fit(tr[F],tr.dh_m)
        v=nse(va.dh_m.values,m.predict(va[F]))
        if best is None or v>best[0]: best=(v,cfg,m)
    v,cfg,m=best; p=m.predict(te[F]); preds[name]=p
    res[name]=dict(val_pooled=v,test_pooled=nse(te.dh_m.values,p),test_median=med(te,p),cfg=cfg)
    print(f"{name:50s} val {v:.3f} | TEST pooled {res[name]['test_pooled']:.3f} median/well {res[name]['test_median']:.3f}  ({time.time()-t0:.0f}s) {cfg}",flush=True)
json.dump(res,open(R+"climate_test/results.json","w"),indent=1)
np.save(R+"climate_test/test_preds.npy",{k:v for k,v in preds.items()},allow_pickle=True)

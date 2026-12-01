"""Combined CGWB panel: quarterly (2,831) + monthly key-wells (2,701) -> one panel.
Drops monthly stations within 1 km of a quarterly station (same well).
Re-runs spatially-blocked IDW on 2013-2024 with a 2013-2019 baseline.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

BASE = "data_external/nwic"

def pooled_nse(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    den=((y-y.mean())**2).sum()
    return float(1-((y-p)**2).sum()/den) if den>0 else float("nan")
def rmse(y,p): return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))
def idw(qx,qy,sx,sy,sv,k=8,p=2.0):
    t=cKDTree(np.column_stack([sx,sy])); kk=min(k,len(sx))
    d,i=t.query(np.column_stack([qx,qy]),k=kk)
    if kk==1: d,i=d[:,None],i[:,None]
    w=1.0/np.maximum(d,1.0)**p
    return (w*sv[i]).sum(1)/w.sum(1)

# quarterly panel
q=pd.read_parquet(f"{BASE}/ka_wells_full.parquet")[["station_id","month","dtw_mbgl","lat","lon"]]
q["src"]="quarterly"
q["station_id"]="Q|"+q.station_id

# monthly panel
m=pd.concat([pd.read_csv(f"{BASE}/ka_gwl_monthly_1971_2020.csv",low_memory=False),
             pd.read_csv(f"{BASE}/ka_gwl_monthly_2021_2025.csv",low_memory=False)])
m["dt"]=pd.to_datetime(m["Monitoring Date"],format="mixed",dayfirst=True,errors="coerce")
m=m.dropna(subset=["dt","Latitude","Longitude"])
m["month"]=m.dt.dt.to_period("M").astype(str)
m["dtw"]=pd.to_numeric(m["Ground Water Level"],errors="coerce")
m=m[(m.dtw>-5)&(m.dtw<300)]
mg=(m.groupby(["Station Code","month"])
      .agg(dtw_mbgl=("dtw","median"),lat=("Latitude","first"),lon=("Longitude","first"))
      .reset_index())
mg["station_id"]="M|"+mg["Station Code"].astype(str)
mg=mg[["station_id","month","dtw_mbgl","lat","lon"]]
mg["src"]="monthly"

# drop monthly stations within 1 km of a quarterly station
qm=q.drop_duplicates("station_id")[["lat","lon"]].values
lat0=13.5
def pr(lo,la): return lo*111.32*np.cos(np.radians(lat0)),la*110.57
qx,qy=pr(qm[:,1],qm[:,0]); t=cKDTree(np.column_stack([qx,qy]))
mu=mg.drop_duplicates("station_id")[["station_id","lat","lon"]]
mx,my=pr(mu.lon.values,mu.lat.values); d,_=t.query(np.column_stack([mx,my]))
keep=set(mu.station_id[d>1.0])
mg=mg[mg.station_id.isin(keep)]
print(f"monthly stations kept after 1km dedup: {mg.station_id.nunique():,} / {len(mu):,}")

g=pd.concat([q,mg],ignore_index=True)
g=g[(g.month>="2013-01")&(g.month<="2024-08")].copy()
b=g[g.month<="2019-12"].groupby("station_id").agg(base=("dtw_mbgl","mean"),nb=("dtw_mbgl","size"))
g=g.merge(b,on="station_id",how="left"); g=g[g.nb>=6].copy()
g["dh_m"]=g.dtw_mbgl-g.base
print(f"combined panel: {len(g):,} station-months, {g.station_id.nunique():,} stations")
print("  by source:", g.groupby("src").station_id.nunique().to_dict())

def run(df,nblocks=8,tag=""):
    st=df[["station_id","lat","lon"]].drop_duplicates("station_id").reset_index(drop=True)
    xy=np.column_stack([st.lat,st.lon]); xy=(xy-xy.mean(0))/xy.std(0)
    st["block"]=KMeans(n_clusters=nblocks,n_init=10,random_state=0).fit_predict(xy)
    df=df.merge(st[["station_id","block"]],on="station_id",how="left")
    pred=np.full(len(df),np.nan)
    for bl in sorted(df.block.unique()):
        te=df[df.block==bl]; tr=df[df.block!=bl]
        for mo,gg in te.groupby("month"):
            s=tr[tr.month==mo]
            if len(s)<10: continue
            pred[gg.index.values]=idw(gg.lon.values,gg.lat.values,s.lon.values,s.lat.values,s.dh_m.values)
    ok=~np.isnan(pred); dd=df[ok]
    per=dd.groupby("station_id").apply(lambda x: pooled_nse(x.dh_m,pred[x.index]) if len(x)>=8 else np.nan,include_groups=False).dropna()
    out={"stations":int(df.station_id.nunique()),"rows":int(len(df)),
         "blocked_idw_pooled_nse":round(pooled_nse(dd.dh_m,pred[ok]),3),
         "blocked_idw_median_station_nse":round(float(per.median()),3) if len(per) else None,
         "blocked_idw_rmse_m":round(rmse(dd.dh_m,pred[ok]),3)}
    print(tag,json.dumps(out,indent=1)); return out

res={"quarterly_only":run(q[(q.month>="2013-01")&(q.month<="2024-08")].merge(b,on="station_id",how="left").pipe(lambda x:x[x.nb>=6]).assign(dh_m=lambda x:x.dtw_mbgl-x.base),8,"\n== QUARTERLY ONLY =="),
     "combined":run(g,8,"\n== COMBINED ==")}
json.dump(res,open("reports/telemetry/combined_network.json","w"),indent=1)

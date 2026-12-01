"""Does the CGWB aquifer map rescue the static groundwater-potential map?

Re-runs the Part-12 static map with aquifer material/age added as features.
Compares blocked-CV NSE: baseline features vs + aquifer.
"""
from __future__ import annotations
import json, glob, sys
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
sys.path.insert(0,"src")
from data import power

def pooled_nse(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return float(1-((y-p)**2).sum()/((y-y.mean())**2).sum())
def rmse(y,p): return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))

aq=gpd.read_file(glob.glob("data_external/nwic/aquifer_shp/*.shp")[0]).to_crs(4326)
aq=aq[aq.pas_name!="Unclassified"]
print("aquifer polygons:",len(aq))

st=pd.read_csv("backend/data/processed/wells/stations.csv").dropna(subset=["lat","lon"])
w=pd.read_csv("backend/data/processed/wells/wells_monthly.csv",usecols=["station_id","dtw_mbgl"])
tgt=w.groupby("station_id").dtw_mbgl.mean().rename("target")
st=st.merge(tgt,left_on="station_id",right_index=True,how="inner")
pts=gpd.GeoDataFrame(st,geometry=gpd.points_from_xy(st.lon,st.lat),crs=4326)
j=gpd.sjoin(pts,aq[["pas_name","mas_name","age","geometry"]],how="left",predicate="within")
j=j[~j.index.duplicated()]
j=j.drop(columns=["index_right"],errors="ignore")
print("wells with aquifer:",j.pas_name.notna().sum(),"/",len(j))
print(j.pas_name.value_counts().head(10).to_string())

met=power.monthly_features(j[["station_id","lat","lon"]].drop_duplicates("station_id").rename(columns={"station_id":"station_code"}))
clim=met.groupby("station_code").agg(rain=("rain","mean"),gwetroot=("gwetroot","mean"),
    gwettop=("gwettop","mean"),evland=("evland","mean"),t2m=("t2m","mean"),rh2m=("rh2m","mean")).reset_index().rename(columns={"station_code":"station_id"})
j=j.merge(clim,on="station_id",how="left")
j=j.dropna(subset=["target","ground_elev_m","rain"]).reset_index(drop=True)

base=["lat","lon","ground_elev_m","rain","gwetroot","gwettop","evland","t2m","rh2m"]
# aquifer as categorical codes + one-hot for principal system
j["pas_c"]=j.pas_name.fillna("NA").astype("category").cat.codes
j["mas_c"]=j.mas_name.fillna("NA").astype("category").cat.codes
j["age_c"]=j.age.fillna("NA").astype("category").cat.codes

dums=pd.get_dummies(j.pas_name.fillna("NA"),prefix="pas",dtype=float)
j=pd.concat([j,dums],axis=1)
xy=np.column_stack([j.lat,j.lon]); xy=(xy-xy.mean(0))/xy.std(0)
j["block"]=KMeans(n_clusters=8,n_init=10,random_state=0).fit_predict(xy)

def cv(cols,tag):
    X=j[cols].values; y=j.target.values; pred=np.full(len(j),np.nan)
    for tr,te in GroupKFold(n_splits=5).split(X,y,groups=j.block.values):
        m=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,random_state=0)
        m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
    out={"pooled_nse":round(pooled_nse(y,pred),3),"rmse_m":round(rmse(y,pred),2),"n":int(len(j))}
    print(tag,json.dumps(out)); return out

res={"n_wells":int(len(j))}
res["baseline_features"]=cv(base,"\n== BASELINE (no geology) ==")
res["plus_aquifer_material"]=cv(base+["pas_c","mas_c","age_c"],"\n== + AQUIFER (codes) ==")
res["plus_aquifer_onehot"]=cv(base+list(dums.columns),"\n== + AQUIFER (one-hot) ==")
json.dump(res,open("reports/telemetry/aquifer_static.json","w"),indent=1)

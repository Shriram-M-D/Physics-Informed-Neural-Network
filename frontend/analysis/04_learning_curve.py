import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from scipy.spatial import cKDTree
D="/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/data/processed/"
df=pd.read_csv(D+"wells/wells_monthly.csv")
g=pd.read_csv(D+"grace/mascon_series_karnataka.csv"); g=g[(g.month>="2012-06")&(g.month<="2022-04")]
G=g.pivot_table(index="month",columns="mascon_id",values="tws_mm",aggfunc="mean")
G.index=pd.PeriodIndex(G.index,freq="M"); G=G.reindex(pd.period_range("2012-06","2022-04",freq="M")).interpolate(limit_direction="both")
G.columns=[f"tws{c}" for c in G.columns]; G.index=G.index.astype(str)
df=df.join(G,on="month")
df["mi"]=pd.PeriodIndex(df.month,freq="M").astype("int64"); df["cm"]=df.month.str[5:].astype(int)
df["x"]=df.lon*np.cos(np.radians(15))*111.2; df["y"]=df.lat*111.2
F=["lat","lon","ground_elev_m","mi","cm"]+list(G.columns)
te=df[df.split=="test"].copy()
def nse(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def score(p):
    te["p"]=p
    per=te.groupby("station_id").apply(lambda s: nse(s.dh_m.values,s.p.values))
    return nse(te.dh_m.values,p), per.median()
def idw(tr):
    out=np.full(len(te),np.nan)
    for m,idx in te.groupby("month").groups.items():
        s=tr[tr.month==m]
        if len(s)<3: out[te.index.get_indexer(idx)]=0; continue
        t=cKDTree(s[["x","y"]].values); k=min(8,len(s))
        d,i=t.query(te.loc[idx,["x","y"]].values,k=k); w=1/np.maximum(d,1)**2
        out[te.index.get_indexer(idx)]=(w*s.dh_m.values[i]).sum(1)/w.sum(1)
    return out
def ridge(tr):
    # statewide month fixed effect + lat/lon/elev; one-hot month
    X=lambda d: pd.get_dummies(d.month).reindex(columns=sorted(df.month.unique()),fill_value=0).astype(float).values
    r=Ridge(alpha=1.0).fit(X(tr),tr.dh_m); return r.predict(X(te))
def gbm(tr,seed):
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40,random_state=seed).fit(tr[F],tr.dh_m)
    return m.predict(te[F])
trs=df[df.split=="train"].station_id.unique()
res=[]
for frac in [0.1,0.2,0.4,0.6,0.8,1.0]:
    for seed in range(5 if frac<1 else 1):
        rng=np.random.default_rng(seed); S=rng.choice(trs,int(round(frac*len(trs))),replace=False)
        tr=df[df.station_id.isin(S)]
        for name,f in [("IDW same-month k=8",lambda: idw(tr)),("Ridge month-effect",lambda: ridge(tr)),("GBM lat/lon/elev/time/GRACE",lambda: gbm(tr,seed))]:
            a,b=score(f()); res.append((frac,len(S),seed,name,a,b))
r=pd.DataFrame(res,columns=["frac","n_st","seed","model","nse_pooled","nse_median"])
r.to_csv("learning_curve.csv",index=False)
print(r.groupby(["model","frac"]).agg(n_st=("n_st","first"),pooled=("nse_pooled","mean"),pooled_sd=("nse_pooled","std"),median=("nse_median","mean")).round(3).to_string())

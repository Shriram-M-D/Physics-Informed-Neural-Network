import pandas as pd, numpy as np
from scipy.spatial import cKDTree
D="/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/data/processed/"
df=pd.read_csv(D+"wells/wells_monthly.csv")
df["cm"]=df.month.str[5:]; df["yr"]=df.month.str[:4].astype(int)
tot=df.dh_m.var()
print("total var dh", round(tot,3))
# variance decomposition
st_mean=df.groupby("station_id").dh_m.transform("mean")
seas=df.groupby(["station_id","cm"]).dh_m.transform("mean")
print("frac var: station mean", round(st_mean.var()/tot,3), "station seasonal climatology (incl mean)", round(1-((df.dh_m-seas)**2).mean()/((df.dh_m-df.dh_m.mean())**2).mean(),3))
# regional month effect: mean of all wells per month
mmean=df.groupby("month").dh_m.transform("mean")
r=df.dh_m-st_mean
print("frac within-station var explained by statewide monthly mean:", round(1-((r-(mmean-mmean.mean()))**2).mean()/(r**2).mean(),3))
# basin-month mean
bm=df.groupby(["basin","month"]).dh_m.transform("mean")
print("frac within-station var explained by basin-month mean:", round(1-(((df.dh_m-bm)-(df.dh_m-bm).groupby(df.station_id).transform('mean'))**2).mean()/(r**2).mean(),3))
# residual after station seasonal climatology
df["anom"]=df.dh_m-seas
# Deseasonalised anomaly persistence: same station, consecutive obs 3 months apart, and same cal month 1yr apart
df["p"]=pd.PeriodIndex(df.month,freq="M").astype("int64")
df=df.sort_values(["station_id","p"])
for lag in [3,4,9,12]:
    a=df[["station_id","p","anom","dh_m"]]
    b=a.copy(); b["p"]=b.p-lag
    m=a.merge(b,on=["station_id","p"],suffixes=("","_l"))
    print(f"lag {lag}mo pairs {len(m)}: corr(dh)={np.corrcoef(m.dh_m,m.dh_m_l)[0,1]:.3f} corr(deseason anom)={np.corrcoef(m.anom,m.anom_l)[0,1]:.3f}")
# Spatial: pairwise correlation vs distance for same-month dh, within-station-centered
df["c"]=df.dh_m-st_mean
P=df.pivot(index="station_id",columns="month",values="c")
A=df.pivot(index="station_id",columns="month",values="anom")
st=pd.read_csv(D+"wells/stations.csv").set_index("station_id").loc[P.index]
xy=np.c_[st.lat.values, st.lon.values*np.cos(np.radians(15))]*111.2
tree=cKDTree(xy)
pairs=tree.query_pairs(150,output_type="ndarray")
d=np.linalg.norm(xy[pairs[:,0]]-xy[pairs[:,1]],axis=1)
Pv=P.values; Av=A.values
def pc(V,i,j):
    x,y=V[i],V[j]; m=~np.isnan(x)&~np.isnan(y)
    if m.sum()<10: return np.nan
    return np.corrcoef(x[m],y[m])[0,1]
cs=np.array([pc(Pv,i,j) for i,j in pairs]); ca=np.array([pc(Av,i,j) for i,j in pairs])
for lo,hi in [(0,1),(1,5),(5,10),(10,25),(25,50),(50,100),(100,150)]:
    k=(d>=lo)&(d<hi)
    print(f"dist {lo}-{hi} km: pairs={k.sum()} median corr centered dh={np.nanmedian(cs[k]):.2f} median corr deseason anom={np.nanmedian(ca[k]):.2f}")
# nearest neighbour distance
dn,_=tree.query(xy,k=2); print("NN dist km quantiles", np.percentile(dn[:,1],[10,25,50,75,90]).round(1))
# split-specific: test station to nearest train station
tr=st.split=="train"; tt=cKDTree(xy[tr.values])
for s in ["val","test"]:
    dd,_=tt.query(xy[(st.split==s).values]); print(s,"-> nearest train station km quantiles", np.percentile(dd,[10,25,50,75,90]).round(1))
# effective number of stations: mean pairwise corr across all pairs (centered dh) with >=10 overlap
rng=np.random.default_rng(0); n=len(Pv)
I=rng.integers(0,n,20000); J=rng.integers(0,n,20000); k=I!=J
allc=np.array([pc(Pv,i,j) for i,j in zip(I[k],J[k])]); rbar=np.nanmean(allc)
print("mean pairwise corr (random pairs, centered dh):", round(rbar,3), " N_eff stations ~", round(n/(1+(n-1)*rbar),1))
alla=np.array([pc(Av,i,j) for i,j in zip(I[k],J[k])]); ra=np.nanmean(alla)
print("mean pairwise corr deseasonalised:", round(ra,3), " N_eff ~", round(n/(1+(n-1)*ra),1) if ra>0 else 'n/a')
# per-station temporal ESS with AR(1) at obs spacing ~3mo
a=df[["station_id","p","c"]]; b=a.copy(); b.p=b.p-3
m=a.merge(b,on=["station_id","p"],suffixes=("","_l")); r1=np.corrcoef(m.c,m.c_l)[0,1]
nobs=df.groupby("station_id").size().median()
print("lag-3 corr centered:",round(r1,3),"median obs",nobs,"ESS per station (AR1)",round(nobs*(1-r1)/(1+r1),1))

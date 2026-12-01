import pandas as pd, numpy as np
D="/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/data/processed/"
df=pd.read_csv(D+"wells/wells_monthly.csv")
mc=pd.read_csv(D+"grace/mascons_karnataka.csv"); print(mc.to_string())
V=[2,3,5,6,8,9]
def asg(lat,lon):
    for _,r in mc.iterrows():
        if r.lat_min<=lat<r.lat_max and r.lon_min<=lon<r.lon_max: return int(r.mascon_id)
    return -1
st=pd.read_csv(D+"wells/stations.csv"); st["mascon"]=[asg(a,b) for a,b in zip(st.lat,st.lon)]
print(pd.crosstab(st.mascon,st.split,margins=True))
print("stations outside valid mascons:",(~st.mascon.isin(V)).sum())
g=pd.read_csv(D+"gws/mascon_gws_karnataka.csv"); g=g[(g.month>="2013-01")&(g.month<="2022-04")]
print("GRACE months 2013-01..2022-04 per mascon:", g.groupby("mascon_id").gws_mm.count().to_dict(), "tws:",g.groupby("mascon_id").tws_mm.count().to_dict())
allm=pd.period_range("2013-01","2022-04",freq="M").astype(str)
gm=set(g.month); print("missing GRACE months:", len(set(allm)-gm), sorted(set(allm)-gm)[:40])
wm=set(df.month); print("well months w/o GRACE:", sorted(wm-gm))
print("sigma_mm median", g.sigma_mm.median().round(1), "gws std per mascon", g[g.mascon_id.isin(V)].groupby("mascon_id").gws_mm.std().round(1).to_dict())
df=df.merge(st[["station_id","mascon"]],on="station_id")
mm=df.groupby(["mascon","month"]).dh_m.agg(["mean","size"]).reset_index()
x=mm.merge(g,left_on=["mascon","month"],right_on=["mascon_id","month"])
x=x[x.mascon.isin(V)&(x["size"]>=20)]
print("region-month samples (mascon x month with >=20 wells & GRACE):",len(x))
for mid,s in x.groupby("mascon"):
    print(mid, "n",len(s), "corr(mean dh, gws)=%.2f corr(mean dh, tws)=%.2f"%(np.corrcoef(s["mean"],s.gws_mm)[0,1] if s.gws_mm.notna().sum()>3 else np.nan, np.corrcoef(s["mean"],s.tws_mm)[0,1]))
# how much of a single well's variance does mascon-mean explain
df=df.merge(mm.rename(columns={"mean":"mmean"})[["mascon","month","mmean"]],on=["mascon","month"])
c=df.dh_m-df.groupby("station_id").dh_m.transform("mean")
print("R2 of single-well centered dh from its mascon-month mean of all wells:", round(1-((c-(df.mmean-df.groupby('station_id').mmean.transform('mean')))**2).sum()/(c**2).sum(),3))
# GRACE direct
df=df.merge(g[["mascon_id","month","gws_mm","tws_mm"]],left_on=["mascon","month"],right_on=["mascon_id","month"],how="left")
k=df.tws_mm.notna()
print("rows with GRACE match", k.sum(),"/",len(df))
from numpy.linalg import lstsq
for col in ["tws_mm","gws_mm"]:
    kk=df[col].notna(); cc=c[kk]; gg=df.loc[kk,col]-df[kk].groupby("station_id")[col].transform("mean")
    beta=(cc*gg).sum()/(gg*gg).sum(); print(col,"pooled R2 single well vs its mascon GRACE (1 slope):",round(1-((cc-beta*gg)**2).sum()/(cc**2).sum(),3))
    # per-station slope (upper bound)
    r2=[]
    for sid,s in df[kk].groupby("station_id"):
        y=s.dh_m-s.dh_m.mean(); z=s[col]-s[col].mean()
        if len(s)>=10 and z.var()>0: r2.append(np.corrcoef(y,z)[0,1]**2)
    print(col,"per-station corr^2 median",round(np.median(r2),3))

import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
D="/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/data/processed/"
df=pd.read_csv(D+"wells/wells_monthly.csv"); mc=pd.read_csv(D+"grace/mascons_karnataka.csv")
st=pd.read_csv(D+"wells/stations.csv")
def asg(la,lo):
    for _,r in mc.iterrows():
        if r.lat_min<=la<r.lat_max and r.lon_min<=lo<r.lon_max: return int(r.mascon_id)
    return -1
df["mascon"]=[asg(a,b) for a,b in zip(df.lat,df.lon)]
g=pd.read_csv(D+"grace/mascon_series_karnataka.csv").groupby(["mascon_id","month"]).tws_mm.mean().reset_index()
df=df.merge(g,left_on=["mascon","month"],right_on=["mascon_id","month"],how="left")
df["cm"]=df.month.str[5:]
tr=df[df.split=="train"]; te=df[df.split=="test"].copy()
nse=lambda y,p:1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def rep(name,p):
    p=np.asarray(p,float); k=~np.isnan(p)
    t=te[k].assign(p=p[k]); per=t.groupby("station_id").apply(lambda s:nse(s.dh_m.values,s.p.values))
    print(f"{name:55s} rows {k.sum():5d}  pooled NSE {nse(t.dh_m.values,t.p.values):6.3f}  median per-well NSE {per.median():6.3f}")
    return k
rep("zero anomaly (baseline)",np.zeros(len(te)))
rep("train mean",np.full(len(te),tr.dh_m.mean()))
# statewide climatology by calendar month
c1=tr.groupby("cm").dh_m.mean(); rep("statewide calendar-month climatology",te.cm.map(c1))
# statewide month-by-month mean (uses test period months, train wells)
c2=tr.groupby("month").dh_m.mean(); rep("statewide same-month mean of TRAIN wells (data-driven, not forecast)",te.month.map(c2))
# basin same-month
c3=tr.groupby(["basin","month"]).dh_m.mean(); rep("basin same-month mean of TRAIN wells",[c3.get((b,m),np.nan) for b,m in zip(te.basin,te.month)])
# deterministic water balance: dh = beta_m * TWS_anom/ (specific-yield-like constant), beta fitted on train
for scope in ["global","per-mascon"]:
    p=np.full(len(te),np.nan)
    if scope=="global":
        x=tr.tws_mm.dropna(); y=tr.loc[x.index,"dh_m"]; b=(x*y).sum()/(x*x).sum(); p=te.tws_mm*b; print(" beta m/mm",round(b,5),"=> implied Sy~",round(1/(1000*b),3))
    else:
        for m,s in tr.dropna(subset=["tws_mm"]).groupby("mascon"):
            b=(s.tws_mm*s.dh_m).sum()/(s.tws_mm**2).sum(); k=te.mascon==m; p[k.values]=te.tws_mm[k]*b
    rep(f"GRACE TWS x Sy-like scale ({scope})",p)
# water balance + station climatology offset? single deterministic: TWS-scaled + calendar climatology
x=tr.dropna(subset=["tws_mm"]); A=np.c_[x.tws_mm,x.cm.map(c1)]; coef=np.linalg.lstsq(A,x.dh_m,rcond=None)[0]
rep("GRACE TWS + calendar climatology (2 coefs)",np.c_[te.tws_mm,te.cm.map(c1)]@coef)
# groundwater-conservation style: 1D diffusion smoothing of train field? kriging of train anomalies per month with GRACE trend -> IDW failed earlier
# oracle ceilings (uses test labels)
rep("ORACLE own-well seasonal climatology (test labels)",te.groupby(["station_id","cm"]).dh_m.transform("mean"))

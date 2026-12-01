import pandas as pd, numpy as np
D="/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/data/processed/"
df=pd.read_csv(D+"wells/wells_monthly.csv")
print(df.shape, df.station_id.nunique(), df.month.nunique(), df.month.min(), df.month.max())
print("dup station-month:", df.duplicated(["station_id","month"]).sum())
print(df.groupby("split").agg(rows=("dh_m","size"),st=("station_id","nunique")))
c=df.groupby("station_id").size()
print("obs/station quantiles", c.describe(percentiles=[.05,.1,.25,.5,.75,.9]).round(1).to_dict())
for s in ["train","val","test"]:
    cs=df[df.split==s].groupby("station_id").size(); print(s,"median obs/st",cs.median(),"<12:",(cs<12).sum(),"<20:",(cs<20).sum())
m=df.groupby("month").size()
print("months with data:",len(m),"of", len(pd.period_range("2013-01","2022-04",freq="M")))
print("rows per calendar month:", df.assign(mm=df.month.str[5:]).groupby("mm").size().to_dict())
print("rows per year:", df.assign(y=df.month.str[:4]).groupby("y").size().to_dict())
print("months with >=500 rows:", (m>=500).sum(), "; months <50:", (m<50).sum())
print(m.sort_values(ascending=False).head(12).to_dict())
# gaps
df["p"]=pd.PeriodIndex(df.month,freq="M")
g=[]
for sid,s in df.sort_values("p").groupby("station_id"):
    pi=s.p.astype("int64").values
    d=np.diff(pi)
    span=pi[-1]-pi[0]+1
    g.append((sid,len(pi),span,len(pi)/span,d.max() if len(d) else 0, np.median(d) if len(d) else 0))
g=pd.DataFrame(g,columns=["sid","n","span","fill","maxgap","medgap"])
print("fill fraction quantiles",g.fill.describe().round(3).to_dict())
print("median gap months quantiles",g.medgap.describe().round(2).to_dict())
print("max gap >=12mo stations:",(g.maxgap>=12).sum(), ">=24:",(g.maxgap>=24).sum())
print("all monthly-consecutive pairs fraction:", 
  np.mean(np.concatenate([np.diff(s.p.astype('int64').values) for _,s in df.sort_values('p').groupby('station_id')])==1))
# n column
print("n col:",df.n.value_counts().head().to_dict())
print("dh_m stats", df.dh_m.describe(percentiles=[.001,.01,.99,.999]).round(2).to_dict())
print("dtw stats", df.dtw_mbgl.describe(percentiles=[.001,.01,.99,.999]).round(2).to_dict())
print("dtw<0:",(df.dtw_mbgl<0).sum(),"dtw==0:",(df.dtw_mbgl==0).sum(), "dtw>100:",(df.dtw_mbgl>100).sum())
# outliers: robust z within station
med=df.groupby("station_id").dh_m.transform("median")
mad=df.groupby("station_id").dh_m.transform(lambda x:(x-x.median()).abs().median())*1.4826
rz=(df.dh_m-med)/mad.replace(0,np.nan)
for k in [5,10]:
    print(f"|robust z|>{k}:",(rz.abs()>k).sum(), "stations:",df[rz.abs()>k].station_id.nunique(), "by split", df[rz.abs()>k].split.value_counts().to_dict())
print("abs dh>20:",(df.dh_m.abs()>20).sum(), " >50:",(df.dh_m.abs()>50).sum())
# jumps month-to-month
df=df.sort_values(["station_id","p"])
df["jump"]=df.groupby("station_id").dh_m.diff().abs()
df["gap"]=df.groupby("station_id").p.diff().apply(lambda x: x.n if pd.notna(x) else np.nan)
j=df[df.gap==1].jump
print("consecutive-month |jump| quantiles", j.describe(percentiles=[.5,.9,.99,.999]).round(2).to_dict(), "n>20m:",(j>20).sum())
st=df.groupby("station_id").dh_m.std()
print("per-station std quantiles", st.describe(percentiles=[.1,.5,.9,.99]).round(2).to_dict())
print("constant stations (std<0.01):",(st<0.01).sum())
print("seasonal calendar coverage per station: median distinct cal months", df.assign(mm=df.month.str[5:]).groupby("station_id").mm.nunique().median())
g.to_csv("gaps.csv",index=False)

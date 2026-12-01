import pandas as pd, numpy as np
from scipy.optimize import curve_fit
r=pd.read_csv("learning_curve.csv"); s=r[r.model.str.startswith("GBM")].groupby("n_st").nse_pooled.mean()
f=lambda n,a,b,c: a-b*n**(-c)
p,_=curve_fit(f,s.index.values,s.values,p0=[0.25,5,0.8],maxfev=20000)
print("fit a,b,c",p.round(3)," pred @2068:",round(f(2068,*p),3)," @5000:",round(f(5000,*p),3), " asymptote:",round(p[0],3))
exec(open("a4.py").read().split("trs=")[0])
tr=df[df.split=="train"]; pr=gbm(tr,0); e=(te.dh_m-pr)**2
o=np.sort(e.values)[::-1]; n=len(o)
for q in [0.011,0.05]: print(f"top {q*100:.1f}% test rows share of SSE:",round(o[:int(q*n)].sum()/o.sum(),3))
med=te.groupby("station_id").dh_m.transform("median"); mad=te.groupby("station_id").dh_m.transform(lambda x:(x-x.median()).abs().median())*1.4826
fl=((te.dh_m-med)/mad).abs()>5
print("test rows |robust z|>5:",fl.sum(),"share of SSE:",round(e[fl].sum()/e.sum(),3)," NSE pooled without them:",round(nse(te.dh_m[~fl].values,pr[~fl.values]),3))
# ceiling: basin-month mean computed ON test stations themselves (oracle, uses test labels)
bm=te.groupby(["basin","month"]).dh_m.transform("mean"); print("oracle basin-month mean of test wells pooled NSE:",round(nse(te.dh_m.values,bm.values),3))
cl=te.groupby(["station_id",te.month.str[5:]]).dh_m.transform("mean"); print("oracle own-station seasonal climatology pooled NSE:",round(nse(te.dh_m.values,cl.values),3))

"""Builds per-well-month climate features from CHIRPS (rain) and NASA POWER (soil wetness, temperature, ET, humidity).
Reads backend/data read-only; writes nothing there. Importable: build() -> DataFrame (one row per well reading)."""
import json, numpy as np, pandas as pd, xarray as xr
R="/Users/raghottamgirishnadgoudar/RVCE/AA EL/"
X=R+"data_external/"
PARS=["GWETROOT","GWETTOP","T2M","EVLAND","RH2M"]
months=pd.period_range("2011-01","2022-04",freq="M")

def load_chirps():
    p=xr.open_dataset(X+"chirps_dl/chirps_karnataka_monthly.nc").precip
    return p, p.latitude.values, p.longitude.values

def load_power():
    out={}
    for par in PARS:
        f=json.load(open(X+f"power/power_{par}.json"))["features"]
        lon=np.array([x["geometry"]["coordinates"][0] for x in f]); lat=np.array([x["geometry"]["coordinates"][1] for x in f])
        keys=[k for k in f[0]["properties"]["parameter"][par] if not k.endswith("13")]
        v=np.array([[x["properties"]["parameter"][par][k] for k in keys] for x in f],float); v[v==-999]=np.nan
        idx=pd.PeriodIndex([f"{k[:4]}-{k[4:]}" for k in keys],freq="M")
        out[par]=(lon,lat,pd.DataFrame(v.T,index=idx))
    return out

def nearest_valid(lat,lon,glat,glon,valid):  # valid: boolean 2D (lat,lon) or 1D
    d=(glat-lat)**2+((glon-lon)*np.cos(np.radians(lat)))**2
    d=np.where(valid,d,np.inf); return int(np.argmin(d))

def build():
    w=pd.read_csv(R+"backend/data/processed/wells/wells_monthly.csv")
    st=w.drop_duplicates("station_id")[["station_id","lat","lon"]].reset_index(drop=True)
    p,glat,glon=load_chirps()
    pv=p.sel(time=slice("2011-01-01","2022-04-01")).values  # (t,lat,lon)
    ok=~np.isnan(pv).any(axis=0)
    ser={}
    for _,r in st.iterrows():
        i=np.argmin(np.abs(glat-r.lat)); j=np.argmin(np.abs(glon-r.lon))
        if not ok[i,j]:
            d=(glat[:,None]-r.lat)**2+((glon[None,:]-r.lon)*np.cos(np.radians(r.lat)))**2; d=np.where(ok,d,np.inf); i,j=np.unravel_index(np.argmin(d),d.shape)
        ser[r.station_id]=pd.Series(pv[:,i,j],index=months)
    rain=pd.DataFrame(ser)  # months x stations
    P=load_power(); psr={}
    for par,(lon,lat,df) in P.items():
        valid=~df.isna().any(axis=0).values
        cols={}
        for _,r in st.iterrows():
            k=nearest_valid(r.lat,r.lon,lat,lon,valid); cols[r.station_id]=df.iloc[:,k].reindex(months)
        psr[par]=pd.DataFrame(cols)
    # features per station-month
    feats={}
    def add(name,df): feats[name]=df
    cm=np.array([m.month for m in months])
    clim=rain.loc["2011-01":"2019-12"].groupby(rain.loc["2011-01":"2019-12"].index.month).mean()
    add("rain",rain)
    for l in (1,2,3): add(f"rain_l{l}",rain.shift(l))
    for k in (3,6,12): add(f"rain_s{k}",rain.rolling(k).sum())
    anom=rain-clim.reindex(cm).values; add("rain_anom",anom)
    for k in (3,6,12): add(f"rain_anom_s{k}",anom.rolling(k).sum())
    # last completed monsoon (Jun-Sep) total at each month
    mons=rain.copy(); mons[~np.isin(cm,[6,7,8,9])]=0
    yr=np.array([m.year for m in months]); tot=mons.groupby(yr).sum()
    lastm=pd.DataFrame(index=months,columns=rain.columns,dtype=float)
    for i,m in enumerate(months):
        y=m.year if m.month>=10 else m.year-1
        lastm.iloc[i]=tot.loc[y].values if y in tot.index else np.nan
    add("rain_lastmonsoon",lastm)
    add("rain_lastmonsoon_anom",lastm-tot.loc[2011:2019].mean())
    for par,df in psr.items():
        add(par,df); add(par+"_l1",df.shift(1)); add(par+"_l3",df.shift(3)); add(par+"_r3",df.rolling(3).mean()); add(par+"_r6",df.rolling(6).mean())
    # static per-station climate (2011-2019 only)
    static=pd.DataFrame({"clim_rain_mean":rain.loc["2011-01":"2019-12"].mean()*12/ 1.0})
    # assemble long
    rows=w[["station_id","month"]].copy(); rows["p"]=pd.PeriodIndex(rows.month,freq="M")
    out=rows[["station_id","month"]].copy()
    for name,df in feats.items():
        s=df.stack(); s.index.names=["p","station_id"]; s=s.rename(name).reset_index()
        m=rows.merge(s,on=["p","station_id"],how="left"); out[name]=m[name].values
    out=out.merge(static.reset_index().rename(columns={"index":"station_id"}),on="station_id",how="left")
    return out

if __name__=="__main__":
    o=build(); print(o.shape); print(o.isna().mean().sort_values(ascending=False).head(10)); print(o.describe().T[["mean","min","max"]].round(2).to_string())
    o.to_parquet(R+"climate_test/climate_features.parquet") if False else o.to_csv(R+"climate_test/climate_features.csv.gz",index=False)

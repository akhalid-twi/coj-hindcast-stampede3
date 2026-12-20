"""Dashboard data for the COJ hindcast validation page: metrics.json (one row per gauge and event), gauges.json,
hourly.json (paired observed/modeled hourly WSE, ft NAVD88, after spin-up). Rerun after validate_coj_hindcast.py.
    python -I prep_dashboard.py <validation out dir> <dashboard data dir>"""
import json, os, sys
import numpy as np, pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(SRC, "gauge_event_metrics.csv"))
G = pd.read_csv(os.path.join(SRC, "gauges.csv"), dtype={"site": str})
P = pd.read_csv(os.path.join(SRC, "paired_hourly.csv"), parse_dates=["time"])

def clean(df):
    rows = []
    for r in df.to_dict("records"):
        o = {}
        for k, v in r.items():
            if isinstance(v, float):
                o[k] = None if not np.isfinite(v) else round(v, 3)
            elif isinstance(v, pd.Timestamp):
                o[k] = v.strftime("%Y-%m-%dT%H:%MZ")
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                o[k] = None
            else:
                o[k] = v
        rows.append(o)
    return rows

M["event"] = M.event.astype(str)
M["storm"] = M.event.str.replace("^20\\d\\d-", "", regex=True)
M["kind"] = np.where(M.event.str.match(r"^\d{4}-\d{2}-\d{2}$"), "Non-tropical", "Tropical")
M["peak_err_abs"] = M.peak_err.abs()
mcols = ["event", "kind", "gauge", "agency", "name", "source", "lon", "lat", "status", "datum", "offset_ft", "n_h", "obs_peak",
         "mod_peak", "peak_err", "peak_err_abs", "peak_lag_h", "obs_peak_time", "mod_peak_time", "bias", "mae", "rmse", "nse", "r",
         "wet_frac", "obs_source"]
for c in mcols:
    if c not in M: M[c] = None
meta = [{"label": "Script", "value": "validate_coj_hindcast.py (Z:/Projects/COJ/05_Codes/hindcast_validation)"},
        {"label": "Pairing", "value": "hourly means, first 48 h of each run dropped as spin-up, at least 48 paired hours, model cell wet 90 % of the time"},
        {"label": "Datum", "value": "ft NAVD88. NOAA: CO-OPS hourly_height on NAVD. USGS river sites: gage height + site datum (NGVD29 converted with VDatum). USGS tidal sites publish no gage datum: compared after removing the mean model-observed offset, which is reported as offset_ft"}]
json.dump({"rows": clean(M[mcols]), "meta": meta}, open(os.path.join(OUT, "metrics.json"), "w"))
json.dump({"rows": clean(G[["gauge", "agency", "site", "name", "source", "lon", "lat", "cell", "cell_zmin_ft", "cell_dist_ft"]]),
           "meta": [{"label": "Source", "value": "17 reference points in the HEC-RAS plan HDF plus NOAA CO-OPS and USGS stage sites inside the 2D perimeter"}]},
          open(os.path.join(OUT, "gauges.json"), "w"))
P = P[P.gauge.isin(M[M.status == "ok"].gauge) & P.event.astype(str).isin(M.event)]
P["t"] = P.time.dt.strftime("%Y-%m-%dT%H:%MZ")
P = P.rename(columns={"o": "obs", "m": "mod"})[["event", "gauge", "t", "obs", "mod"]]
P["obs"], P["mod"] = P.obs.round(2), P["mod"].round(2)
P["event"] = P.event.astype(str)
json.dump({"rows": P.to_dict("records"), "meta": [{"label": "Note", "value": "obs is observed WSE (ft NAVD88; for gauges on an unknown datum, shifted by offset_ft); mod is the model cell WSE"}]},
          open(os.path.join(OUT, "hourly.json"), "w"))
print(len(M), "metric rows;", (M.status == "ok").sum(), "ok;", len(P), "hourly pairs;", M.event.nunique(), "events")
for f in os.listdir(OUT): print(f, os.path.getsize(os.path.join(OUT, f)) // 1024, "KB")

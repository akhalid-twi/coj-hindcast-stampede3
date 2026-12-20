"""Build the COJ hindcast inputs for TACC Stampede3 (kept separate from the LWI runs), one row per run window.

Events (forcing from Z:/Projects/LWI/05_Codes/COJ_setup_ras_hindcast.py):
  Storm_2020-Spring  92 days, split into three overlapping windows (7-day overlap = spin-up of the next) so each run
                     fits the 48 h limit (COJ ~0.5-0.7 h per simulated day)
  Storm_2017-Irma, Storm_2022-Ian, Storm_2022-Nicole   one window each (16-17 days, spin-up included)

Writes to Z:/Projects/COJ/04_Data/HECRAS-Preprocessor/stampede3/ (existing files are kept; delete one to rebuild it):
  AORC/<run>.nc               lat/lon, APCP_surface (mm), u10/v10 (m/s): the pipeline reprojects and converts units itself
  Stage/ADCIRC_<run>_DS.json  CORA bias-corrected stage, ft NAVD88 (subset of the event file)
  Flow/<run>.json             observed USGS discharge, 100% (COJ does not scale river flow), no constant fill
  USGS_Flow/<event>_hourly.csv, <event>_flow_report.csv, _usgs_raw_<event>.pkl
  hindcast_coj_stampede3.csv  run plan with Stampede3 paths, all events
"""
import os, json, time, requests, numpy as np, pandas as pd, xarray as xr

PRE = r"Z:/Projects/COJ/04_Data/HECRAS-Preprocessor"; OUT = PRE + "/stampede3"
for d in ("AORC", "Stage", "Flow", "USGS_Flow"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
EVENTS = {
    # Storm_2020-Spring removed 2026-12-13 (not on the COJ event list; user). Its 3-window inputs are in stampede3/_old_spring_3windows.
    "Storm_2017-Irma":   {"": ("2017-09-01 00:00", "2017-09-18 00:00")},
    "Storm_2022-Ian":    {"": ("2022-09-20 00:00", "2022-10-07 00:00")},
    "Storm_2022-Nicole": {"": ("2022-11-01 00:00", "2022-11-17 00:00")},
    # coj_requested_runs_v1.csv dates within CORA: listed date - 9 d to + 7 d
    "Storm_2001-09-14":  {"": ("2001-09-05 00:00", "2001-09-21 00:00")},
    "Storm_2004-09-23":  {"": ("2004-09-14 00:00", "2004-09-30 00:00")},
    "Storm_2007-06-01":  {"": ("2007-05-23 00:00", "2007-06-08 00:00")},
    "Storm_2009-05-20":  {"": ("2009-05-11 00:00", "2009-05-27 00:00")},
    "Storm_2012-06-24":  {"": ("2012-06-15 00:00", "2012-07-01 00:00")},
    "Storm_2014-11-25":  {"": ("2014-11-16 00:00", "2014-12-02 00:00")},
    "Storm_2016-10-05":  {"": ("2016-09-26 00:00", "2016-10-12 00:00")},
    "Storm_2019-09-03":  {"": ("2019-08-25 00:00", "2019-09-10 00:00")},
    "Storm_2020-09-19":  {"": ("2020-09-10 00:00", "2020-09-26 00:00")},
    "Storm_2021-11-05":  {"": ("2021-10-27 00:00", "2021-11-12 00:00")},
    # user additions 2026-12-13 (impact date - 9 d to + 7 d)
    "Storm_2004-Frances": {"": ("2004-08-27 00:00", "2004-09-12 00:00")},
    "Storm_2005-Tammy":   {"": ("2005-09-26 00:00", "2005-10-12 00:00")},
    "Storm_2008-Fay":     {"": ("2008-08-11 00:00", "2008-08-27 00:00")},
}
TIDAL = {"02244440", "02236125", "02245260"}            # Dunns Creek, St. Johns at Astor, Deep Creek: tidal reverse flow -> 25 h net flow
GAGES = ["02246000", "02245500", "02245260", "02244440", "02236125"]
SM = 3                                                  # soil moisture / infiltration Chi3
# gages with record gaps: daily log-log fit on a neighbor (2005-2024 dv, fitted 2026-12-09). Used only for hours the gage
# itself does not cover. Deep Creek has no discharge from mid-July to November 2022 (Ian, Nicole):
#   Q_deep = 0.680 * Q_SForkBlackCreek^0.86   (R2 0.42 in log space, median abs error 12.7 cfs; Deep Creek median 20 cfs)
SUBSTITUTE = {"02245260": ("02245500", 0.680, 0.86)}
# outages with no iv, dv or neighbor fit: last value held (decided 2026-12-09). Dunns Creek stops 2004-09-24 05:00 (Jeanne);
# it is a slow Crescent Lake outflow, so holding the last 25 h net flow is acceptable; the Jeanne response is not represented.
HOLD = {("Storm_2004-09-23", "02244440")}

# Stampede3 layout: COJ only, nothing under LWI
WORK = "/work2/12010/akhalid_twi/stampede3/COJ/coj-ras2d-production"
SCR = "/scratch/12010/akhalid_twi/COJ/02_simulations"
FORC = f"{WORK}/01_inputs/forcing/hindcast"


def usgs_kind(kind, site, t0, t1):
    """One USGS discharge service (iv or dv) -> series in cfs, UTC naive (empty if the gage has no data).
    A failed request (throttling, 5xx, non-JSON) is retried with backoff and never read as 'no data'."""
    base = f"https://waterservices.usgs.gov/nwis/{kind}/"
    for wait in (5, 20, 60, 120, 0):
        try:
            q = requests.get(base, params={"format": "json", "sites": site, "parameterCd": "00060",
                                           "startDT": t0.strftime("%Y-%m-%d"), "endDT": t1.strftime("%Y-%m-%d")}, timeout=90)
            if q.status_code == 404:                                   # USGS answers 404 when the gage has no data in the period
                return pd.Series(dtype=float)
            q.raise_for_status()
            ts = q.json()["value"]["timeSeries"]
            if not ts or not ts[0]["values"][0]["value"]:
                return pd.Series(dtype=float)
            v = ts[0]["values"][0]["value"]
            s = pd.Series([float(x["value"]) for x in v], index=pd.to_datetime([x["dateTime"] for x in v], utc=True)).tz_localize(None)
            return s[~s.index.duplicated()].sort_index()
        except Exception as e:
            if not wait:
                raise SystemExit(f"USGS {kind} {site} {t0:%Y-%m-%d}: request failed after retries ({e})")
            print(f"  {site} {kind} retry in {wait} s: {e}"); time.sleep(wait)


def usgs(site, t0, t1):
    """USGS discharge: instantaneous values (iv) and daily values (dv). Returns (kind, iv series, dv series)."""
    iv = usgs_kind("iv", site, t0, t1); dv = usgs_kind("dv", site, t0, t1)
    return ("iv" if len(iv) else "dv" if len(dv) else "none"), iv, dv


def flow_table(event, t0, t1):
    pk = f"{OUT}/USGS_Flow/_usgs_raw_{event}.pkl"
    if event == "Storm_2020-Spring" and os.path.exists(f"{OUT}/USGS_Flow/_usgs_raw_2020spring.pkl"):
        pk = f"{OUT}/USGS_Flow/_usgs_raw_2020spring.pkl"
    if os.path.exists(pk):
        raw = pd.read_pickle(pk)
    else:
        raw = {g: usgs(g, t0 - pd.Timedelta(days=2), t1 + pd.Timedelta(days=2)) for g in GAGES}
        pd.to_pickle(raw, pk)
    idx = pd.date_range(t0 - pd.Timedelta(days=1), t1 + pd.Timedelta(days=1), freq="1h"); F = pd.DataFrame(index=idx); report = []
    order = [g for g in GAGES if g not in SUBSTITUTE] + [g for g in GAGES if g in SUBSTITUTE]   # neighbors first
    for g in order:
        r = raw[g]
        if len(r) == 2:                                                # older cache: (kind, series)
            kind, s = r; iv, dv = (s, pd.Series(dtype=float)) if kind == "iv" else (pd.Series(dtype=float), s)
        else:
            kind, iv, dv = r
        iv = iv[iv > -900] if len(iv) else iv                          # drop USGS sentinels only; keep reverse flow for the filter
        dv = dv[dv > -900] if len(dv) else dv
        h = iv.resample("1h").mean().reindex(idx) if len(iv) else pd.Series(np.nan, index=idx)
        gap = int(h.isna().sum()); h = h.interpolate(limit=72, limit_direction="both")
        n_dv = 0
        if h.isna().any() and len(dv):                                 # iv gaps longer than 72 h: daily mean held over the day
            d = dv.resample("1h").ffill().reindex(idx, method="ffill", limit=23)
            n_dv = int((h.isna() & d.notna()).sum()); h = h.fillna(d)
        s = iv if len(iv) else dv; kind = "iv+dv" if (len(iv) and n_dv) else ("dv" if not len(iv) and len(dv) else kind)
        if g in TIDAL: h = h.rolling(25, center=True, min_periods=13).mean()
        h = h.clip(lower=0)
        subst = 0
        if h.isna().any() and g in SUBSTITUTE:
            nb, a, b = SUBSTITUTE[g]
            est = a * F[nb].clip(lower=0) ** b
            subst = int(h.isna().sum()); h = h.fillna(est)
        held = 0
        if h.isna().any() and (event, g) in HOLD:                      # user-approved: hold the last (net) value across the outage
            held = int(h.isna().sum()); h = h.ffill().bfill()
        left = int(h.isna().sum())
        if left:
            raise SystemExit(f"{event} {g}: {left} hours still missing after 72 h interpolation; check the record (no constant fill)")
        F[g] = h; report.append(dict(gage=g, source=kind if not subst else (f"{kind}+fit" if len(s) else f"fit from {SUBSTITUTE[g][0]}"),
                                     missing_hours_filled=gap - subst - n_dv - held, hours_from_dv=n_dv, hours_from_fit=subst,
                                     hours_held=held, tidal_filter=g in TIDAL,
                                     mean_cfs=round(h.mean(), 1), max_cfs=round(h.max(), 1)))
    F = F[GAGES]
    F.to_csv(f"{OUT}/USGS_Flow/{event}_hourly.csv"); pd.DataFrame(report).to_csv(f"{OUT}/USGS_Flow/{event}_flow_report.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))
    return F


rows = []
for event, wins in EVENTS.items():
    t_all0 = min(pd.Timestamp(a) for a, _ in wins.values()); t_all1 = max(pd.Timestamp(b) for _, b in wins.values())
    stage_p = f"{PRE}/RAS_JSON/Stage/ADCIRC_{event}_DS.json"; raw_p = f"{PRE}/AORC/_raw_{event}.nc"
    if not (os.path.exists(stage_p) and os.path.exists(raw_p)):
        print(f"{event}: forcing not built yet (need {os.path.basename(stage_p)} and {os.path.basename(raw_p)}), skipped"); continue
    print(f"===== {event}")
    F = flow_table(event, t_all0, t_all1)
    stage_all = json.load(open(stage_p))
    assert stage_all["boundaries"][0].get("units") in ("feet", "ft"), f"{event}: stage units {stage_all['boundaries'][0].get('units')}"
    ds = xr.open_dataset(raw_p, chunks={"time": 24})
    for w, (a, b) in wins.items():
        t0, t1 = pd.Timestamp(a), pd.Timestamp(b); name = f"{event}_{w}" if w else event
        fp, sp, ap = f"{OUT}/Flow/{name}.json", f"{OUT}/Stage/ADCIRC_{name}_DS.json", f"{OUT}/AORC/{name}.nc"
        if not os.path.exists(fp):
            sub = F.loc[t0:t1]
            js = {"boundaries": [{"data": [{"datetime": t.strftime("%Y-%m-%d %H:%M"), "value": round(float(v), 2)} for t, v in sub[g].items()],
                                  "name": f"USGS_{g}_US", "type": "flow", "units": "cfs"} for g in GAGES]}
            json.dump(js, open(fp, "w"), indent=1)
        if not os.path.exists(sp):
            st = {"boundaries": []}
            for bnd in stage_all["boundaries"]:
                d = [r for r in bnd["data"] if t0 <= pd.Timestamp(r["datetime"]) <= t1]
                st["boundaries"].append({**{k: v for k, v in bnd.items() if k != "data"}, "data": d})
            json.dump(st, open(sp, "w"))
        if not os.path.exists(ap):
            x = ds[["APCP_surface", "UGRD_10maboveground", "VGRD_10maboveground"]].sel(time=slice(t0, t1)).rename(
                {"UGRD_10maboveground": "u10", "VGRD_10maboveground": "v10", "latitude": "lat", "longitude": "lon"}).astype("float32")
            x["APCP_surface"].attrs = {"units": "mm"}; x["u10"].attrs = {"units": "m/s"}; x["v10"].attrs = {"units": "m/s"}
            x = x.rio.write_crs("EPSG:4326") if hasattr(x, "rio") else x
            x.attrs = {"units_note": "mm and m/s; ras-configure converts to in and ft/s on the cluster", "source": "AORC v1.1 1 km, COJ hindcast"}
            x.to_netcdf(ap, encoding={v: {"zlib": True, "complevel": 4} for v in ("APCP_surface", "u10", "v10")})
        # check what was written
        x = xr.open_dataset(ap); st = json.load(open(sp)); fl = json.load(open(fp))
        nst = len(st["boundaries"][0]["data"]); nfl = len(fl["boundaries"][0]["data"]); na = x.sizes["time"]
        rain = float(x.APCP_surface.max()); wind = float(np.hypot(x.u10, x.v10).max()); x.close()
        sv = np.array([r["value"] for r in st["boundaries"][0]["data"]], float)
        print(f"  {name}: {t0:%Y-%m-%d} to {t1:%Y-%m-%d} | AORC {na} h, rain max {rain:.1f} mm/h, wind max {wind:.1f} m/s | "
              f"stage {nst} h, {sv.shape[1] if sv.ndim > 1 else 1} points, {np.nanmin(sv):.2f} to {np.nanmax(sv):.2f} ft | flow {nfl} h")
        short_id = f"Hindcast_{name}_SM{SM}_BF1_Base"
        rows.append({"short_id": short_id, "project": "COJ-Hindcast-Wind-Surge-Rain", "title": f"hindcast_{name}", "model": "COJCOMPOUNDCOMPUTET",
                     "geometry": 1, "plan": 1, "directory": f"{SCR}/scenarios/hindcast/{short_id}", "start": t0, "end": t1,
                     "precipitation": f"{FORC}/AORC/{name}.nc", "wind": f"{FORC}/AORC/{name}.nc",
                     "boundaries": [f"{FORC}/Stage/ADCIRC_{name}_DS.json", f"{FORC}/Flow/{name}.json"],
                     "boundary_extension_method": "persist", "precipitation_reference_time": None, "wind_reference_time": None,
                     "reference_point_file": None, "reference_points_epsg": 0, "initial_water_surface_elevation": None, "warm_up_time": None,
                     "warm_up_steps": 360, "timestep": None, "restart_filename": None, "write_restart_file": False, "debugging": True})
    ds.close()
csv = pd.DataFrame(rows); csv.index = csv.short_id.values; csv.to_csv(f"{OUT}/hindcast_coj_stampede3.csv")
print(f"wrote {OUT}/hindcast_coj_stampede3.csv: {len(csv)} runs")

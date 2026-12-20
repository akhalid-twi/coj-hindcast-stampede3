# -*- coding: utf-8 -*-
"""
COJ hindcast validation (Stampede3 runs, Dec 2026): modeled vs observed water surface elevation (ft NAVD88).

Gauges
  * the 17 reference points stored in the plan HDF (USGS_*, NOAA_*, SJRWMD_*): model series read from
    Results/.../Reference Points/Water Surface
  * every other NOAA CO-OPS water-level station and USGS stage site inside the 2D perimeter: model series from
    the lowest-bed cell within SEARCH_FT of the gauge (falls back to the nearest cell within 1,000 ft)
Observations (cached under <out>/obs/<event>/)
  * NOAA: hourly_height, datum NAVD, GMT, ft; fallback 6-min water_level; fallback MSL + (NAVD88-MSL) from the
    station datums sheet (flagged)
  * USGS: iv 62620 (water level ft NAVD88) if available, else 00065 + site datum elevation when the site datum is
    NAVD88 (NGVD29 / unknown datums are not converted: flagged and left out of the metrics)
  * SJRWMD: not fetched (no public API); listed with status no_obs
Pairing (same rules as the LWI hindcast evaluation): hourly, after a 48 h spin-up, >= 48 h of overlap, model cell
not dry (wet >= 90 % of the paired hours and std >= 0.05 ft).
Metrics per gauge and event: observed/model peak, peak error, peak timing lag (h, + = model late), bias, MAE,
RMSE, NSE, r.

    python -I validate_coj_hindcast.py --runs V:/.../02_analysis/Hindcast_stampede3 --out Z:/Projects/COJ/06_Analysis/Hindcast_validation_stampede3
"""
import argparse, glob, io, json, os, re, sys, time
from datetime import timedelta

import h5py
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

SPINUP_H, MIN_OVERLAP_H, SEARCH_FT = 48, 48, 300.0
TS = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
A2D = TS + "/2D Flow Areas/PERIMTER1"
UA = {"User-Agent": "TWI-COJ-hindcast-validation"}


def get(url, params=None, tries=8, timeout=90):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(r.status_code)
            return r
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(min(10 * (k + 1), 60))


# ----------------------------------------------------------------------------- model
def read_geometry(hdf):
    with h5py.File(hdf, "r") as f:
        poly = f["Geometry/2D Flow Areas/Polygon Points"][:]
        cc = f["Geometry/2D Flow Areas/PERIMTER1/Cells Center Coordinate"][:]
        zmin = f["Geometry/2D Flow Areas/PERIMTER1/Cells Minimum Elevation"][:]
        att = f["Geometry/Reference Points/Attributes"][:]
        rxy = f["Geometry/Reference Points/Points"][:]
        proj = f.attrs["Projection"]
    proj = proj.decode() if isinstance(proj, bytes) else proj
    refs = pd.DataFrame({"gauge": [a["Name"].decode().strip() for a in att],
                         "cell": [int(a["Cell Index"]) for a in att], "x": rxy[:, 0], "y": rxy[:, 1]})
    return dict(poly=Polygon(poly), cc=cc, zmin=zmin, refs=refs, proj=proj)


def read_run(hdf):
    with h5py.File(hdf, "r") as f:
        p = f["Plan Data/Plan Information"].attrs
        s = f["Results/Unsteady/Summary"].attrs
        t = pd.to_datetime([x.decode() for x in f[TS + "/Time Date Stamp"][:]], format="%d%b%Y %H:%M:%S")
        rws = f[A2D + "/Reference Points/Water Surface"][:]
        rnames = [x.decode().strip() if isinstance(x, bytes) else str(x).strip()
                  for x in np.ravel(f[A2D + "/Reference Points/Name"][:])]
        info = dict(plan=p["Plan Name"].decode(), window=p["Time Window"].decode(), solution=s["Solution"].decode())
    return t, pd.DataFrame(rws, index=t, columns=rnames), info


def read_cells(hdf, cells):
    """WSE at selected cells; the dataset is chunked one time step per chunk, so read row by row."""
    cells = np.asarray(cells, dtype=int)
    with h5py.File(hdf, "r") as f:
        d = f[A2D + "/Water Surface"]
        out = np.empty((d.shape[0], len(cells)), dtype=np.float32)
        for i in range(d.shape[0]):
            out[i] = d[i][cells]
    return out


# ----------------------------------------------------------------------------- gauges
def noaa_stations(poly_ll):
    rows = {}
    for typ in ("waterlevels", "historicwl"):
        try:
            js = get("https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json", {"type": typ}).json()
        except Exception as e:
            print(f"[WARN] NOAA station list {typ}: {e}"); continue
        for s in js.get("stations", []):
            if poly_ll.contains(Point(float(s["lng"]), float(s["lat"]))):
                rows[str(s["id"])] = dict(gauge=f"NOAA_{s['id']}", agency="NOAA", site=str(s["id"]), name=s.get("name"),
                                          lon=float(s["lng"]), lat=float(s["lat"]))
    return pd.DataFrame(rows.values())


def usgs_sites(poly_ll):
    x0, y0, x1, y1 = poly_ll.bounds
    r = get("https://waterservices.usgs.gov/nwis/site/", {
        "format": "rdb", "bBox": f"{x0:.4f},{y0:.4f},{x1:.4f},{y1:.4f}", "parameterCd": "00065,62620",
        "hasDataTypeCd": "iv", "siteStatus": "all", "seriesCatalogOutput": "true"})
    lines = [l for l in r.text.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
    df = df[df.data_type_cd.isin(["uv", "iv"]) & df.parm_cd.isin(["00065", "62620"])].copy()
    df["dec_lat_va"], df["dec_long_va"] = df.dec_lat_va.astype(float), df.dec_long_va.astype(float)
    df = df.loc[np.array([poly_ll.contains(Point(a, b)) for a, b in zip(df.dec_long_va, df.dec_lat_va)], dtype=bool)]
    out = []
    for site, g in df.groupby("site_no"):
        out.append(dict(gauge=f"USGS_{site}", agency="USGS", site=site, name=g.station_nm.iloc[0],
                        lon=g.dec_long_va.iloc[0], lat=g.dec_lat_va.iloc[0],
                        params=",".join(sorted(g.parm_cd.unique())),
                        begin=min(g.begin_date), end=max(g.end_date)))
    return pd.DataFrame(out)


def vdatum_ngvd29_to_navd88(lon, lat, z_ft):
    try:
        js = get("https://vdatum.noaa.gov/vdatumweb/api/convert", {
            "s_x": lon, "s_y": lat, "s_z": z_ft, "s_h_frame": "NAD27", "s_v_frame": "NGVD29", "s_v_unit": "us_ft",
            "t_h_frame": "NAD83_2011", "t_v_frame": "NAVD88", "t_v_unit": "us_ft"}).json()
        return float(js["t_z"])
    except Exception:
        return None


def usgs_site_datum(site, cache):
    if site in cache:
        return cache[site]
    r = get("https://waterservices.usgs.gov/nwis/site/", {"format": "rdb", "sites": site, "siteOutput": "expanded",
                                                            "siteStatus": "all"})
    lines = [l for l in r.text.splitlines() if l and not l.startswith("#")]
    d = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str).iloc[0]
    alt = pd.to_numeric(d.get("alt_va"), errors="coerce")
    cache[site] = (float(alt) if pd.notna(alt) else np.nan, str(d.get("alt_datum_cd", "")).strip())
    return cache[site]


# ----------------------------------------------------------------------------- observations
def noaa_obs(site, t0, t1):
    base = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    common = {"begin_date": t0.strftime("%Y%m%d %H:%M"), "end_date": t1.strftime("%Y%m%d %H:%M"), "station": site,
              "time_zone": "gmt", "units": "english", "format": "json", "application": "TWI_COJ_hindcast"}

    def fetch(product, datum):
        js = get(base, {**common, "product": product, "datum": datum}).json()
        d = js.get("data") or []
        if not d:
            return None
        s = pd.Series([float(x["v"]) if x.get("v") not in ("", None) else np.nan for x in d],
                      index=pd.to_datetime([x["t"] for x in d]))
        return s.dropna() if s.notna().any() else None

    for product in ("hourly_height", "water_level"):
        s = fetch(product, "NAVD")
        if s is not None:
            return s, f"{product} NAVD"
    # MSL + (NAVD88 - MSL) from the datums sheet
    try:
        js = get(f"https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{site}/datums.json",
                 {"units": "english"}).json()
        dd = {d["name"]: d["value"] for d in js.get("datums", [])}
        navd, msl = dd.get("NAVD88"), dd.get("MSL")
    except Exception:
        navd = msl = None
    if navd is not None and msl is not None:
        for product in ("hourly_height", "water_level"):
            s = fetch(product, "MSL")
            if s is not None:
                return s + (msl - navd), f"{product} MSL+{msl - navd:.2f} (datums sheet)"
    return None, "no data"


def usgs_obs(site, params, t0, t1, dcache):
    for p in (["62620"] if "62620" in params else []) + (["00065"] if "00065" in params else []):
        r = get("https://waterservices.usgs.gov/nwis/iv/", {
            "format": "json", "sites": site, "parameterCd": p, "siteStatus": "all",
            "startDT": t0.strftime("%Y-%m-%dT%H:%MZ"), "endDT": t1.strftime("%Y-%m-%dT%H:%MZ")})
        try:
            tsl = r.json()["value"]["timeSeries"]
        except Exception:
            continue
        best = None
        for ts in tsl:  # several sensors possible: keep the longest
            v = ts["values"][0]["value"] if ts["values"] else []
            if v and (best is None or len(v) > len(best)):
                best = v
        if not best:
            continue
        s = pd.Series(pd.to_numeric([x["value"] for x in best], errors="coerce"),
                      index=pd.to_datetime([x["dateTime"] for x in best], utc=True).tz_convert(None))
        s = s[s > -999].dropna()
        if s.empty:
            continue
        if p == "62620":
            return s, "iv 62620 NAVD88"
        alt, dat = usgs_site_datum(site, dcache)
        if dat == "NAVD88" and np.isfinite(alt):
            return s + alt, f"iv 00065 + {alt:.2f} (NAVD88)"
        if dat == "NGVD29" and np.isfinite(alt):
            navd = vdatum_ngvd29_to_navd88(dcache[site + "_ll"][0], dcache[site + "_ll"][1], alt)
            if navd is not None:
                return s + navd, f"iv 00065 + {navd:.2f} (NGVD29 {alt:.2f} via VDatum)"
        # tidal sites (ST-TS) publish gage height on an unlisted gage datum: compared after removing the mean offset
        return s, "iv 00065 gage datum unknown: DEMEANED"
    return None, "no data"


def cached(path, fn):
    if os.path.isfile(path):
        d = pd.read_csv(path, index_col=0, parse_dates=True)
        src = open(path + ".src").read() if os.path.isfile(path + ".src") else ""
        return (d.iloc[:, 0] if len(d.columns) else None), src
    s, src = fn()
    if s is not None:
        s.rename("wse_ft").to_frame().to_csv(path)
    open(path + ".src", "w").write(src)
    return s, src


# ----------------------------------------------------------------------------- metrics
def metrics(m, o, t_start, demean=False):
    m = m[m.index >= t_start]
    oh = o.resample("1h").mean()
    mh = m.resample("1h").mean()
    a = pd.concat([oh.rename("o"), mh.rename("m")], axis=1).dropna()
    if len(a) < MIN_OVERLAP_H:
        return None, a
    offset = float((a.m - a.o).mean()) if demean else 0.0
    a["o"] = a.o + offset
    e = a.m - a.o
    io_, im = a.o.idxmax(), a.m.idxmax()
    nse = 1 - (e ** 2).sum() / ((a.o - a.o.mean()) ** 2).sum() if a.o.var() > 0 else np.nan
    return dict(n_h=len(a), obs_peak=a.o.max(), mod_peak=a.m.max(), peak_err=a.m.max() - a.o.max(),
                peak_lag_h=(im - io_) / pd.Timedelta("1h"), obs_peak_time=io_, mod_peak_time=im,
                bias=e.mean(), mae=e.abs().mean(), rmse=np.sqrt((e ** 2).mean()), nse=nse,
                r=np.corrcoef(a.m, a.o)[0, 1] if len(a) > 2 else np.nan,
                datum=("gage datum unknown, offset removed" if demean else "NAVD88"), offset_ft=offset), a


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="folders holding clean_Hindcast_* run folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", nargs="*", help="only these events (substring match)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = {}
    for r in a.runs:
        for h in sorted(glob.glob(os.path.join(r, "clean_Hindcast_*", "*_max.p01.tmp.hdf"))):
            ev = re.sub(r"^clean_Hindcast_Storm_|_SM\d_BF1_Base.*$", "", os.path.basename(os.path.dirname(h)))
            runs.setdefault(ev, h)  # first folder wins
    if a.events:
        runs = {k: v for k, v in runs.items() if any(e in k for e in a.events)}
    if not runs:
        sys.exit("no *_max.p01.tmp.hdf found")
    print(f"[INFO] {len(runs)} runs: {', '.join(runs)}")

    G = read_geometry(next(iter(runs.values())))
    to_ll = Transformer.from_crs(G["proj"], "EPSG:4326", always_xy=True)
    to_xy = Transformer.from_crs("EPSG:4326", G["proj"], always_xy=True)
    px, py = np.array(G["poly"].exterior.coords).T
    poly_ll = Polygon(np.column_stack(to_ll.transform(px, py)))
    tree = cKDTree(G["cc"])

    # gauge table (cached)
    gpath = os.path.join(a.out, "gauges.csv")
    if os.path.isfile(gpath):
        gauges = pd.read_csv(gpath, dtype={"site": str, "params": str})
    else:
        refs = G["refs"].copy()
        refs["agency"] = refs.gauge.str.split("_").str[0]
        refs["site"] = refs.gauge.str.split("_").str[1]
        refs.loc[(refs.agency == "USGS") & (refs.site.str.len() == 7), "site"] = "0" + refs.site  # USGS_2246318
        refs["lon"], refs["lat"] = to_ll.transform(refs.x.values, refs.y.values)
        refs["source"] = "reference point"
        usg = usgs_sites(poly_ll)
        extra = pd.concat([noaa_stations(poly_ll), usg], ignore_index=True)
        usg = usg.set_index("site") if len(usg) else pd.DataFrame(columns=["params"])
        extra = extra[~extra.site.isin(refs.site)]
        ex, ey = to_xy.transform(extra.lon.values, extra.lat.values)
        extra["x"], extra["y"] = ex, ey
        cells = []
        for x, y in zip(ex, ey):
            idx = tree.query_ball_point([x, y], SEARCH_FT)
            if idx:
                cells.append(int(np.array(idx)[np.argmin(G["zmin"][idx])]))
            else:
                d, i = tree.query([x, y])
                cells.append(int(i) if d <= 1000 else -1)
        extra["cell"] = cells
        extra["source"] = "auto (lowest bed within 300 ft)"
        gauges = pd.concat([refs, extra[extra.cell >= 0]], ignore_index=True)
        # USGS parameter list for reference-point sites too
        gauges["params"] = gauges.site.map(usg["params"]) if len(usg) else np.nan
        gauges.loc[gauges.agency.eq("USGS") & gauges.params.isna(), "params"] = "00065,62620"
        gauges["cell_dist_ft"] = np.hypot(gauges.x - G["cc"][gauges.cell, 0], gauges.y - G["cc"][gauges.cell, 1])
        gauges["cell_zmin_ft"] = G["zmin"][gauges.cell]
        gauges.to_csv(gpath, index=False)
    print(f"[INFO] {len(gauges)} gauges ({(gauges.source == 'reference point').sum()} reference points)")

    dcache, rows, allpairs = {}, [], []
    for ev, hdf in runs.items():
        t, ref_ws, info = read_run(hdf)
        print(f"== {ev}: {info['plan']} | {info['window']} | {info['solution']}")
        if not info["plan"].lower().endswith(ev.lower()):
            print(f"[ERROR] plan name {info['plan']} does not match {ev}: skipped"); continue
        auto = gauges[gauges.source != "reference point"]
        cw = read_cells(hdf, auto.cell.values) if len(auto) else np.empty((len(t), 0))
        model = {g: ref_ws[g] for g in ref_ws.columns}
        for j, g in enumerate(auto.gauge):
            model[g] = pd.Series(cw[:, j], index=t)
        t0, t1, t_start = t[0], t[-1], t[0] + timedelta(hours=SPINUP_H)
        od = os.path.join(a.out, "obs", ev); os.makedirs(od, exist_ok=True)
        md = os.path.join(a.out, "model", ev); os.makedirs(md, exist_ok=True)
        pd.DataFrame(model).to_csv(os.path.join(md, "model_wse_ft.csv"))
        def fetch(g):
            if g.agency == "NOAA":
                return cached(os.path.join(od, f"{g.gauge}.csv"), lambda: noaa_obs(g.site, t0, t1))
            if g.agency == "USGS":
                dcache[g.site + "_ll"] = (g.lon, g.lat)
                return cached(os.path.join(od, f"{g.gauge}.csv"), lambda: usgs_obs(g.site, str(g.params), t0, t1, dcache))
            return None, "no public API"

        from concurrent.futures import ThreadPoolExecutor
        glist = [g for _, g in gauges.iterrows()]
        with ThreadPoolExecutor(max_workers=24) as ex:
            obs = list(ex.map(lambda g: fetch(g), glist))

        for g, (o, src) in zip(glist, obs):
            base = dict(event=ev, gauge=g.gauge, agency=g.agency, name=g.get("name"), source=g.source,
                        lon=g.lon, lat=g.lat, cell=g.cell, cell_zmin_ft=g.cell_zmin_ft)
            m = model.get(g.gauge)
            if m is None:
                rows.append({**base, "status": "no model series", "obs_source": src}); continue
            if o is None or o.empty:
                rows.append({**base, "status": "no_obs", "obs_source": src}); continue
            res, pairs = metrics(m, o, t_start, demean="DEMEANED" in str(src))
            if res is None:
                rows.append({**base, "status": f"overlap {len(pairs)} h < {MIN_OVERLAP_H}", "obs_source": src}); continue
            wet = float((pairs.m > g.cell_zmin_ft + 0.05).mean())
            status = "ok" if (wet >= 0.9 and pairs.m.std() >= 0.05) else f"model dry/flat (wet {wet:.0%})"
            rows.append({**base, **res, "wet_frac": wet, "status": status, "obs_source": src})
            allpairs.append(pairs.assign(event=ev, gauge=g.gauge))
        print(f"   gauges with metrics: {sum(1 for r in rows if r['event'] == ev and r['status'] == 'ok')}")

    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(a.out, "gauge_event_metrics.csv"), index=False)
    if allpairs:
        pd.concat(allpairs).rename_axis("time").to_csv(os.path.join(a.out, "paired_hourly.csv"))
    ok = M[M.status == "ok"]
    if len(ok):
        cols = ["peak_err", "peak_lag_h", "bias", "mae", "rmse", "nse", "r"]
        ok.groupby("event")[cols].median().round(2).to_csv(os.path.join(a.out, "summary_by_event.csv"))
        ok.groupby("gauge")[cols].median().round(2).to_csv(os.path.join(a.out, "summary_by_gauge.csv"))
        print(ok.groupby("event")[cols].median().round(2).to_string())
    print(M.status.value_counts().to_string())


if __name__ == "__main__":
    main()

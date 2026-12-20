# COJ Spring 2020 hindcast on TACC Stampede3

Prepared 2026-12-04. Runs the COJ HEC-RAS model for the Spring 2020 hindcast (2020-03-15 to 2020-06-15) on Stampede3, fully separate from the LWI runs: own code copy, model, forcing, CSV, simulation and log folders, and job name `COJ-HC`. Only the conda environments are shared (read-only).

## Events (updated 2026-12-09)

Sixteen runs, all on one node at 1 core each (single-core HEC-RAS: 6.6 multi-core is not reproducible on COJ), `csv_rows: "0-15"`, infiltration Chi3 (SM3). Single core runs about 20 simulated hours per wall-clock hour (Irma test 2026-12-13), so a 16-17 day run takes about 20 h:

| Run | Window | Notes |
|---|---|---|
| (Storm_2020-Spring removed 2026-12-13: not on the COJ event list; inputs kept in stampede3/_old_spring_3windows) | | |
| Storm_2017-Irma | 2017-09-01 to 2017-09-18 | |
| Storm_2022-Ian | 2022-09-20 to 2022-10-07 | Deep Creek 02245260 has no record mid-July to November 2022: filled from South Fork Black Creek 02245500 (Q = 0.680 Q^0.86, log R2 0.42) |
| Storm_2022-Nicole | 2022-11-01 to 2022-11-17 | same Deep Creek fill |
| Storm_2001-09-14, 2004-09-23, 2007-06-01, 2009-05-20, 2012-06-24, 2014-11-25, 2016-10-05, 2019-09-03, 2020-09-19, 2021-11-05 | listed date - 9 d to + 7 d | from `hindcast_preprocessor/coj_requested_runs_v1.csv` (dates within CORA, which ends 2022). 2001: Dunns Creek 317 h from USGS daily values. 2004: Dunns Creek record stops 2004-09-24 05:00 (Jeanne), last 25 h net flow held for 92 h. 2016: Deep Creek 69 h from the Black Creek fit |

| Storm_2004-Frances, 2005-Tammy, 2008-Fay | impact date - 9 d to + 7 d (2004-08-27..09-12, 2005-09-26..10-12, 2008-08-11..08-27) | added by the user 2026-12-13 |

Not built: 2023-12-16 (NTC_1) and 2024-10-08 (Milton) (after CORA; a NOAA-observed Mayport/Fernandina boundary is an open option).

USGS flow: instantaneous values, gaps up to 72 h interpolated, longer gaps from USGS daily values, then the neighbor fit, then
(only where listed in `HOLD`) the last value held. Failed USGS requests (503, resets) are retried with backoff and stop the
script instead of being read as "no data". Each event's `stampede3\USGS_Flow\<event>_flow_report.csv` lists the hours from each source.

Irma, Ian and Nicole forcing: `Z:\Projects\LWI\05_Codes\COJ_setup_ras_hindcast.py` (AORC, CORA bias-corrected to Mayport, ft NAVD88), then
`prep_coj_hindcast_stampede3.py`. NOAA renamed the CORA catalog in 2026 (`CORA_intake.yml`, dataset `CORA-GEC-fort.63-timeseries`,
zeta in mm); `cora_fetch.py` now converts to meters from the units attribute.

## What changed compared with the earlier COJ hindcast inputs

- **Three overlapping windows.** The 92-day event would need about 46 to 64 h on one node, more than the 48 h limit, so it is split into W1 (03-15 to 04-22), W2 (04-15 to 05-22) and W3 (05-15 to 06-15). The 7-day overlaps are spin-up for the next window. All three run together on one skx node (16 cores each).
- **River flow is observed and at 100%.** The earlier flow file held the five gages at constant fill values (the USGS download had failed silently). The new files use the observed USGS record; the three tidal gages (Dunns Creek 02244440, St. Johns at Astor 02236125, Deep Creek 02245260) use the 25 h net flow without negative values. COJ does not scale the river flow. See `USGS_Flow/Storm_2020-Spring_flow_report.csv`.
- **AORC in latitude and longitude, mm and m/s.** The production pipeline reprojects to EPSG:6438 and converts units itself; the earlier file was already reprojected.
- **Stage** is the CORA bias-corrected boundary in ft NAVD88 from 2026-12-02, cut to each window.
- **Code.** The current LWI production code (Stampede3 version) with one change: the stage boundary name comes from the config (`stage_bc_name: "Ocean"`); LWI keeps the default `DS_STAGE`.

## Files on Z:

| File | Upload to (Stampede3) |
|---|---|
| `V:\projects\p00860_coj_2023_cf_jf\00_collection\HEC-RAS\COJCOMPOUNDCOMPUTET.p31-35\Linux_files\Infiltration_Chi3\` (2.0 GB, production model, SM3) | `$COJ/01_inputs/model/base_model_with_infiltration/Infiltration_Chi3/` |
| `Z:\Projects\COJ\04_Data\HECRAS-Preprocessor\stampede3\AORC\*.nc` | `$COJ/01_inputs/forcing/hindcast/AORC/` |
| `...\stampede3\Stage\*.json` | `$COJ/01_inputs/forcing/hindcast/Stage/` |
| `...\stampede3\Flow\*.json` | `$COJ/01_inputs/forcing/hindcast/Flow/` |
| `...\stampede3\hindcast_coj_stampede3.csv` | `$SCRATCH/COJ/02_simulations/_config/` |
| `Z:\Projects\COJ\05_Codes\COJ_stampede3\config_coj_hindcast_stampede3.yml` | `$SCRATCH/COJ/jobs/` |
| `...\COJ_stampede3\03_scripts_overrides\preprocessing\ras_setup\setup_ras2d_to_run_v1.py` | `$COJ/03_scripts/preprocessing/ras_setup/` (COJ copy only) |

## Steps on Stampede3

1. Create the COJ tree and copy the code from the LWI installation (this brings the HEC-RAS 6.6 binaries in `source_code/RAS66`):

```bash
COJ=/work2/12010/akhalid_twi/stampede3/COJ/coj-ras2d-production
mkdir -p $COJ/01_inputs/model/base_model_with_infiltration $COJ/01_inputs/forcing/hindcast/{AORC,Stage,Flow} $COJ/01_inputs/mesh_inputs/initial_conditions
cp -r /work2/12010/akhalid_twi/stampede3/LWI/lwi-ras2d-production-psc/03_scripts $COJ/
mkdir -p $SCRATCH/COJ/02_simulations/{_config,_logs,scenarios/hindcast,outputs} $SCRATCH/COJ/jobs
```

2. Upload the files in the table with WinSCP, then:

```bash
chmod -R g+rX $COJ
ls $COJ/01_inputs/model/base_model_with_infiltration/Infiltration_Chi3      # COJCOMPOUNDCOMPUTET.g19, .g19.hdf, .p01.tmp.hdf, .b01, .x19, .ic.o01, .bco01
grep -n stage_bc_name $COJ/03_scripts/preprocessing/ras_setup/setup_ras2d_to_run_v1.py | head -2
```

3. Print the job plan (no submit), check 3 storms on 1 node, then submit:

```bash
cd $COJ/03_scripts/preprocessing
python run.py --config $SCRATCH/COJ/jobs/config_coj_hindcast_stampede3.yml --out-dir $SCRATCH/COJ/jobs
python run.py --config $SCRATCH/COJ/jobs/config_coj_hindcast_stampede3.yml --out-dir $SCRATCH/COJ/jobs --submit
```

4. Monitor with `squeue -u $USER -n COJ-HC` and the logs in `$SCRATCH/COJ/02_simulations/_logs`. Results go to `$SCRATCH/COJ/02_simulations/outputs/coj_hindcast/`.

## Before submitting, confirm

- The allocation in `slurm.project` (set to TG-EES260184).
- Soil moisture SM3 (`constant_infiltration: "Chi3"`), set 2026-12-08.
- `$SCRATCH` has room: the setup step waits until 300 GB are free.

## Rebuilding the inputs

`prep_coj_hindcast_stampede3.py` (env geo) rebuilds the AORC, stage, flow and CSV from `Z:\Projects\COJ\04_Data\HECRAS-Preprocessor` (raw AORC, stage JSON, `stampede3\USGS_Flow\_usgs_raw_2020spring.pkl`). Window dates and the Stampede3 paths are set at the top of the script.

## Launcher fix (2026-12-13)

`03_scripts/source_code/run_unsteady.sh` and `run_geompre.sh` come from LWI with `LWI_Coastwide_TZ_RASV66.p01.tmp.hdf x01` hard-coded.
On the cluster they were edited to `COJCOMPOUNDCOMPUTET.p01.tmp.hdf x01` (`x01`, not `x19`: `rename_plan_number.py` renumbers the
model files to plan 01 before launch). The override `setup_ras2d_to_run_v1.py` now does this per model. The pipeline reports
COMPLETED / exit 0 even when HEC-RAS fails: check "Model duration" in each run's `time_log.txt`.

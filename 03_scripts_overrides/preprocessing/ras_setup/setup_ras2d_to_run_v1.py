# -*- coding: utf-8 -*-
"""
Created on Thu Sep  4 14:59:41 2025
Modified on : 1/31/2026
@author: akhalid
"""


# ======================================================================
# Python imports
# ======================================================================

import argparse
import ast
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import shlex


# ======================================================================
# Main Function
# ======================================================================
  

def main():


    # --------------------------------------------------
    # Argument Parser
    # --------------------------------------------------

    p = argparse.ArgumentParser(description="Run a model scenario")
    p.add_argument("--index",type=int,required=True,help="The row id to run from the csv file")
    p.add_argument("--config",type=str,required=True,help="config file path")

    args = p.parse_args()
    
    # --------------------------------------------------
    # Load configuration
    # --------------------------------------------------

    config_file = Path(args.config).expanduser().resolve()

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with open(config_file, "r") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError("Config file is empty or invalid YAML")

    # ======================================================================
    # Scenario config
    # ======================================================================

    scenario_cfg = cfg["scenario"]
    slurm_cfg = cfg["slurm"]

    scenario_id = scenario_cfg["id"]
    run_SLR= bool(scenario_cfg["run_SLR"])

    hecras_run_type = scenario_cfg["hecras_run_cores"]

    if hecras_run_type == "single":
        hecras_run_cores = 1
    elif hecras_run_type == "multicore":
        hecras_run_cores = int(slurm_cfg["cpus_per_task"])


    base_model_type = scenario_cfg["base_model_type"]
    override_soil_moisture = scenario_cfg["constant_infiltration"]

    base_model_name = scenario_cfg["model_prefix"]
    stage_bc_name = scenario_cfg.get("stage_bc_name", "DS_STAGE")   # COJ: "Ocean"; LWI default DS_STAGE
    model_epsg = scenario_cfg["model_epsg"]

    csv_fname = scenario_cfg["production_csv"]

    num_threads = 1

    keep_forcing = "False" # keep for when saving forcings

    # ======================================================================
    # Paths config
    # ======================================================================

    paths_cfg = cfg["paths"]

    base_dir = Path(paths_cfg["base_path"])
    scripts_dir = Path(paths_cfg["scripts"]["root"])
    PREPROC_DIR = Path(paths_cfg["scripts"]["preprocessing"])

    CONFIG_DIR = Path(paths_cfg["simulations"]["config_dir"])
    OUTPUTS_DIR = Path(paths_cfg["simulations"]["root"]) / "outputs" / scenario_id
    SIM_DIR = Path(paths_cfg["simulations"]["root"])


    IC_DIR = Path(paths_cfg["simulations"]["ic_dir"])

    IC_point_fpath = IC_DIR  / scenario_cfg["IC_point_fpath"]
    IC_cell_fpath = IC_DIR  / scenario_cfg["IC_cell_fpath"]


    forcings_cfg = cfg["paths"]["forcings"]
    wind_root_cfg = forcings_cfg['wind_nc']

    # ======================================================================
    # RAS io config
    # ======================================================================

    rasio_cfg = cfg["rasio"]

    keep_groups = rasio_cfg["keep_hdf_groups"]
    hdf_vars = rasio_cfg["hdf_out_variables"]

    extract_max= bool(rasio_cfg["extract_max"])
    run_qc = bool(rasio_cfg["run_qc"])
    extract_hdf_summary = bool(rasio_cfg["extract_hdf_summary"])
    extract_endmc_ts = bool(rasio_cfg.get("extract_endmc_ts", False))   # compressed_wse_vel_ts.h5

    # ======================================================================
    # Cloud config
    # ======================================================================

    s3_profile_name = cfg.get("cloud", {}).get("s3_profile_name")
    s3_address = cfg.get("cloud", {}).get("s3_address")
    s3_region = cfg.get("cloud", {}).get("s3_region", "us-east-1")
    # no profile (empty) = use the machine's own credentials, e.g. the AWS cluster's instance role
    s3_opts = (f"--profile {s3_profile_name} " if s3_profile_name else "") + f"--region {s3_region}"

    upload_s3 =bool(rasio_cfg["upload_on_S3"])

    # ======================================================================
    # Utility 
    # ======================================================================

    hdf_vars_str = " ".join(shlex.quote(v) for v in hdf_vars)
    keep_groups_str = " ".join(shlex.quote(k) for k in keep_groups)

    # --------------------------------------------------
    # CSV file
    # --------------------------------------------------

    #config_path = base_dir / "02_simulations/_config" / args.csv # csv file
    config_path = CONFIG_DIR /  csv_fname # csv file

    # --------------------------------------------------
    # Environment Setup
    # --------------------------------------------------

    # Set environment variable
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    # OpenMP stack reserved per HEC-RAS thread. 1g is the long-standing default; on nodes with
    # little memory per core (Stampede3 spr: 128 GB for 6 storms x 18 threads) the reservations
    # alone exceed the node and threads fail to start ("OMP: Error #34 ... insufficient virtual memory").
    kmp_stacksize = cfg.get("env", {}).get("kmp_stacksize") or "1g"
    
    # --------------------------------------------------
    # Read Run Controller CSV
    # ------------------------------------------------
 
    data = pd.read_csv(config_path, index_col=0, parse_dates=['start', 'end', 'precipitation_reference_time'])
    
    data = data.replace({np.nan:None,pd.NaT:None})

    data['boundaries'] = data['boundaries'].apply(ast.literal_eval)

    # Select row
    row_data = data.iloc[args.index]
 
    # default names
    precip_fname= flow_fname=precip_fname_crs=precip_fname_sorted="Test"
    # --------------------------------------------------
    # Determine Model Geometry Source
    # --------------------------------------------------
    model_geom_selection =  base_model_type #args.model

    if model_geom_selection == "with_infiltration":
        if override_soil_moisture != "None": 
           soil_moisture_idx = override_soil_moisture.split('Chi')[1]
        else:
           soil_moisture = row_data['short_id'].split('_')[2] # perhaps 'title'
           soil_moisture_idx = soil_moisture[2:]
    
    # Define the target directory
    target_dir = Path(data.iloc[args.index]['directory'])
    
    # Delete the directory if it exists
    if target_dir.exists() and target_dir.is_dir():
     shutil.rmtree(target_dir)

    # Disk guard: do not start a storm on a nearly full scratch disk. A full disk kills the
    # running storms and makes every new task fail at once (AWS1, 2026-11-25). Wait instead,
    # up to LWI_DISK_WAIT_MIN minutes, for LWI_MIN_FREE_GB to be free (cleanup cron / finished storms).
    import time
    need_gb = float(os.environ.get("LWI_MIN_FREE_GB", "300"))
    wait_min = int(os.environ.get("LWI_DISK_WAIT_MIN", "240"))
    probe = target_dir.parent
    probe.mkdir(parents=True, exist_ok=True)
    for waited in range(0, wait_min + 1, 10):
        free_gb = shutil.disk_usage(probe).free / 1e9
        if free_gb >= need_gb:
            break
        print(f"[WAIT] only {free_gb:.0f} GB free on {probe} (need {need_gb:.0f} GB); waited {waited} min", flush=True)
        time.sleep(600)
    else:
        raise SystemExit(f"[ERROR] scratch disk still below {need_gb:.0f} GB free after {wait_min} min; storm not started")

    # --------------------------------------------------
    # Decide model base to copy
    # --------------------------------------------------

    # Copy files from the source to the target directory
    if "no_infiltration" in model_geom_selection.lower(): 
        source_dir = base_dir / '01_inputs/model/base_model_no_infiltration/base_model_no_infiltration'
    elif  "with_infiltration" in model_geom_selection.lower():  
        source_dir = base_dir / f'01_inputs/model/base_model_with_infiltration/Infiltration_Chi{soil_moisture_idx}'
    #print(f'Copying data from: {source_dir}')    
    shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    # one line: it is pasted after a "#" in the shell script, so a newline would run "dst:..." as a command
    cpy_cmnd_mesh = f"src:{source_dir} dst:{target_dir}"

    # --------------------------------------------------
    # run-controller [outdated]
    # --------------------------------------------------

    # Now perform run-controller [no longer this straight forward as we had to manipulate input files]
    #configure_ras(**data.iloc[args.index].to_dict())

    # --------------------------------------------------
    # Print RAS Inputs
    # --------------------------------------------------
    ras_inputs = data.iloc[args.index].to_dict()
    print('RAS Inputs:')
    for k, v in ras_inputs.items():
        k_up = k.upper()
        print(k_up, '= ',  v)

    # --------------------------------------------------
    # Extract Paths & Filenames
    # --------------------------------------------------
    model_name = data.iloc[args.index]['model']
    model_path_tmp = Path(data.iloc[args.index]['directory'])
    storm_short_id = data.iloc[args.index]['short_id']
    rainfile_path = data.iloc[args.index]['precipitation']
    wind_path = data.iloc[args.index]['wind']

    check_boundary = data.iloc[args.index]['boundaries']

    if len(check_boundary)==1:
        stage_path = data.iloc[args.index]['boundaries'][0] # assumes that if one then stage only
        flow_path = None
    elif len(check_boundary)==2:
        stage_path = data.iloc[args.index]['boundaries'][0] # first is stage
        flow_path = data.iloc[args.index]['boundaries'][1] # second is flow

    # --------------------------------------------------
    # if user selected a different "id", then we should use that for the folder structure
    # --------------------------------------------------


    # --------------------------------------------------
    # Override ONLY for optimal_sample scenarios
    # --------------------------------------------------

    parent_folder = model_path_tmp.parent.name
    model_path = model_path_tmp  # default

    # Only override if scenario explicitly starts with optimal_sample
    if scenario_id.startswith("optimal_sample"):

        if scenario_id != parent_folder:
            print('[DEBUG] overriding model scenario directory')

            model_path = (
                model_path_tmp.parent.parent
                / scenario_id
                / model_path_tmp.name
            )

        else:
            print('[DEBUG] scenario already matches, no override')

    else:
        print('[DEBUG] cpra_base or non-optimal scenario --> no override')


    if not Path(model_path).parent.exists():
        raise ValueError(f"[ERROR] Parent path does not exist: {Path(model_path).parent}")


    # Preprocessing filenames
    stage_fname=stage_path.split('/')[-1]
    wind_fname=wind_path.split('/')[-1]

    # QC notebook wind folder: config value if set, else the folder of this row's wind file
    wind_root = str(wind_root_cfg or "").strip() or os.path.dirname(wind_path)

    if rainfile_path:precip_fname= rainfile_path.split('/')[-1]
    if flow_path:flow_fname=flow_path.split('/')[-1]


    # In Python script before building 'command' string:

    if rainfile_path:
        precip_fname_crs = precip_fname.replace('.nc', '_w_crs.nc')
        precip_fname_sorted_proj = precip_fname_crs.replace('.nc', '_proj_sorted.nc')
        precip_fname_sorted_wgs = precip_fname_crs.replace('.nc', '_wgs_sorted.nc')
    else:
        precip_fname_crs = precip_fname_sorted_proj = precip_fname_sorted_wgs = None

    # If wind and rain are the same file, point wind directly to the projected rain output
    if rainfile_path and wind_path and (precip_fname == wind_fname):
        wind_fname_sorted = precip_fname_sorted_proj
    else:
        wind_fname_sorted = wind_fname.replace('.nc', '_proj_sorted.nc')

    # --- Forcing flags as literal strings the shell will compare against ---
    use_rainfall = "True" if rainfile_path else "False"
    use_flow     = "True" if flow_path else "False"
    use_stage    = "True" if stage_path else "False"
    use_winds    = "True" if wind_path else "False"


    # --------------------------------------------------
    # Construct Shell Command
    # --------------------------------------------------

    log_cmnd = "logging.txt  2>&1"

    # --------------------------------------------------
    # Conda setup: Bridges-2 uses the anaconda3 module; elsewhere (e.g. Stampede3)
    # set env.conda_sh in the config to the conda.sh of your own Miniforge install
    # --------------------------------------------------
    conda_sh = (cfg.get("env") or {}).get("conda_sh") or ""
    if conda_sh:
        conda_setup = f'source "{conda_sh}" >> {log_cmnd}'
    else:
        conda_setup = f"module load anaconda3 >> {log_cmnd}\n    conda init  >> {log_cmnd}"

    # HEC-RAS Linux binaries; read by run_unsteady.sh / run_geompre.sh
    ras_root = Path(scripts_dir) / "source_code" / "RAS66"

    command = f"""

    cd {model_path} 
    echo "[INFO] Switching to Model Directory ==========="    >> {log_cmnd} 
    ls 



    #setting forcings flags

    export flow_forcing={use_flow}
    export rainfall_forcing={use_rainfall}
    export stage_forcing={use_stage}
    export wind_forcing={use_winds}
    export model_path={model_path}
    export RAS_ROOT={ras_root}


    echo "======================================================"   >> {log_cmnd}
    echo "======== StormID: {storm_short_id} ==========="   >> {log_cmnd}
    echo "======================================================"   >> {log_cmnd}
    
    echo "RAS INPUTS: {ras_inputs}"   >> {log_cmnd} 

   
    echo "[INFO] Loading Modules ===========" >> {log_cmnd}
   
    {conda_setup}
    conda activate hydro  >> {log_cmnd}

    echo "[INFO] Mesh Files copied ==========="   >>  {log_cmnd} 
    #{cpy_cmnd_mesh} >>  {log_cmnd}


    echo "[INFO] Renaming Plan Files ==========="   >>  {log_cmnd} 
    python {scripts_dir}/utilities/rename_plan_number.py {model_path} {base_model_name} >>  {log_cmnd}


    echo "[INFO] Copying forcing files ===========" >>  {log_cmnd}

    cp {ras_inputs['wind']} {model_path}/{wind_fname}
    cp {stage_path} {model_path}/{stage_fname}

    if [[ "$flow_forcing" == "True" ]]; then
        cp {flow_path}  {model_path}/{flow_fname}
    fi

    if [[ "$rainfall_forcing" == "True" ]]; then
        cp {ras_inputs['precipitation']} {model_path}/{precip_fname}
    fi


    echo "[INFO] Copying Utility Scripts ===========" >>  {log_cmnd}
    cp {scripts_dir}/source_code/run_unsteady.sh .
    cp {scripts_dir}/source_code/run_geompre.sh .
    # COJ: the launchers are copied from LWI with the LWI plan (LWI_Coastwide_TZ_RASV66) and geometry x01 hard-coded.
    # Point them at this model's plan HDF and its .x?? geometry file (COJ: COJCOMPOUNDCOMPUTET, x19).
    xgeom=$(ls {base_model_name}.x[0-9][0-9] 2>/dev/null | head -1); xgeom=${{xgeom##*.}}
    if [[ -z "$xgeom" ]]; then echo "[FATAL] no {base_model_name}.x?? geometry file in $(pwd)" >> {log_cmnd}; exit 1; fi
    sed -i "s|LWI_Coastwide_TZ_RASV66.p01.tmp.hdf x01|{base_model_name}.p01.tmp.hdf $xgeom|" run_unsteady.sh run_geompre.sh
    grep -h "RasUnsteady\|RasGeomPreprocess" run_unsteady.sh run_geompre.sh >> {log_cmnd}
    if ! grep -q "{base_model_name}.p01.tmp.hdf" run_unsteady.sh; then echo "[FATAL] run_unsteady.sh not pointed at {base_model_name}" >> {log_cmnd}; exit 1; fi

    chmod +x run_unsteady.sh
    chmod +x run_geompre.sh


    echo "[INFO] Applying CRS & Sorting Forcing Files ===========" >>  {log_cmnd}
    conda activate hydro  >> {log_cmnd}

    if [[ "$rainfall_forcing" == "True" ]]; then

        python {scripts_dir}/utilities/fill_aorc_wind_nans.py {precip_fname}   >> {log_cmnd}

        python {scripts_dir}/utilities/remove_timezone_offset.py {precip_fname}   >> {log_cmnd}
        python {scripts_dir}/utilities/mk_hecras_compliant_nc.py {precip_fname}   >> {log_cmnd}
        python {scripts_dir}/utilities/reproject_and_sort_nc.py {precip_fname_crs} {precip_fname_sorted_proj} --target-crs "EPSG:{model_epsg}"  >> {log_cmnd}
        python {scripts_dir}/utilities/sorted_latlon_rainfall_nc.py {precip_fname_crs}  >> {log_cmnd}
    fi

    if [[ "$wind_forcing" == "True" && "{precip_fname}" != "{wind_fname}" ]]; then
        python {scripts_dir}/utilities/reproject_and_sort_nc.py {wind_fname} {wind_fname_sorted} --target-crs "EPSG:{model_epsg}"  >> {log_cmnd} 
    fi

    # check if the nc met file time isnot synced with flwo and stage then sync it

    python {scripts_dir}/utilities/sync_nc_time_to_json.py {wind_fname_sorted} {flow_fname}
    python {scripts_dir}/utilities/sync_nc_time_to_json.py {precip_fname_sorted_wgs} {flow_fname}




    echo "[SUCCESS] Initialization Done" >> Initializing.txt

    # setting a ramp for now
    echo "setting flow ramp"
    python {scripts_dir}/utilities/ramp_flow_bc.py {flow_fname} --hours 48 --in-place



    # Enable this block when debugging; stores forcings
    export KEEP_FORCINGS={keep_forcing}
    if [[ "$KEEP_FORCINGS" == "TRUE" ]]; then
        forcings_dir="{model_path}/forcings_{storm_short_id}"
        echo "Creating forcings directory: $forcings_dir"
        mkdir -p "$forcings_dir"

        echo "Copying forcing files..."
        cp *.json "$forcings_dir"
        cp *.nc "$forcings_dir"
        cp shell_commands_running_for_reference.txt "$forcings_dir"
        python {scripts_dir}/utilities/run_json_to_csv_converter.py --stage "$forcings_dir/{stage_fname}" --flow "$forcings_dir/{flow_fname}"

    fi

    # Stop here if the prepared met files cannot be opened (e.g. a write failed on a full
    # disk): ras-configure would then apply no forcing and HEC-RAS would run the base
    # plan's short default window, which looks like a successful run.
    echo "[INFO] Checking prepared forcing files ===========" >> {log_cmnd}
    met_files="{wind_fname_sorted}"
    if [[ "$rainfall_forcing" == "True" ]]; then met_files="$met_files {precip_fname_sorted_wgs}"; fi
    for f in $met_files; do
        if ! python -c "import sys, xarray as xr; ds = xr.open_dataset(sys.argv[1]); assert ds.sizes.get('time', 0) > 0" "$f" >> {log_cmnd}; then
            echo "[ERROR] Forcing file missing or unreadable: $f -- stopping before HEC-RAS" >> {log_cmnd}
            exit 1
        fi
        # ras-configure ALWAYS multiplies wind by 3.28084 (m/s->ft/s) and rain by 1/25.4 (mm->in), so
        # the met files must be in m/s and mm. A file already in ft/s or in would be converted twice
        # (that happened to every non-TC run before 2026-11-19).
        if ! python - "$f" >> {log_cmnd} 2>&1 <<'PYEOF'
import sys, xarray as xr
bad = []
with xr.open_dataset(sys.argv[1]) as ds:
    for v in ds.data_vars:
        u = str(ds[v].attrs.get("units", "")).strip().lower().replace(" ", "")
        if v in ("u10", "v10", "wind_u", "wind_v") and u in ("ft/s", "fts-1", "ft/sec"):
            bad.append(f"{{v}}={{u}} (must be m/s)")
        if v in ("APCP_surface", "rain", "precip", "precipitation") and u in ("in", "inch", "inches"):
            bad.append(f"{{v}}={{u}} (must be mm)")
if bad:
    print("[ERROR] met file units already converted, ras-configure would convert again: " + ", ".join(bad))
    sys.exit(1)
PYEOF
        then
            echo "[ERROR] Forcing file units wrong (ft/s or in): $f -- stopping before HEC-RAS; regenerate with make_ras_met.py" >> {log_cmnd}
            exit 1
        fi
    done
    # boundary JSONs (copied earlier; cp only warns when the source is missing)
    bc_files="{stage_fname}"
    if [[ "$flow_forcing" == "True" ]]; then bc_files="$bc_files {flow_fname}"; fi
    for f in $bc_files; do
        if [[ ! -s "$f" ]]; then
            echo "[ERROR] Forcing file missing or unreadable: $f (boundary JSON) -- stopping before HEC-RAS" >> {log_cmnd}
            exit 1
        fi
    done

    echo "[INFO] Run RAS-Configure ===========" >> {log_cmnd}
    conda activate hecras66v2  >> {log_cmnd}

    if [[ "$rainfall_forcing" == "True" && "$flow_forcing" == "True" && "$wind_forcing" == "True" && "$stage_forcing" == "True" ]]; then
        ras-configure --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --precipitation {precip_fname_sorted_wgs} --boundaries {stage_fname} {flow_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --write-debug-variables --verbose >>  {log_cmnd} 
       
        ##python {scripts_dir}/utilities/run_ras_configure_no_geom_check.py --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --precipitation {precip_fname_sorted_wgs} --boundaries {stage_fname} {flow_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --write-debug-variables --verbose >>  {log_cmnd}


    elif [[ "$rainfall_forcing" == "False" && "$flow_forcing" == "True" && "$wind_forcing" == "True" && "$stage_forcing" == "True" ]]; then
        ras-configure --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --boundaries {stage_fname} {flow_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --write-debug-variables --verbose >>  {log_cmnd}
        ##python {scripts_dir}/utilities/run_ras_configure_no_geom_check.py --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --boundaries {stage_fname} {flow_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --write-debug-variables --verbose >>  {log_cmnd}

    elif [[ "$rainfall_forcing" == "False" && "$flow_forcing" == "False" && "$wind_forcing" == "True" && "$stage_forcing" == "True" ]]; then
        #ras-configure --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --boundaries {stage_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --warm-up-steps {ras_inputs['warm_up_steps']} --write-debug-variables --verbose >>  {log_cmnd}
        ras-configure --project-title {ras_inputs['project']} --plan-name {ras_inputs['title']} --plan-short-id {ras_inputs['short_id']} --model {ras_inputs['model']} --geometry {ras_inputs['geometry']} --plan {ras_inputs['plan']} --wind {wind_fname_sorted} --boundaries {stage_fname} --start-date {ras_inputs['start'].isoformat()} --end-date {ras_inputs['end'].isoformat()} --write-debug-variables --verbose >>  {log_cmnd} 

    fi


    echo "[INFO] override run-controller metadata ==========="   >>  {log_cmnd} 
    {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf  >>  {log_cmnd}

    if [[ "$rainfall_forcing" == "True" && "$wind_forcing" == "True" && "$stage_forcing" == "True" ]]; then
        #python {scripts_dir}/utilities/ras_controller_fix_v1.py --hdf {base_model_name}.p01.tmp.hdf --prcp {precip_fname_sorted} --wind {wind_fname_sorted} --stage-bc-name {stage_bc_name} >>  {log_cmnd}
        python {scripts_dir}/utilities/ras_controller_fix_v1.py --hdf {base_model_name}.p01.tmp.hdf --prcp {precip_fname_sorted_wgs} --wind {wind_fname_sorted} --stage-bc-name {stage_bc_name} >>  {log_cmnd}
        #python {scripts_dir}/utilities/ras_controller_fix_v1.py --hdf {base_model_name}.p01.tmp.hdf --wind {wind_fname_sorted} --stage-bc-name {stage_bc_name} >>  {log_cmnd}

    elif [[ "$rainfall_forcing" == "False" && "$wind_forcing" == "True" && "$stage_forcing" == "True" ]]; then
        python {scripts_dir}/utilities/ras_controller_fix_v1.py --hdf {base_model_name}.p01.tmp.hdf --wind {wind_fname_sorted} --stage-bc-name {stage_bc_name} >>  {log_cmnd}
    fi

    rm {base_model_name}.p01.tmp.hdf
    mv {base_model_name}.p01.tmp_copy.hdf {base_model_name}.p01.hdf  >>  {log_cmnd}

    echo "[INFO] Delete results group in HDF ==========="  >>  {log_cmnd}
    python {scripts_dir}/utilities/remove_HDF5_Results.py  {base_model_name}.p01.hdf   >>  {log_cmnd}

    echo "[INFO] Adding Output variables in plan ==========="     >>  {log_cmnd}
    echo "[INFO] User requested to save {hdf_vars_str} ==========="   >> {log_cmnd} 

    python {scripts_dir}/utilities/update_additional_output_vars_in_plan.py {base_model_name}.p01.tmp.hdf {hdf_vars_str}   >>  {log_cmnd}

    echo "[INFO] Updating compute cores to {hecras_run_cores} ==========="     >>  {log_cmnd}
    python {scripts_dir}/utilities/update_cores_in_plan.py {base_model_name}.p01.tmp.hdf {hecras_run_cores} >>  {log_cmnd}

    echo "[INFO] Setting environment variables ==========="     >>  {log_cmnd}
    ulimit -s unlimited  
    export KMP_STACKSIZE={kmp_stacksize}
    export OMP_NUM_THREADS={str(num_threads)} 

    export run_SLR={run_SLR} 
    export extract_hdf_summary={extract_hdf_summary} 
    export run_qc={run_qc} 
    export extract_max={extract_max}
    export extract_endmc_ts={extract_endmc_ts}
    export upload_s3={upload_s3}


    if [[ "$run_SLR" == "True" ]]; then
        echo "[INFO] Updating initial conditions ==========="     >>  {log_cmnd}
        #python {scripts_dir}/utilities/update_IC_values.py --no-backup {base_model_name}.p01.tmp.hdf {IC_point_fpath} >>  {log_cmnd} 
        python {scripts_dir}/utilities/update_IC_values.py --no-backup --points-csv {IC_point_fpath} --cells-csv {IC_cell_fpath} {base_model_name}.p01.tmp.hdf >>  {log_cmnd}
    fi 
 
    # dry run: plan prepared (met + boundaries written by ras-configure), HEC-RAS not started.
    # Used to check the forcing in the plan HDF on a login node: utilities/check_plan_met.py
    if [[ "${{LWI_STOP_BEFORE_HECRAS:-}}" == "1" ]]; then
        echo "[INFO] LWI_STOP_BEFORE_HECRAS=1: plan prepared in {model_path}, HEC-RAS NOT run ===========" >> {log_cmnd}
        echo "met files: {wind_fname_sorted} {precip_fname_sorted_wgs}" >> {log_cmnd}
        exit 0
    fi

    echo "[INFO] Run HEC-RAS ===========" >>  {log_cmnd}
    rm {model_path}/{base_model_name}.p01.hdf   >>  {log_cmnd}

    # log model start time
    start_time=$(date +%s)
    echo "JOB ID: {data.iloc[args.index].short_id}" >> time_log.txt
    echo "Model start time: $(date)" >> time_log.txt

    # run preprocess
    #./run_geompre.sh > log_GeomProcess{data.iloc[args.index].short_id}.txt 2>&1

    nohup ./run_unsteady.sh > log_{data.iloc[args.index].short_id}.txt 2>&1 &

    wait

    end_time=$(date +%s)
    echo "Model end time: $(date)" >> time_log.txt

    # calculate and log duration
    duration=$((end_time - start_time))
    echo "Model duration: $(($duration / 3600))h $((($duration % 3600) / 60))m $(($duration % 60))s" >> time_log.txt
    echo "[INFO] HEC-RAS Run Completed==========="   >> {log_cmnd}

    conda activate hecras  >> {log_cmnd}

    if [[ "$extract_hdf_summary" == "True" ]]; then
        echo "[INFO] Extract JSON variables ==========="   >> {log_cmnd}
        {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf   >> {log_cmnd}
        python {scripts_dir}/utilities/extract_ras_plan_into_json_chunk.py -d {model_path} -r {storm_short_id} -p {base_model_name}  >> {log_cmnd}
    fi 

    if [[ "$run_qc" == "True" ]]; then
        echo "[INFO] Run QAQC notebook ==========="   >> {log_cmnd}
        {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf   >> {log_cmnd}
        python {scripts_dir}/postprocessing/qaqc/run_qc.py --model_path {model_path} --jobID {storm_short_id} --results_path {model_path} --root_wind_nc "{wind_root}" --wind_nc_fname "{wind_fname}"  >> {log_cmnd}
    fi 



    if [[ "$extract_max" == "True" ]]; then
        echo "[INFO] Extract Max WSE and Vel ==========="   >> {log_cmnd}
        {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf   >> {log_cmnd}
        python /{scripts_dir}/utilities/extract_max_wse_vel.py {base_model_name}.p01.tmp.hdf max_wse_vel.hdf  >> {log_cmnd}
    fi 

    echo "[INFO] Cleaning up model outputs to keep only required datasets ==========="   >> {log_cmnd} 
    echo "[INFO] User requested to save {keep_groups} ==========="   >> {log_cmnd} 

    {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf   >> {log_cmnd}
    #python {scripts_dir}/utilities/remove_geometry_hdf.py {model_path}/{base_model_name}.p01.tmp.hdf --keys  'Geometry' 'Plan Data' 'Results'   >> {log_cmnd} 
    python {scripts_dir}/utilities/remove_geometry_hdf.py {model_path}/{base_model_name}.p01.tmp.hdf --keys {keep_groups_str}   >> {log_cmnd} 

    echo "[INFO] Generating Stripped HDF for EnDMC ==========="   >> {log_cmnd} 
    {scripts_dir}/utilities/unlock_hdf.sh  {model_path}/{base_model_name}.p01.tmp.hdf   >> {log_cmnd}
    python {scripts_dir}/utilities/strip_hdf_endmc.py --prefix {base_model_name}  >> {log_cmnd}
    rm {base_model_name}_stripped.p01.tmp.hdf >> {log_cmnd}


    echo "[INFO] Copying essential files ==========="   >> {log_cmnd} 
    echo "[INFO] Clean model outputs are located in: {SIM_DIR}/outputs/{scenario_id}/clean_{storm_short_id} "   >> {log_cmnd} 
    
    echo "[INFO] Applying HDF compression ==========="   >> {log_cmnd} 
    python {scripts_dir}/utilities/hdf_compressor.py -i {base_model_name}.p01.tmp.filtered.hdf -o compressed_hdf_ts.h5 -w 4 -b 50   >> {log_cmnd}

    # EnDMC-ready time series (WSE + velocities only); copied to clean_* with the other *.h5.
    # A failure only warns: compressed_hdf_ts.h5 still holds everything and it can be redone later.
    if [[ "$extract_endmc_ts" == "True" ]]; then
        echo "[INFO] Extracting EnDMC time series (compressed_wse_vel_ts.h5) ===========" >> {log_cmnd}
        python {scripts_dir}/utilities/extract_endmc_ts.py compressed_hdf_ts.h5 compressed_wse_vel_ts.h5 >> {log_cmnd} 2>&1 \
            || echo "[WARN] EnDMC time series extraction failed (compressed_hdf_ts.h5 is kept)" >> {log_cmnd}
    fi


    # copy files  
    cd {model_path}
    mkdir {model_path}/clean_{storm_short_id}
    # cp *filtered* {model_path}/clean_{storm_short_id} # comment this in full production
    # cp *p01.tmp* {model_path}/clean_{storm_short_id} # comment this in full production
    cp *.h5 {model_path}/clean_{storm_short_id}
    cp *_max.p01.tmp.hdf {model_path}/clean_{storm_short_id}
    cp *log* {model_path}/clean_{storm_short_id}
    cp *time* {model_path}/clean_{storm_short_id}
    cp *hdf_summary.json {model_path}/clean_{storm_short_id}
    cp *.ipynb {model_path}/clean_{storm_short_id}
    cp *.html {model_path}/clean_{storm_short_id}
    cp max_wse_vel.hdf {model_path}/clean_{storm_short_id}
    

    # QA/QC report missing: keep the full results plan HDF next to the outputs so the report can be
    # regenerated later without rerunning HEC-RAS (normally deleted below)
    if ! ls {model_path}/clean_{storm_short_id}/*.html >/dev/null 2>&1; then
        echo "[WARN] QA/QC report missing: keeping {base_model_name}.p01.tmp.hdf in clean_{storm_short_id}" >> {log_cmnd} 2>&1
        mv {model_path}/{base_model_name}.p01.tmp.hdf {model_path}/clean_{storm_short_id}/ >> {log_cmnd} 2>&1
    fi

    # remove files  
    rm -f "$model_path"/*.b*
    rm -f "$model_path"/*.g0*
    rm -f "$model_path"/*.ic*
    rm -f "$model_path"/*.x0*
    rm -f "$model_path"/max_wse_vel.hdf

    rm -f "$model_path"/*.nc
    rm -f "$model_path"/*.json
    rm -f "$model_path"/*.py
    rm -f "$model_path"/*.txt
    rm -f "$model_path"/*.sh
    rm -f "$model_path"/*.ipynb
    rm -f "$model_path"/*.html
    rm -f "$model_path"/*.hdf
    rm -f "$model_path"/*.h5   

    rm -rf {SIM_DIR}/outputs/{scenario_id}/clean_{storm_short_id}
    # create the scenario folder first: if it is missing, mv would rename clean_* to it
    # (the first storm to finish would become the outputs folder itself)
    mkdir -p {SIM_DIR}/outputs/{scenario_id}
    mv clean_{storm_short_id} {SIM_DIR}/outputs/{scenario_id}/

    # copy the qc_run.sh file
    cp {scripts_dir}/preprocessing/ras_setup/run_qc.sh .    

    echo "[SUCCESS] Completed all tasks!"    >> completed.txt

    # copy this storm's results to S3 (only this storm; a failed upload does not fail the storm,
    # its results stay in outputs/). Needs credentials that do not expire mid-run: the AWS
    # cluster's instance role (cloud.s3_profile_name empty) works; pasted temporary keys often do not.
    if [[ "$upload_s3" == "True" ]]; then
        echo "[INFO] Upload data to S3  ==========="    >> {log_cmnd}
        conda activate s3env
        if aws s3 sync {SIM_DIR}/outputs/{scenario_id}/clean_{storm_short_id} {s3_address}/{scenario_id}/clean_{storm_short_id}/ {s3_opts} --only-show-errors >> {log_cmnd} 2>&1; then
            echo "[INFO] S3 upload done: {s3_address}/{scenario_id}/clean_{storm_short_id}/" >> {log_cmnd}
        else
            echo "[WARN] S3 upload failed; results are still in {SIM_DIR}/outputs/{scenario_id}/clean_{storm_short_id}" >> {log_cmnd}
        fi
    fi


    """
    #print(command)
    os.makedirs(model_path, exist_ok=True)
    # Writing to a text file
    with open(rf"{model_path}/shell_commands_running_for_reference.txt", "w") as file:
        file.write(command)


    # Execute the command
    # bash, not /bin/sh: in sh (POSIX) mode, conda activation scripts such as GDAL's
    # bash-completion abort the whole shell ("`_gdal-config': not a valid identifier")
    result = subprocess.run(command, shell=True, executable="/bin/bash")

    # pass the shell's exit code on so a broken run shows as FAILED in sacct
    return result.returncode

if __name__ == "__main__":
    raise SystemExit(main())




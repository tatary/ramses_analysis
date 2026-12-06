#! /usr/bin/python3
# -*- coding: utf-8 -*-

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import numpy as np
import glob
import linecache
import re
from multiprocessing import Process, Lock
import argparse
import matplotlib.ticker as ticker
import scipy
import time
import getpass


#------------------------------------------------------------------------------#
#
# Description:
#   tutorial_2024hokudai の RHD計算用のスクリプト
#   anサーバで新しいデータに対応する図を作成しつつムービーを更新
#   First galaxy formation計算に特化したスクリプト
#   図の存在はハローカタログの存在から判定
#   図とムービーの作成にはvarious_movies.pyを利用
#   1Dプロファイルの作成にradial_movies.pyも利用
#
# Example:
#    python3 ~/ramses/tutorial/python/lib/tutorial_2024hokudai/update_analysis_RHD_tutorial.py tutorial_2024hokudai/L1Mpc_l8_RHD
#
#------------------------------------------------------------------------------#


#-------- imoprt libraies --------#

#environment dependent setup
#set DWARFDIR, PYTHON, import matplotlib
#from env_dep_setup import DWARFDIR,PYTHON,FFMPEG
# ----------------- Concurrency Settings -----------------
# Limit the number of concurrent subprocesses using ThreadPoolExecutor.

MAX_PROCS = int(os.getenv("MAX_PROCS", "4"))  # Set via environment or default=4
_TASKS = {1: [], 2: []}
# --- Stage-aware task system (inserted) ---
if isinstance(_TASKS, list):            # list → dict に変換 
    _TASKS = {1: _TASKS, 2: []} 

def queue_command(cmd, stage=2):        # どの行よりも先に再定義 
    print(cmd, flush=True); 
    _TASKS.setdefault(stage, []).append(cmd)
# ------------------------------------------
MAX_PROCS = 1
#def queue_command(cmd):
#    """Append a shell command for later execution with concurrency control."""
#    print(cmd, flush=True)
#    _TASKS.append(cmd)

def _run_queued_commands():
    """Execute queued commands respecting MAX_PROCS concurrency."""
    if not _TASKS:
        return
    print(f"\n[INFO] Executing {{len(_TASKS)}} commands with up to {{MAX_PROCS}} concurrent processes.\n", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_PROCS) as executor:
        future_to_cmd = {executor.submit(subprocess.run, cmd, shell=True): cmd for cmd in _TASKS}
        for fut in as_completed(future_to_cmd):
            cmd = future_to_cmd[fut]
            try:
                completed = fut.result()
                if completed.returncode != 0:
                    print(f"[ERROR] Command failed (return code={{completed.returncode}}): {{cmd}}", file=sys.stderr, flush=True)
            except Exception as exc:
                print(f"[EXCEPTION] Command generated an exception: {{cmd}} -> {{exc}}", file=sys.stderr, flush=True)
# ---------------------------------------------------------


# DWARFDIR = '~/ramses/dwarf'
PYTHON='~/anaconda3/bin/python'
#lib_path = DWARFDIR+'/python/lib'

#lib_path = DWARFDIR+'/python/lib'
#-------- set local library path --------#
filedir = __file__.rsplit('/',1)[0]
lib_path=filedir+'/..' #specific_analysisの1つ上のディレクトリ



#------------------------------   paser  ----------------------------#
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description='''generate movie for general analysis of Ramses data'''
)
parser.add_argument('run_name',help='parent_dir/run_dir (e.g., FG_v2/SFC_fstar01)')
parser.add_argument('--force_renew_png', action='store_true',
                    help='renew pre-existing pngs')

args = parser.parse_args()

#--------- initialization ------------#

#username
username = getpass.getuser()

#workdir
workdir='./'+args.run_name
workdir = os.path.abspath(os.path.expanduser(workdir)) #full pathに変換
print ("workdir: ", workdir)

#datadir
datadir='/xd-work/{}/smbh/'.format(username)+args.run_name
datadir = os.path.abspath(os.path.expanduser(datadir)) #full pathに変換
print ("datadir: ", datadir)

#check the type of run (star/SFC)
if '/star_' not in args.run_name:
    run_type = 'SFC'
else:
    run_type = 'star'
print ("run_type: ",run_type)



#------ outputディレクトリに対応するステップを取得 ------#
steps = [] #ステップのリスト
#アウトプットが存在するステップを取得
output_dirs = glob.glob(datadir+'/output_*')
#check existence of output_dir
if len(output_dirs) == 0:
    print ("No output directory found under {:}\nexiting...".format(datadir))
    sys.exit()
for output_dir in output_dirs:
    step = int((output_dir.split('_')[-1])) # e.g output_00001 -> 000001
    steps.append(step)

steps=np.sort(steps) #ソート

print ("steps of output directories: ", steps)


#---- ハローカタログが存在する最大のステップを取得 ----#
#ハローカタログの候補
hc_name_rock = "halo_catalogs_rock/catalog/catalog.0.h5"

hc_steps = [] #ハローカタログが存在するステップ

analysis_dirs = glob.glob(workdir+'/analysis/*')
for analysis_dir in analysis_dirs:
    if os.path.isfile(analysis_dir+'/'+hc_name_rock):
        step = int((analysis_dir.split('/')[-1])) # e.g analysis/00001 -> 000001
        hc_steps.append(step)
if len(hc_steps) > 0:
    hc_step_max = max(hc_steps)
else:
    hc_step_max = 0

hc_steps = np.sort(hc_steps) #ソート

print ("steps with pre-existing halo catalogs: ", hc_steps)
print ("hc_step_max: ", hc_step_max)

#---- 今回新たに解析するステップ ----#

steps_new = steps[steps > hc_step_max] #ハローカタログが存在する最大のステップ以降のステップ
if len(steps_new) > 0:
    step_min = min(steps_new)
    step_max = max(steps_new)
    print ("step_min, step_max: ", step_min, step_max)
    print ("steps for new analysis: ", steps_new)
else:
    print ("no steps for new analysis")
    
if args.force_renew_png:
    print ("generate new pngs for all steps because of force_renew_png option")


##################################################
#            CALL PYTHON SCRIPTS                 #
##################################################

#------------------ハローカタログの作成 ---------------#
if len(steps_new) > 0:
    print ("create halo catalogs")
    options = '-sb %d -se %d -np 6 -nm 3 --no_new_png --no_movie'%(step_min, step_max)
    shell_cmmnd= PYTHON+' %s/various_movies.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
    print (shell_cmmnd, flush=True)
    queue_command(shell_cmmnd, stage=1)

#------------------図とムービーの作成 ---------------#
print ("generate png files and movies")

if args.force_renew_png:
    print ("force_renew_png option is effective\n---> generate new pngs for all steps")
    step_min = min(steps)
    step_max = max(steps)
else:
    print ("force_renew_png option is not effective\n---> generate new pngs only for steps without pre-existing analyisis")
    if len(steps_new) == 0:
        print ("exit because there are no steps for new halo catalogs")
        sys.exit()

#option for step
step_option = ' -sb {:} -se {:}'.format(step_min, step_max)

#various_movies for halo1
options ="-obj halo -id 1" + step_option 
#options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '003 01 03 1 3 10 100' -np 18 --no_new_hc"
options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '003 01 03 1 3 10 100' -np 4 --no_new_hc"
if run_type == 'star':
    options += " -nT_nth 9.089E+04" #because maximum level = 22 (default 25)
shell_cmmnd= PYTHON+' %s/various_movies.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)

#various_movies for halo2
options ="-obj halo -id 2" + step_option 
#options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '003 01 03 1 3 10 100' -np 18 --no_new_hc"
options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '003 01 03 1 3 10 100' -np 4 --no_new_hc"
if run_type == 'star':
    options += " -nT_nth 9.089E+04" #because maximum level = 22 (default 25)
shell_cmmnd= PYTHON+' %s/various_movies.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)

#various_movies for sim
options ="-obj sim" + step_option 
#options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '10 100 whole' -np 18 --no_new_hc"
options += " -pvs 'pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2' -wl '10 100 whole' -np 4 --no_new_hc"
if run_type == 'star':
    options += " -nT_nth 9.089E+04" #because maximum level = 22 (default 25)
shell_cmmnd= PYTHON+' %s/various_movies.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)


#radial_movies for halo1
options='-obj halo -id 1 -np 4 -rmin 0.1' + step_option     
shell_cmmnd= PYTHON+' %s/radial_movies.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)


#plot_galaxy_evolution for halo1
#options='-id 1 -np 18'
options='-id 1 -np 4'
shell_cmmnd= PYTHON+' %s/time_evolution/plot_galaxy_evolution.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)


#plot_BH_evolution
options=''
shell_cmmnd= PYTHON+' %s/time_evolution/plot_BH_evolution.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
print (shell_cmmnd, flush=True)
queue_command(shell_cmmnd)


#ugvtk around the first star (idp1)
v_list = ['nH', 'T']
bsize_list = ['1', '3', '10', '30', '100']
pl_list = ['xy','yz','xz']
for v in v_list:
    for bsize in bsize_list:
        for pl in pl_list:
            outname = 'idp1_{}_b{}_{}.mp4'.format(v,bsize,pl)
            #options='-v {} -prf idp1 -bsize {} -pl {} -ni -zaxis "0 0 1" -frame "0 0 0" -o {} -np 18'.format(v,bsize,pl,outname)
            options='-v {} -prf idp1 -bsize {} -pl {} -ni -zaxis "0 0 1" -frame "0 0 0" -o {} -np 4'.format(v,bsize,pl,outname)
            shell_cmmnd= PYTHON+' %s/ugvtk/movie2d.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
            print (shell_cmmnd, flush=True)
            queue_command(shell_cmmnd)

# #plot_SFC_history 
# if run_type == 'SFC':
#     options=''
#     shell_cmmnd= PYTHON+' %s/time_evolution/plot_SFC_history.py %s -dd %s %s'%(lib_path,workdir,datadir,options)
#     print (shell_cmmnd, flush=True)
#     queue_command(shell_cmmnd)
   

# ----------------- Execute queued commands -----------------
# ===== Stage-enabled overrides inserted by script =====
# Ensure _TASKS is a dict keyed by stage number
if isinstance(_TASKS, list):
    _TASKS = {1: _TASKS, 2: []}

# Override queue_command to accept stage argument
def queue_command(cmd, stage=2):
    """Queue shell command for later execution in specified stage (default 2)."""
    print(cmd, flush=True)
    _TASKS.setdefault(stage, []).append(cmd)

# Override _run_queued_commands to execute stage by stage
def _run_queued_commands():
    """Execute queued commands in stage order with MAX_PROCS parallelism."""
    if not _TASKS:
        return
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import subprocess, sys

    for stage in sorted(_TASKS.keys()):
        cmds = _TASKS[stage]
        if not cmds:
            continue
        print(f"\n[INFO] Stage {stage}: executing {len(cmds)} commands with up to {MAX_PROCS} concurrent processes.\n", flush=True)
        with ThreadPoolExecutor(max_workers=MAX_PROCS) as executor:
            future_to_cmd = {executor.submit(subprocess.run, c, shell=True): c for c in cmds}
            for fut in as_completed(future_to_cmd):
                cmd = future_to_cmd[fut]
                try:
                    completed = fut.result()
                    if completed.returncode != 0:
                        print(f"[ERROR] Command failed (return code={completed.returncode}): {cmd}", file=sys.stderr, flush=True)
                except Exception as exc:
                    print(f"[EXCEPTION] {cmd} generated an exception: {exc}", file=sys.stderr, flush=True)
        print(f"[INFO] Stage {stage} completed.\n", flush=True)
# =======================================================


if __name__ == "__main__":
    _run_queued_commands()

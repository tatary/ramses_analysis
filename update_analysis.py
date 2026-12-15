#! /usr/bin/env python3
# -*- coding: utf-8 -*-

#------------------------------------------------------------------------------#
#
# Description:
#   ~/src/ramses (patch/takashi, sf_fg=.true.) で走らせた zoom-in RHD 計算用の
#   解析スクリプト (ks 版 tutorial_2024hokudai/chatgpt_staged_fixed.py の takashi 版)
#
#   - 新しい出力に対してハローカタログ (Rockstar) を作成 (stage 1)
#   - ハローの追跡表 halo_track.dat を更新 (stage 2; lib/halo_track.py)
#   - 図とムービーを作成・更新 (stage 3)
#   図の存在はハローカタログの存在から判定する。
#   図とムービーの作成には various_movies.py、1D プロファイルには radial_movies.py、
#   時間発展には time_evolution/plot_galaxy_evolution.py, plot_BH_evolution.py を使う。
#
#   出力形式の違い (RT 群の並び、hydro 変数の数、粒子の descriptor、two-tier 分割)
#   は lib/ramses_compat.py が吸収する。RT 群はこのコードではエネルギーの低い順
#   (1 FUV, 2 LW, 3 HI, 4 HeI, 5 HeII; ks 版は LW, HI, HeI, HeII, FUV) だが、
#   番号は info_rt_XXXXX.txt の groupL0 から判定するので決め打ちしていない。
#
# Example:
#   conda activate ytrock
#   cd ~/synology2/smbh/analysis        # 図を置く場所 (この下に run_name のディレクトリができる)
#   python ~/src/ramses_analysis/update_analysis.py M1e10_in_M5e11
#   python ~/src/ramses_analysis/update_analysis.py M5e10_in_M1e12 -np 2
#
#   データは既定で /home/takashi/synology2/smbh/<run_name> から読む (-dd で変更)。
#   --dry_run で実行するコマンドだけ表示する。
#
#------------------------------------------------------------------------------#

import os
import sys
import glob
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

#-------- 環境の確認 --------#
# 子のスクリプトは sys.executable で起動するので、conda activate ytrock を忘れると
# 全部のコマンドが import で落ちる。先に確かめて、その場で終わる。
import importlib.util
_missing = [m for m in ('numpy', 'matplotlib', 'yt') if importlib.util.find_spec(m) is None]
if _missing:
    sys.exit(f"[ERROR] {sys.executable} に {', '.join(_missing)} がありません。\n"
             "        'conda activate ytrock' をしてから実行してください。")

import numpy as np

#-------- set local library path --------#
filedir = os.path.dirname(os.path.abspath(__file__))
lib_path = filedir + '/lib'
sys.path.append(lib_path)
import ramses_compat

PYTHON = sys.executable                      #このスクリプトを動かしている python (ytrock)
DATA_BASE = '/home/takashi/synology2/smbh'   #run_name のディレクトリがある場所

#------------------------------   parser  ----------------------------#
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description='''update halo catalogs, plots and movies for a zoom-in RHD run of ~/src/ramses'''
)
parser.add_argument('run_name', help='run directory name (e.g., M1e10_in_M5e11)')
parser.add_argument('-dd', '--datadir', type=str, default='',
                    help='data directory (default: {:}/<run_name>)'.format(DATA_BASE))
parser.add_argument('-wd', '--workdir', type=str, default='',
                    help='working directory for analysis results (default: ./<run_name>)')
parser.add_argument('--force_renew_png', action='store_true',
                    help='renew pre-existing pngs')
parser.add_argument('-sb', '--step_begin', type=int,
                    help='first step to be analyzed (default: the step after the last halo catalog)')
parser.add_argument('-se', '--step_end', type=int,
                    help='last step to be analyzed (default: the last complete output)')
parser.add_argument('-np', '--n_process', type=int, default=4,
                    help='number of steps processed in parallel in each command (default: 4)')
parser.add_argument('-np_hc', '--n_process_hc', type=int, default=4,
                    help='number of Rockstar runs in parallel (each uses -nm_hc MPI processes; default: 4)')
parser.add_argument('-nm_hc', '--n_mpi_hc', type=int, default=3,
                    help='number of MPI processes for each Rockstar run (>= 3; default: 3)')
parser.add_argument('--max_procs', type=int, default=int(os.getenv("MAX_PROCS", "1")),
                    help='number of commands of a stage executed concurrently (default: 1 or $MAX_PROCS)')
parser.add_argument('-ids', '--halo_ids', type=str, default='1 2 3 4',
                    help='halo ids to be plotted (default: "1 2 3 4"). ids are those of <workdir>/halo_track.dat '
                         '(mass order at its reference step, followed across steps by lib/halo_track.py)')
parser.add_argument('-pvs', '--plot_variables', type=str,
                    default='pDM nT nmetal nyH2 nyHII nH T metal yHII nHproj pStar yH2 metalyH2 J21',
                    help='variables for various_movies.py (radiation: J21 G0 NpLW NpHI Np1 ... Np5)')
parser.add_argument('-wl_halo', type=str, default='003 01 03 1 3 10 100',
                    help='plot widths [kpc] for halos')
parser.add_argument('-wl_sim', type=str, default='10 30 100',
                    help='plot widths [kpc] for the simulation box')
parser.add_argument('-nT_nth', type=float,
                    help='normalization for star-formation threshold curve in nT plane (passed to various_movies.py)')
parser.add_argument('--skip', type=str, default='',
                    help='tasks to be skipped (any of: hc halo sim radial galaxy BH)')
parser.add_argument('--dry_run', action='store_true',
                    help='only print the commands')
args = parser.parse_args()

skip_tasks = args.skip.split()
for task in skip_tasks:
    if task not in ['hc', 'halo', 'sim', 'radial', 'galaxy', 'BH']:
        print("unknown task in --skip: {:}\nexiting...".format(task))
        sys.exit(1)

#--------- initialization ------------#

#workdir
if args.workdir == '':
    workdir = './' + args.run_name
else:
    workdir = args.workdir
workdir = os.path.abspath(os.path.expanduser(workdir))
print("workdir: ", workdir)

#datadir
if args.datadir == '':
    datadir = DATA_BASE + '/' + args.run_name
else:
    datadir = args.datadir
datadir = os.path.abspath(os.path.expanduser(datadir))
print("datadir: ", datadir)

if os.path.realpath(workdir) == os.path.realpath(datadir):
    print("workdir is the same as datadir: analysis/, movie/, ... will be created in the run directory")

#------ 出力形式の確認 ------#
#揃っている出力だけを使う (転送中・書きかけの空の output_XXXXX は除く)
steps = np.array(ramses_compat.complete_steps(datadir), dtype=int)
steps_all = sorted(int(d.rsplit('_', 1)[-1]) for d in glob.glob(datadir + '/output_[0-9]*'))
if len(steps) == 0:
    print("No complete output directory found under {:}\nexiting...".format(datadir))
    sys.exit(1)
steps_incomplete = [s for s in steps_all if s not in steps]
print("steps of complete output directories: ", steps)
if len(steps_incomplete) > 0:
    print("incomplete (ignored) output directories: ", steps_incomplete)

infofile = datadir + "/output_%05d/info_%05d.txt" % (steps[-1], steps[-1])
nvar = ramses_compat.hydro_nvar(infofile)
L0, L1 = ramses_compat.rt_groups(infofile)
group_ids = ramses_compat.rt_group_ids(infofile)
print("format of output_%05d:" % steps[-1])
print("  hydro variables: {:} -> {:}".format(nvar, ramses_compat.hydro_fields(infofile)))
if L0 is not None:
    print("  RT groups [eV]: " + ", ".join(
        "{:d}: {:g}-{:g}".format(i + 1, a, b) for i, (a, b) in enumerate(zip(L0, L1))))
print("  RT group ids: {:}".format(group_ids))
print("  two-tier domain decomposition: {:}".format(ramses_compat.is_two_tier(infofile)))

#---- ハローカタログが存在する最大のステップを取得 ----#
hc_name_rock = "halo_catalogs_rock/catalog/catalog.0.h5"

hc_steps = []
for analysis_dir in glob.glob(workdir + '/analysis/[0-9]*'):
    if os.path.isfile(analysis_dir + '/' + hc_name_rock):
        hc_steps.append(int(analysis_dir.split('/')[-1]))
hc_steps = np.sort(np.array(hc_steps, dtype=int))
hc_step_max = hc_steps.max() if len(hc_steps) > 0 else 0

print("steps with pre-existing halo catalogs: ", hc_steps)
print("hc_step_max: ", hc_step_max)

#---- 今回解析するステップ ----#
steps_sel = steps
if args.step_begin is not None:
    steps_sel = steps_sel[steps_sel >= args.step_begin]
if args.step_end is not None:
    steps_sel = steps_sel[steps_sel <= args.step_end]

#ハローカタログを新たに作るステップ
if args.step_begin is not None:
    steps_new = np.array([s for s in steps_sel if s not in hc_steps], dtype=int)
else:
    steps_new = steps_sel[steps_sel > hc_step_max]

if len(steps_new) > 0:
    print("steps for new halo catalogs: ", steps_new)
else:
    print("no steps for new halo catalogs")

#図を作るステップの範囲
if args.force_renew_png or args.step_begin is not None:
    steps_png = steps_sel
else:
    steps_png = steps_new
if len(steps_png) == 0:
    print("exit because there are no steps for new analysis")
    sys.exit()
step_min = int(steps_png.min())
step_max = int(steps_png.max())
print("steps for new pngs: {:} - {:}".format(step_min, step_max))

#---------------- task queue (stage 1 -> stage 2 -> stage 3) ----------------#
_TASKS = {1: [], 2: [], 3: []}


def queue_command(cmd, stage=3):
    """Queue shell command for later execution in specified stage (default 3)."""
    print("[stage {:}] {:}".format(stage, cmd), flush=True)
    _TASKS.setdefault(stage, []).append(cmd)


def _run_queued_commands():
    """Execute queued commands in stage order with max_procs parallelism."""
    #子プロセスの python3 / mpirun が ytrock のものになるように PATH の先頭に置く
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(PYTHON) + os.pathsep + env.get("PATH", "")
    #図は画面なしで描く: DISPLAY があると画面つきの backend になり、ssh の X 転送が切れた瞬間に
    #描画中のプロセスが "XIO: fatal IO error" で落ちて、その step の残りの図が抜ける
    env.pop("DISPLAY", None)
    env["MPLBACKEND"] = "Agg"
    nfail = 0
    for stage in sorted(_TASKS.keys()):
        cmds = _TASKS[stage]
        if not cmds:
            continue
        print(f"\n[INFO] Stage {stage}: executing {len(cmds)} commands with up to {args.max_procs} concurrent processes.\n", flush=True)
        with ThreadPoolExecutor(max_workers=args.max_procs) as executor:
            future_to_cmd = {executor.submit(subprocess.run, c, shell=True, env=env): c for c in cmds}
            for fut in as_completed(future_to_cmd):
                cmd = future_to_cmd[fut]
                try:
                    completed = fut.result()
                    if completed.returncode != 0:
                        nfail += 1
                        print(f"[ERROR] Command failed (return code={completed.returncode}): {cmd}", file=sys.stderr, flush=True)
                except Exception as exc:
                    nfail += 1
                    print(f"[EXCEPTION] {cmd} generated an exception: {exc}", file=sys.stderr, flush=True)
        print(f"[INFO] Stage {stage} completed.\n", flush=True)
    return nfail


##################################################
#            CALL PYTHON SCRIPTS                 #
##################################################
common = '%s -dd %s' % (workdir, datadir)
step_option = ' -sb {:} -se {:}'.format(step_min, step_max)
plot_option = " -pvs '{:}' -np {:} --no_new_hc".format(args.plot_variables, args.n_process)
if args.nT_nth is not None:
    plot_option += " -nT_nth {:}".format(args.nT_nth)

#------------------ ハローカタログの作成 (stage 1) ---------------#
if len(steps_new) > 0 and 'hc' not in skip_tasks:
    options = '-sb %d -se %d -np %d -nm %d --no_new_png --no_movie' % (
        steps_new.min(), steps_new.max(), args.n_process_hc, args.n_mpi_hc)
    queue_command(PYTHON + ' %s/various_movies.py %s %s' % (lib_path, common, options), stage=1)

#------------------ ハローの追跡表 (stage 2) ---------------#
#workdir/halo_track.dat に新しい step の行を足す (無ければ、カタログのある最後の step を基準にして作る)。
#halo の図は「i 番目に重いハロー」ではなく、この表の番号 i のハローを描く。
n_track = max([int(i) for i in args.halo_ids.split()] + [4])
queue_command(PYTHON + ' %s/halo_track.py %s -n %d' % (lib_path, workdir, n_track), stage=2)

#------------------ 図とムービーの作成 (stage 3) ---------------#
#various_movies for halos
if 'halo' not in skip_tasks:
    for i_halo in args.halo_ids.split():
        options = "-obj halo -id {:}".format(i_halo) + step_option + " -wl '{:}'".format(args.wl_halo) + plot_option
        queue_command(PYTHON + ' %s/various_movies.py %s %s' % (lib_path, common, options))

#various_movies for sim
if 'sim' not in skip_tasks:
    options = "-obj sim" + step_option + " -wl '{:}'".format(args.wl_sim) + plot_option
    queue_command(PYTHON + ' %s/various_movies.py %s %s' % (lib_path, common, options))

#radial_movies for halos
if 'radial' not in skip_tasks:
    for i_halo in args.halo_ids.split():
        options = '-obj halo -id {:} -np {:} -rmin 0.1'.format(i_halo, args.n_process) + step_option
        queue_command(PYTHON + ' %s/radial_movies.py %s %s' % (lib_path, common, options))

#plot_galaxy_evolution for halos
if 'galaxy' not in skip_tasks:
    for i_halo in args.halo_ids.split():
        options = '-id {:} -np {:}'.format(i_halo, args.n_process)
        queue_command(PYTHON + ' %s/time_evolution/plot_galaxy_evolution.py %s %s' % (lib_path, common, options))

#plot_BH_evolution (logsink* が無ければ何もしない)
if 'BH' not in skip_tasks:
    if len(glob.glob(datadir + '/logsink*')) > 0:
        queue_command(PYTHON + ' %s/time_evolution/plot_BH_evolution.py %s' % (lib_path, common))
    else:
        print("no logsink* in datadir -> skip plot_BH_evolution")

#ugvtk (入れ子の一様格子 VTK) は動画にしない。読み込みは lib/ugvtk/ugvtk_load.py を使う。


if __name__ == "__main__":
    if args.dry_run:
        print("\ndry run: nothing executed")
        sys.exit()
    os.makedirs(workdir, exist_ok=True)
    nfail = _run_queued_commands()
    if nfail > 0:
        print("{:} command(s) failed".format(nfail), file=sys.stderr)
        sys.exit(1)

# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   ugvtk (RAMSES が書く入れ子の一様格子 VTK: <datadir>/ugvtk/<prefix>.<nstep>.<level>.vtk)
#   を読み込んで numpy 配列として返す。動画は作らない。
#
#   放射の変数は VTK の中では群番号で Np_bin1[cm-3], Np_bin2[cm-3], ... と書かれている。
#   群の並びはコードによって違う (takashi 版: FUV, LW, HI, HeI, HeII /
#   ks 版: LW, HI, HeI, HeII, FUV) ので、datadir の info_rt_XXXXX.txt から判定して
#   Np_FUV, Np_LW, Np_HI, Np_HeI, Np_HeII という名前でも引けるようにする。
#
# Usage:
#   import sys; sys.path.append('/home/takashi/src/ramses_analysis/lib')
#   from ugvtk import ugvtk_load
#   ugvtk_load.list_sets(datadir)                 # {prefix: {nstep: [level, ...]}}
#   d = ugvtk_load.load(datadir, 'SFC12', nstep=1234)
#   lv = d['levels'][-1]                          # 一番細かい level
#   g = d[lv]                                     # その level のデータ
#   g['x'], g['y'], g['z']                        # セル中心の座標 [pc] (1D, 長さ NI)
#   g['nH'], g['T'], g['yHII'], g['Np_LW'], ...   # (NI, NI, NI) の配列 (添字は x, y, z)
#   g['J21']                                      # LW 群から求めた J21 (snap2d.py と同じ式)
#   d['zred'], d['time']                          # redshift, 時刻 [Myr]
#
#------------------------------------------------------------------------------#

import os
import re
import io
import glob
import contextlib

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.append(os.path.dirname(_here))
import ramses_compat
from ugvtk import ugvtk_util

_FN_RE = re.compile(r"^(?P<prefix>.+)\.(?P<nstep>\d+)\.(?P<level>\d+)\.vtk$")


def list_sets(datadir):
    """ugvtk/ にあるファイルを {prefix: {nstep: [level, ...]}} にまとめて返す"""
    sets = {}
    for fn in glob.glob(os.path.join(datadir, "ugvtk", "*.vtk")):
        m = _FN_RE.match(os.path.basename(fn))
        if m is None:
            continue
        sets.setdefault(m.group("prefix"), {}).setdefault(int(m.group("nstep")), []).append(int(m.group("level")))
    for prefix in sets:
        for nstep in sets[prefix]:
            sets[prefix][nstep].sort()
    return sets


def _latest_info(datadir):
    steps = ramses_compat.complete_steps(datadir)
    if len(steps) == 0:
        # 揃った出力が無くても info_rt だけあれば使う
        infos = sorted(glob.glob(os.path.join(datadir, "output_*", "info_rt_*.txt")))
        if len(infos) == 0:
            return None
        return infos[-1].replace("info_rt_", "info_")
    return os.path.join(datadir, "output_%05d/info_%05d.txt" % (steps[-1], steps[-1]))


def group_ids(datadir):
    """datadir の最新の info_rt から RT 群の名前 -> 番号 の辞書を返す (無ければ ks 版の並び)"""
    info = _latest_info(datadir)
    if info is None:
        return dict(ramses_compat.RT_GROUPS_KS)
    return ramses_compat.rt_group_ids(info)


def G0_factors(datadir):
    """datadir の最新の info_rt から G0 の係数 {群番号: <hnu>/Habing flux} を返す (無ければ空)。

    群の平均エネルギーは最新の出力のものを使う (VTK を書いた時刻のものではない)。
    """
    info = _latest_info(datadir)
    return {} if info is None else ramses_compat.rt_G0_factors(info)


def read_file(fn, ids=None, verbose=False, g0fac=None):
    """VTK ファイル 1 個を読んで辞書を返す。

    キー: 'x','y','z' (セル中心 [pc])、'zred'、'time' [Myr]、および変数。
    変数名は VTK の名前から単位の [..] を外したもの (nH, T, vx, vy, vz, Zmetal, yHI, yH2,
    yHII, yHeI, yHeII, yHeIII, Np_bin1.., phi_grav, rhoDM, rhostar)。
    ids (RT 群の名前 -> 番号) を渡すと Np_<名前> と J21 も入る。
    g0fac (G0_factors の戻り値) を渡すと G0 (5.6-13.6 eV, Habing 単位) も入る。
    """
    if verbose:
        xu, yu, zu, ug, step, time, zred = ugvtk_util.read(fn)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            xu, yu, zu, ug, step, time, zred = ugvtk_util.read(fn)
    g = {"x": xu, "y": yu, "z": zu, "zred": zred, "time": time, "filename": fn}
    for name, arr in ug.items():
        g[name.split("[")[0]] = arr
    if ids is not None:
        for gname, ig in ids.items():
            key = "Np_bin%d" % ig
            if key in g:
                g["Np_" + gname] = g[key]
        if "Np_LW" in g:
            # snap2d.py と同じ換算 (LW 群の平均エネルギー 12.4 eV、幅 2.4 eV)
            cgs_c = 2.99792458e10
            cgs_h = 6.62606876e-27
            g["J21"] = 1e21 * cgs_c / (4 * np.pi) * 12.4 / (2.4 / cgs_h) * g["Np_LW"]
    if g0fac and all("Np_bin%d" % ig in g for ig in g0fac):
        g["G0"] = sum(fac * 2.99792458e10 * g["Np_bin%d" % ig] for ig, fac in g0fac.items())
    return g


def load(datadir, prefix, nstep=None, levels=None, verbose=False):
    """prefix の入れ子一式を読む。

    nstep を省くと一番新しいもの。levels を省くと全 level。
    戻り値: {'prefix','nstep','levels','zred','time','group_ids', level: read_file の辞書, ...}
    """
    sets = list_sets(datadir)
    if prefix not in sets:
        raise FileNotFoundError("no {:}/ugvtk/{:}.*.*.vtk (available prefixes: {:})".format(
            datadir, prefix, sorted(sets.keys())))
    if nstep is None:
        nstep = max(sets[prefix].keys())
    if nstep not in sets[prefix]:
        raise FileNotFoundError("no nstep = {:} for prefix {:} (available: {:})".format(
            nstep, prefix, sorted(sets[prefix].keys())))
    if levels is None:
        levels = sets[prefix][nstep]
    ids = group_ids(datadir)
    g0fac = G0_factors(datadir)
    d = {"prefix": prefix, "nstep": nstep, "levels": list(levels), "group_ids": ids}
    for level in levels:
        fn = os.path.join(datadir, "ugvtk", "%s.%d.%d.vtk" % (prefix, nstep, level))
        d[level] = read_file(fn, ids=ids, verbose=verbose, g0fac=g0fac)
        d["zred"] = d[level]["zred"]
        d["time"] = d[level]["time"]
    return d

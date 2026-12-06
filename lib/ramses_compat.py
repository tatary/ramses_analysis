# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   RAMSES の出力形式の違いを吸収して yt で読むための共通モジュール
#
#   対応する形式:
#     (a) ks 版 (Ramses-FG, patch/ks):
#           hydro 10 変数 + zoom scalar, RT 群は LW, HI, HeI, HeII, FUV の順
#     (b) takashi 版 (~/src/ramses, patch/takashi; sf_fg=.true.):
#           hydro 12 変数 (6 metal, 7-10 ions, 11 zoom scalar, 12 cooling 停止タイマー)
#           RT 群はエネルギーの低い順 (FUV, LW, HI, HeI, HeII)
#           粒子は part_file_descriptor.txt あり (birth_time, metallicity,
#           initial_stellar_mass, stellar_population_mass)
#           two-tier domain decomposition (amr ファイルの ordering が 'hilbert2t')
#
#   RT 群の番号は決め打ちせず、info_rt_XXXXX.txt の groupL0/groupL1 [eV] から
#   判定する (rt_group_ids)。ks 版の出力でも同じ関数がそのまま使える。
#
# Usage:
#   import ramses_compat
#   ds = ramses_compat.load(infofile, fields=FIELDS, extra_particle_fields=EPF)
#   ig = ramses_compat.rt_group_ids(infofile)   # {'FUV':1,'LW':2,'HI':3,'HeI':4,'HeII':5}
#   ds.rt_group_ids も同じ辞書
#
#------------------------------------------------------------------------------#

import os
import re
import glob

import numpy as np

# 粒子 family (pm_commons; sf_fg=.true. のとき。番号は ks と同じ)
FG_FAMILIES = {
    "POPIII": 3,       # 生きている Pop III 星
    "supernova": 4,    # SN 直前
    "dead": 5,         # Pop II の残骸
    "BH": 6,           # Pop III 残骸の BH
    "SFC": 7,          # star-forming cloud (印)
    "PSC": 8,          # post star-forming cloud
    "sink_cloud": 9,   # sink の cloud 粒子 (takashi 版のみ)
}

# ks 版の hydro 変数の並び (最初の 10 個は takashi 版も同じ)
FIELDS_BASE = ["Density",
               "x-velocity", "y-velocity", "z-velocity",
               "Pressure",
               "Metallicity",
               "xHI", "xHII", "xHeII", "xHeIII"]

# RT 群の定義: 名前 -> 下限エネルギー [eV]
_GROUP_L0 = {"FUV": 5.6, "LW": 11.2, "HI": 13.6, "HeI": 24.59, "HeII": 54.42}
# info_rt が読めないときの並び (ks 版)
RT_GROUPS_KS = {"LW": 1, "HI": 2, "HeI": 3, "HeII": 4, "FUV": 5}

_patched = False


#------------------------------------------------------------------------------#
#  yt への patch
#------------------------------------------------------------------------------#
def install_yt_patches():
    """yt の RAMSES フロントエンドに、takashi 版の出力を読むための patch を当てる。

    1. amr ファイルの ordering レコード 'hilbert2t' (two-tier) を 'hilbert' として読む
       (レコードの並びは 'hilbert' と同じ。yt >= 4.4 は未知の ordering でエラーにする)
    2. part_file_descriptor.txt の birth_time を particle_birth_epoch という名前で読む
       (particle_birth_time という名前だと yt が conformal time とみなして変換して
       しまう。rt_star=.true. では proper time が入っているので生の値が欲しい)
    何度呼んでもよい。
    """
    global _patched
    if _patched:
        return
    import yt.frontends.ramses.data_structures as rds
    import yt.frontends.ramses.particle_handlers as rph

    # 1. hilbert2t
    _FortranFile = rds.fpu

    class _FortranFile2t(_FortranFile):
        def read_vector(self, dtype):
            v = _FortranFile.read_vector(self, dtype)
            if dtype == "c":
                try:
                    s = b"".join(bytes(_) for _ in v).strip()
                except Exception:
                    return v
                if s == b"hilbert2t":
                    w = np.array(list("hilbert".ljust(len(v))), dtype="S1")
                    return w
            return v

    try:
        rds.fpu = _FortranFile2t
    except Exception as e:   # サブクラス化できない yt の版
        print("ramses_compat: cannot patch FortranFile ({:})".format(e))

    # 2. birth_time -> particle_birth_epoch
    _orig = rph._read_part_binary_file_descriptor

    def _read_part_binary_file_descriptor(fname):
        fields = _orig(fname)
        rename = {"particle_birth_time": "particle_birth_epoch",
                  "particle_level": "particle_refinement_level"}
        return [(rename.get(name, name), dtype) for name, dtype in fields]

    rph._read_part_binary_file_descriptor = _read_part_binary_file_descriptor

    # 3. yt.load に fields= を渡すと RT の変数にも hydro の名前が付いてしまう
    #    (RTFieldFileHandler.detect_fields が ds._fields_in_file をそのまま使う)。
    #    RT 側は descriptor / 既定の Photon_density_N で名前を付けさせる。
    import yt.frontends.ramses.field_handlers as rfh
    _orig_detect = rfh.RTFieldFileHandler.detect_fields.__func__

    def _detect_fields(cls, ds):
        saved = ds._fields_in_file
        ds._fields_in_file = None
        try:
            return _orig_detect(cls, ds)
        finally:
            ds._fields_in_file = saved

    rfh.RTFieldFileHandler.detect_fields = classmethod(_detect_fields)

    _patched = True


#------------------------------------------------------------------------------#
#  出力ディレクトリの形式を調べる関数
#------------------------------------------------------------------------------#
def _outdir_step(infofile):
    infofile = os.path.abspath(os.path.expanduser(infofile))
    outdir = os.path.dirname(infofile)
    step = int(re.search(r"info_(\d+)\.txt$", infofile).group(1))
    return outdir, step


def hydro_nvar(infofile):
    """hydro_file_descriptor.txt から hydro 変数の個数を返す (無ければ None)"""
    outdir, step = _outdir_step(infofile)
    fn = os.path.join(outdir, "hydro_file_descriptor.txt")
    if not os.path.isfile(fn):
        return None
    n = 0
    with open(fn) as f:
        for line in f:
            if line.lstrip().startswith("#"):
                continue
            if re.match(r"\s*\d+\s*,", line) or re.match(r"\s*variable\s*#", line):
                n += 1
    return n if n > 0 else None


def hydro_fields(infofile, fields=None):
    """yt.load の fields= に渡す hydro 変数名のリストを返す。

    最初の 10 個は fields (既定 FIELDS_BASE)、それ以降は var10, var11, ... とする
    (yt が名前の無い変数に付ける名前と同じ; 11 番目 = var10 が zoom scalar)。
    """
    if fields is None:
        fields = FIELDS_BASE
    fields = list(fields)
    nvar = hydro_nvar(infofile)
    if nvar is None:
        return fields
    if nvar < len(fields):
        return fields[:nvar]
    return fields + ["var%d" % i for i in range(len(fields), nvar)]


def rt_groups(infofile):
    """info_rt_XXXXX.txt から群のエネルギー範囲を読む。

    Returns: (groupL0, groupL1)  [eV] の list の組。読めなければ (None, None)
    """
    outdir, step = _outdir_step(infofile)
    fn = os.path.join(outdir, "info_rt_%05d.txt" % step)
    if not os.path.isfile(fn):
        return None, None
    L0 = L1 = None
    with open(fn) as f:
        for line in f:
            if "groupL0" in line and "=" in line:
                L0 = [float(x) for x in line.split("=")[1].split()]
            elif "groupL1" in line and "=" in line:
                L1 = [float(x) for x in line.split("=")[1].split()]
    return L0, L1


def rt_group_egy(infofile):
    """info_rt_XXXXX.txt から各群の平均光子エネルギー egy [eV] の list を読む (群 1 から順)。

    読めなければ None。egy は星のスペクトルに合わせて計算中に更新されるので出力ごとに違う。
    """
    outdir, step = _outdir_step(infofile)
    fn = os.path.join(outdir, "info_rt_%05d.txt" % step)
    if not os.path.isfile(fn):
        return None
    egy = []
    with open(fn) as f:
        for line in f:
            if line.split("[")[0].strip() == "egy" and "=" in line:
                egy.append(float(line.split("=")[1].split()[0]))
    return egy if len(egy) > 0 else None


# Habing flux [erg cm-2 s-1] (RAMSES の光電加熱の G0 と同じ規格化)
HABING_FLUX = 1.6e-3
_EV_ERG = 1.602176634e-12


def rt_G0_factors(infofile):
    """G0 = sum_i fac[i] * (群 i の光子フラックス c*Np [cm-2 s-1]) となる {群番号: fac} を返す。

    RAMSES (rt_cooling_module, PEH_all_FUV) と同じ定義: 5.4 < egy <= 13.6 eV の群
    (FUV と LW) のエネルギーフラックスの和を Habing flux 1.6e-3 erg cm-2 s-1 で割る。
    egy が読めなければ空の辞書。
    """
    egy = rt_group_egy(infofile)
    if egy is None:
        return {}
    return {i + 1: e * _EV_ERG / HABING_FLUX for i, e in enumerate(egy) if 5.4 < e <= 13.6}


def rt_group_ids(infofile, verbose=False):
    """RT 群の名前 -> 群番号 (1 始まり; yt の Photon_density_N の N) の辞書を返す。

    名前は 'FUV' (5.6-11.2 eV), 'LW' (11.2-13.6), 'HI' (13.6-24.59),
    'HeI' (24.59-54.42), 'HeII' (54.42-)。該当する群が無い名前は辞書に入らない。
    info_rt に groupL0 が無ければ ks 版の並び (LW, HI, HeI, HeII, FUV) を返す。
    """
    L0, L1 = rt_groups(infofile)
    if L0 is None:
        if verbose:
            print("ramses_compat: no group energies in info_rt -> assume ks order", RT_GROUPS_KS)
        return dict(RT_GROUPS_KS)
    ids = {}
    for name, e0 in _GROUP_L0.items():
        for i, x in enumerate(L0):
            if abs(x - e0) < 0.02 * e0:
                ids[name] = i + 1
                break
    if verbose:
        print("ramses_compat: RT groups (L0 [eV] = {:}) -> {:}".format(L0, ids))
    return ids


def is_two_tier(infofile):
    """two-tier domain decomposition の出力かどうか"""
    outdir, step = _outdir_step(infofile)
    return os.path.isfile(os.path.join(outdir, "info_twotier_%05d.txt" % step))


def is_complete_output(outdir):
    """出力ディレクトリが揃っているか (空のディレクトリや書きかけを除くための判定)。

    info ファイルがあり、amr/hydro/part ファイルが ncpu 個ずつあれば True
    (DM-only の出力では hydro は無くてもよい)。
    """
    m = re.search(r"output_(\d+)/?$", outdir)
    if m is None:
        return False
    step = int(m.group(1))
    info = os.path.join(outdir, "info_%05d.txt" % step)
    if not os.path.isfile(info):
        return False
    ncpu = None
    with open(info) as f:
        for line in f:
            if line.startswith("ncpu"):
                ncpu = int(line.split("=")[1])
                break
    if ncpu is None:
        return False
    for kind in ["amr", "part"]:
        if len(glob.glob(os.path.join(outdir, "%s_%05d.out*" % (kind, step)))) != ncpu:
            return False
    nhydro = len(glob.glob(os.path.join(outdir, "hydro_%05d.out*" % step)))
    if nhydro not in (0, ncpu):
        return False
    return True


#------------------------------------------------------------------------------#
#  読み込み
#------------------------------------------------------------------------------#
def add_family_filters(ds):
    """sf_fg の粒子 family (POPIII, supernova, dead, BH, SFC, PSC, sink_cloud) を
    particle type として登録する (既にあるものはそのまま)。"""
    from yt.data_objects.particle_filters import add_particle_filter

    if ("io", "particle_family") not in ds.field_list:
        return

    def make(val):
        def _filter(pfilter, data):
            return data[(pfilter.filtered_type, "particle_family")] == val
        return _filter

    for name, val in FG_FAMILIES.items():
        if name in ds.particle_types:
            continue
        add_particle_filter(name, function=make(val), filtered_type="io",
                            requires=["particle_family"])
        ds.add_particle_filter(name)


def load(infofile, fields=None, extra_particle_fields=None, verbose=True, **kwargs):
    """yt.load の置き換え。形式の違いを吸収した dataset を返す。

    - hydro 変数: fields (既定 FIELDS_BASE) に、ファイルにある残りの変数を var10, ... として足す
    - 粒子: descriptor があればそれに従う (birth_time は particle_birth_epoch = 生の値)。
      無ければ extra_particle_fields を使う (ks 版)
    - two-tier の出力では yt の Hilbert key による domain の絞り込みを切る
      (info の DOMAIN 表は粗い層と細かい層の区間の hull なので、yt の絞り込みは
      細かい level のデータを取りこぼす)
    - family 3-9 の particle type を登録する
    - ds.rt_group_ids に RT 群の名前 -> 番号 の辞書を入れる
    """
    import yt
    install_yt_patches()

    infofile = os.path.abspath(os.path.expanduser(infofile))
    outdir, step = _outdir_step(infofile)

    has_hydro = len(glob.glob(os.path.join(outdir, "hydro_%05d.out*" % step))) > 0
    if has_hydro:
        kwargs["fields"] = hydro_fields(infofile, fields)
    if extra_particle_fields is not None:
        kwargs["extra_particle_fields"] = extra_particle_fields

    ds = yt.load(infofile, **kwargs)

    two_tier = is_two_tier(infofile)
    if two_tier:
        # use_fast_hilbert (RAMSESIndex._identify_base_chunk) を無効にする
        ds.parameters["ordering type"] = "hilbert2t"

    ds.index
    add_family_filters(ds)

    ds.rt_group_ids = rt_group_ids(infofile)
    ds.rt_G0_factors = rt_G0_factors(infofile)
    ds.is_two_tier = two_tier

    if verbose:
        try:
            import yt as _yt
            is_root = _yt.is_root()
        except Exception:
            is_root = True
        if is_root:
            print("ramses_compat: nvar = {:}, two_tier = {:}, RT groups = {:}".format(
                hydro_nvar(infofile), two_tier, ds.rt_group_ids), flush=True)
    return ds


#------------------------------------------------------------------------------#
#  Rockstar のハローカタログ
#------------------------------------------------------------------------------#
def load_rockstar(fn, **kwargs):
    """Rockstar の binary (halos_0.0.bin) を yt で読む。

    rockstar-galaxies の halo 構造体 (format_revision 1, 288 bytes; 末尾に
    type, sm, gas, bh, peak_density, av_density) は yt が format_revision 2 として
    持っている構造体と同じ大きさなので、ファイルの大きさから判定して読み替える
    (そのままだと "File size ... does not match expected size" で落ちる)。
    """
    import struct
    import yt
    from yt.frontends.rockstar import definitions as rdef

    with open(fn, "rb") as f:
        b = f.read(256)
    nhalo, npart = struct.unpack_from("<qq", b, 64)
    rev, = struct.unpack_from("<i", b, 96)
    if nhalo > 0:
        size_halo = (os.path.getsize(fn) - 256 - 8 * npart) // nhalo
        if rev in rdef.halo_dts and rdef.halo_dts[rev].itemsize != size_halo:
            for rev2, dt in list(rdef.halo_dts.items()):
                if dt.itemsize == size_halo:
                    print("ramses_compat: rockstar halo struct = {:} bytes -> read format_revision {:} as {:}".format(
                        size_halo, rev, rev2), flush=True)
                    rdef.halo_dts[rev] = dt
                    break
    return yt.load(fn, **kwargs)


#------------------------------------------------------------------------------#
#  その他
#------------------------------------------------------------------------------#
def complete_steps(datadir):
    """datadir にある揃った出力 (is_complete_output) の step 番号を昇順で返す"""
    steps = []
    for d in glob.glob(os.path.join(datadir, "output_[0-9]*")):
        if is_complete_output(d):
            steps.append(int(d.rsplit("_", 1)[-1]))
    return sorted(steps)


def read_cosmology(datadir):
    """datadir の info ファイルから (omega_m, omega_l, h) を読む。読めなければ None"""
    steps = complete_steps(datadir)
    if len(steps) == 0:
        return None
    step = steps[-1]
    vals = {}
    with open(os.path.join(datadir, "output_%05d/info_%05d.txt" % (step, step))) as f:
        for line in f:
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() in ("H0", "omega_m", "omega_l"):
                vals[key.strip()] = float(val)
    if len(vals) != 3:
        return None
    return vals["omega_m"], vals["omega_l"], vals["H0"] / 100.


def merge_halo_catalogs(files, outname):
    """yt の halo catalog (HDF5) を 1 つのファイルにまとめる。

    MPI 並列で HaloCatalog.create(save_halos=True) を呼ぶと、ハローが rank ごとの
    ファイル (halos_0.0.h5, halos_0.1.h5, ...) に分かれて保存される (Rockstar では
    rank 0 のファイルは空)。図を作る側は catalog.0.h5 の 1 ファイルだけを読むので、
    全部をつないだものを書く。戻り値はハローの総数。
    """
    import h5py
    files = sorted(files)
    data = {}
    dattrs = {}
    fattrs = None
    for fn in files:
        with h5py.File(fn, "r") as f:
            if fattrs is None:
                fattrs = dict(f.attrs)
            for key, dset in f.items():
                if not isinstance(dset, h5py.Dataset):
                    continue
                data.setdefault(key, []).append(dset[()])
                dattrs.setdefault(key, dict(dset.attrs))
    nhalo = 0
    tmpname = outname + ".tmp"
    with h5py.File(tmpname, "w") as f:
        for key, val in fattrs.items():
            f.attrs[key] = val
        for key, arrs in data.items():
            arr = np.concatenate(arrs)
            nhalo = len(arr)
            dset = f.create_dataset(key, data=arr)
            for k, v in dattrs[key].items():
                dset.attrs[k] = v
        for key in ("num_halos", "num_elements"):
            f.attrs[key] = np.int64(nhalo)
    os.replace(tmpname, outname)
    return nhalo

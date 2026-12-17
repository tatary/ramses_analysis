#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ハローに固定の番号を付けて step をまたいで追う。

  python halo_track.py WORKDIR                 # 追跡表を作る / 新しい step の分を足す
  python halo_track.py WORKDIR --ref_step 24   # 表を新しく作るときの基準 step (既定: カタログのある最後の step)
  python halo_track.py WORKDIR --dry_run       # 表示だけ (書かない)

「i 番目に重いハロー」は質量の近いハローがあると step ごとに別のハローを指すので、
基準 step で重い順に付けた番号 (1..N) を、ハローカタログの位置と速度で前後の step へつないでおく。
表は WORKDIR/halo_track.dat。一度書いた行は変えない (新しい step の行を足すだけ) ので、
新しい出力が来ても過去の図を作り直す必要はない。表を作り直すときはファイルを消す。

つなぎ方 (step s のハロー h から隣の step s' へ):
  - 候補: s' のハローで質量が h の MLO 倍から MHI 倍のもの (時間を遡るときは逆数)。
  - 距離: d = |x' - x - (v + v')/2 * (t' - t)| (箱の周期を考慮)。d < DMAX * R (R = max(Rvir, Rvir')) の候補に
    点数 (d/R)^2 + ln(M'/M)^2 を付け、点数の小さい組を先に決める (1 つの候補は 1 つの番号だけ)。
    質量を点数に入れるのは、Rockstar が同じ場所に小さいハロー (中心核) を別に出すことがあるため。
  - 未来へつなぐときは、「より重く、かつ予想位置により近い」候補が別にある候補を先に外す (2026-12-17)。
    合体で質量が数倍になった step では、点数だけだと質量比の近い中心核 (0.5 倍) が、同じ場所の合体後のハロー
    (2.8 倍) に勝ってしまう (M1e10_in_M5e11 の step 28、halo 4)。接近した 2 つのハローが 1 つになった step では
    両方が同じ候補を指すので、下の規則で合体になる。過去へつなぐときは変えていない。
  - 未来へ: いちばん近い候補を別の番号が取っていたら合体とみなす。番号の小さい方が合体後のハローを
    引き継ぎ、大きい方はそこで終わる (空いた番号は補充しない)。候補が無いときもそこで終わる。
  - 過去へ: 候補が無くなった step より前にはその番号は無い。

図を作るスクリプトは select() で (step, 番号) からカタログ内の位置を得る。表が無ければ従来どおり質量の順位。
"""
import os
import sys
import glob
import argparse

import numpy as np

TRACK_NAME = 'halo_track.dat'
HC_NAME = 'analysis/%05d/halo_catalogs_rock/catalog/catalog.0.h5'
MSUN_KG = 1.98841586e30
KPC_M = 3.085677580962325e19
MPC_M = 3.085677580962325e22

# つなぐときの条件 (未来へ進むときの値。遡るときは質量の範囲を逆数にする)
MLO, MHI = 0.3, 5.0
DMAX = 3.0


# ---------------------------------------------------------------- 表の読み書き
def track_file(workdir):
    return os.path.join(workdir, TRACK_NAME)


def read_track(workdir):
    """{(step, id): dict(pid, mass, pos, rvir)}, {id: (step, 理由)} (終わった番号), 基準 step。表が無ければ None。"""
    fn = track_file(workdir)
    if not os.path.isfile(fn):
        return None
    rows, ended, ref = {}, {}, None
    with open(fn) as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            if w[0] == '#':
                if len(w) >= 3 and w[1] == 'ref_step':
                    ref = int(w[2])
                elif len(w) >= 5 and w[1] == 'end':        # end ID STEP 理由...
                    ended[int(w[2])] = (int(w[3]), ' '.join(w[4:]))
                continue
            rows[(int(w[0]), int(w[1]))] = dict(pid=int(w[2]), mass=float(w[3]),
                                                pos=np.array([float(x) for x in w[4:7]]), rvir=float(w[7]))
    return rows, ended, ref


def select(workdir, step, i_obj, masses_msun, pids):
    """(step, 番号 i_obj) のハローの、カタログ配列の中の index。

    masses_msun, pids: そのスクリプトが読んだカタログの質量 [Msun] と particle_identifier。
    表が無ければ質量が i_obj 番目のもの (従来どおり)。表にその番号が無い step では None。
    """
    masses = np.asarray(masses_msun, dtype=float)
    track = read_track(workdir)
    if track is None:
        if i_obj > len(masses):
            return None
        return int(np.argsort(masses)[-i_obj])
    row = track[0].get((int(step), int(i_obj)))
    if row is None:
        return None
    hit = np.where(np.asarray(pids).astype(np.int64) == row['pid'])[0]
    if len(hit) != 1 or abs(masses[hit[0]] / row['mass'] - 1.0) > 1e-3:
        raise RuntimeError('%s does not match the halo catalog of step %d (halo %d): '
                           'the catalog was remade? remove the file and run halo_track.py again'
                           % (track_file(workdir), int(step), int(i_obj)))
    return int(hit[0])


# ---------------------------------------------------------------- カタログ
def read_catalog(workdir, step):
    """位置は箱の長さを 1 とした共動座標、速度は 箱の長さ/秒 (その時刻の物理的な箱の長さで割ったもの)。"""
    import h5py
    with h5py.File(os.path.join(workdir, HC_NAME % step), 'r') as f:
        a = f.attrs
        box = float(a['box_size']) * float(a['scale']) / float(a['h0']) * MPC_M   # 物理的な箱の長さ [m]
        cat = dict(step=step, t=float(a['current_time']), zred=float(a['current_redshift']), box=box,
                   pid=f['particle_identifier'][:].astype(np.int64),
                   mass=f['particle_mass'][:] / MSUN_KG,
                   pos=np.c_[f['particle_position_x'][:], f['particle_position_y'][:], f['particle_position_z'][:]] / box,
                   vel=np.c_[f['particle_velocity_x'][:], f['particle_velocity_y'][:], f['particle_velocity_z'][:]] / box,
                   rvir=f['virial_radius'][:] / box)
    return cat


def catalog_steps(workdir):
    steps = []
    for d in glob.glob(os.path.join(workdir, 'analysis', '[0-9]*')):
        s = int(os.path.basename(d))
        if os.path.isfile(os.path.join(workdir, HC_NAME % s)):
            steps.append(s)
    return sorted(steps)


# ---------------------------------------------------------------- つなぐ
def link(cat0, idx0, cat1):
    """cat0 のハロー idx0 = {番号: index} を cat1 へつなぐ。{番号: index}, {番号: 理由} を返す。"""
    dt = cat1['t'] - cat0['t']
    lo, hi = (MLO, MHI) if dt > 0 else (1.0 / MHI, 1.0 / MLO)
    pairs, best = [], {}
    for k, i in idx0.items():
        m = cat0['mass'][i]
        cand = np.where((cat1['mass'] >= lo * m) & (cat1['mass'] <= hi * m))[0]
        if len(cand) == 0:
            continue
        dx = cat1['pos'][cand] - cat0['pos'][i] - 0.5 * (cat0['vel'][i] + cat1['vel'][cand]) * dt
        dx -= np.round(dx)
        d = np.sqrt((dx ** 2).sum(axis=1))
        r = np.maximum(cat0['rvir'][i], cat1['rvir'][cand])
        ok = d < DMAX * r
        score = (d / r) ** 2 + np.log(cat1['mass'][cand] / m) ** 2
        if dt > 0:
            # 重くて近い候補が別にあるものは外す (中心核ではなく合体後のハローを追う)
            mc = cat1['mass'][cand]
            for a in np.where(ok)[0]:
                if np.any(ok & (mc > mc[a]) & (d < d[a])):
                    ok[a] = False
        for j, sj in zip(cand[ok], score[ok]):
            pairs.append((sj, k, int(j)))
        if ok.any():
            best[k] = int(cand[ok][np.argmin(score[ok])])
    idx1, owner = {}, {}
    for sj, k, j in sorted(pairs):
        if k in idx1 or j in owner:
            continue
        idx1[k], owner[j] = j, k
    why = {}
    for k in sorted(idx0):
        if k in idx1:
            continue
        if k not in best:
            why[k] = 'no halo found'
            continue
        o = owner[best[k]]
        if dt > 0 and k < o and best.get(o) == best[k]:
            # 合体: 番号の小さい方が引き継ぐ
            idx1[k] = best[k]
            del idx1[o]
            owner[best[k]] = k
            why[o] = 'merged into halo %d' % k
        else:
            why[k] = ('merged into halo %d' % o) if dt > 0 else 'no halo found'
    return idx1, why


def fmt_row(cat, k, i):
    return '%5d %3d %10d %13.6e %.10f %.10f %.10f %11.4e %9.4f' % (
        cat['step'], k, cat['pid'][i], cat['mass'][i], cat['pos'][i, 0], cat['pos'][i, 1], cat['pos'][i, 2],
        cat['rvir'][i] * cat['box'] / KPC_M, cat['zred'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('workdir')
    ap.add_argument('-n', '--n_halo', type=int, default=4, help='number of halos to follow (default: 4)')
    ap.add_argument('--ref_step', type=int, help='step at which the ids are given in mass order (new table only)')
    ap.add_argument('--dry_run', action='store_true', help='print only')
    args = ap.parse_args()
    workdir = os.path.abspath(os.path.expanduser(args.workdir))
    steps = catalog_steps(workdir)
    if not steps:
        sys.exit('no halo catalog under ' + workdir)

    old = read_track(workdir)
    lines, ends = [], []
    if old is None:
        ref = args.ref_step if args.ref_step is not None else steps[-1]
        if ref not in steps:
            sys.exit('no halo catalog for the reference step %d' % ref)
        cat = read_catalog(workdir, ref)
        order = np.argsort(cat['mass'])[::-1][:args.n_halo]
        idx_ref = {k + 1: int(i) for k, i in enumerate(order)}
        back = []
        cat0, idx0 = cat, dict(idx_ref)
        for s in [x for x in steps if x < ref][::-1]:          # 過去へ
            if not idx0:
                break
            cat1 = read_catalog(workdir, s)
            idx1, _ = link(cat0, idx0, cat1)
            back.append([fmt_row(cat1, k, idx1[k]) for k in sorted(idx1)])
            cat0, idx0 = cat1, idx1
        for rows in back[::-1]:
            lines += rows
        lines += [fmt_row(cat, k, idx_ref[k]) for k in sorted(idx_ref)]
        cat0, idx0, todo = cat, idx_ref, [x for x in steps if x > ref]
        header = ['# halos followed across steps (halo_track.py). rows are never changed, only appended',
                  '# ref_step %d' % ref,
                  '# step id   catalog_id     Mvir[Msun]  x y z [box length]  Rvir[kpc]     zred']
    else:
        rows, ended, ref = old
        last = max(s for s, _ in rows)
        if last not in steps:
            sys.exit('halo catalog of step %d (last step in %s) is missing' % (last, track_file(workdir)))
        cat0 = read_catalog(workdir, last)
        idx0 = {}
        for (s, k), r in rows.items():
            if s != last or k in ended:
                continue
            hit = np.where(cat0['pid'] == r['pid'])[0]
            if len(hit) != 1 or abs(cat0['mass'][hit[0]] / r['mass'] - 1.0) > 1e-3:
                sys.exit('%s does not match the halo catalog of step %d: remove it to start over'
                         % (track_file(workdir), last))
            idx0[k] = int(hit[0])
        todo = [x for x in steps if x > last]
        header = []
        print('%s: ref_step %s, last step %d, halos alive %s' % (track_file(workdir), ref, last, sorted(idx0)))

    for s in todo:                                             # 未来へ
        if not idx0:
            break
        cat1 = read_catalog(workdir, s)
        idx1, why = link(cat0, idx0, cat1)
        for k in sorted(why):
            ends.append('# end %d %d %s' % (k, s, why[k]))
        lines += [fmt_row(cat1, k, idx1[k]) for k in sorted(idx1)]
        cat0, idx0 = cat1, idx1

    for x in header + lines + ends:
        print(x)
    if not lines and not ends:
        print('nothing to add')
        return
    if args.dry_run:
        print('dry run: nothing written')
        return
    with open(track_file(workdir), 'a') as f:
        f.write(''.join(x + '\n' for x in header + lines + ends))
    print('written: ' + track_file(workdir))


if __name__ == '__main__':
    main()

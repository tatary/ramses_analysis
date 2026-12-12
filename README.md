# ramses_analysis

`~/src/ramses` (patch/takashi, `sf_fg=.true.`) で走らせた zoom-in RHD 計算の解析スクリプト。
杉村さんの Ramses-FG (ks 版) 用ライブラリ (`smbh/tutorial/python/lib`) から使っているものだけを取り出し、
出力形式の違いを `lib/ramses_compat.py` で吸収している。最初の commit が ks 版そのまま、以降が変更。

## 使い方

```bash
conda activate ytrock
cd ~/synology2/smbh/analysis                       # 結果を置く場所 (この下に <run_name>/ ができる)
python ~/src/ramses_analysis/update_analysis.py M1e10_in_M5e11 --dry_run   # 実行内容の確認
nohup python ~/src/ramses_analysis/update_analysis.py M1e10_in_M5e11 -np 4 > M1e10_in_M5e11.log 2>&1 &
```

- データは `/home/takashi/synology2/smbh/<run_name>` から読む (`-dd` で変更)、結果は `./<run_name>` (`-wd` で変更)。
- ハローカタログ (`analysis/NNNNN/halo_catalogs_rock/catalog/catalog.0.h5`) がまだ無い step だけを処理する。
  中身が揃っていない `output_NNNNN` (転送中の空ディレクトリなど) は無視する。
- stage 1: Rockstar のハローカタログ。stage 2: ハローの追跡表。stage 3: halo / sim の図と動画、radial profile、halo の時間発展、BH の時間発展。
- halo1..halo4 は「その step で i 番目に重いハロー」ではなく、追跡表 `<run_name>/halo_track.dat` の番号 i のハロー。
  質量の近いハローがあると順位は step ごとに入れ替わるので、基準 step (表を作ったときの最後の step) で重い順に付けた番号を、
  カタログの位置・速度・質量で前後の step へつないである (`lib/halo_track.py`; 合体したら番号の小さい方が引き継ぐ)。
  表の行は足すだけで変えないので、新しい出力が来ても過去の図は作り直さない。表が無いランでは従来どおり質量の順位。
  番号を付け直すときは表と halo の図を消して作り直す (`-sb 1 --skip hc`)。
- sim は箱の中心を中心にした図 (既定の幅 10, 30, 100 kpc)。
- `-sb/-se` で範囲指定、`--force_renew_png` で作り直し、`--skip "radial galaxy"` でタスクを省く、
  `-pvs` で変数 (放射は `J21 G0 NpLW NpHI Np1..Np5`)、`-wl_halo/-wl_sim` で図の幅 [kpc]。
- `conda run -n ytrock ...` で呼ぶときは `--no-capture-output` を付ける (付けないと終了まで出力が見えない)。

結果: `<run_name>/analysis/NNNNN/{halo1,...,halo4,sim}/*.png`, `<run_name>/movie/`, `<run_name>/time_evolution/`。

## 形式の違い (lib/ramses_compat.py)

| | ks 版 | takashi 版 |
|---|---|---|
| RT 群 | LW, HI, HeI, HeII, FUV | FUV, LW, HI, HeI, HeII (エネルギーの低い順) |
| hydro 変数 | 10 + zoom scalar | 12 (11 = zoom scalar `var10`, 12 = cooling 停止タイマー `var11`) |
| 粒子 | 追加 4 変数 (descriptor なし) | descriptor あり (`birth_time`, `metallicity`, `initial_stellar_mass`, `stellar_population_mass`) |
| 分割 | 単一 (ks 本番は two-tier) | two-tier (`hilbert2t`) |

- RT 群の番号は決め打ちせず `info_rt_NNNNN.txt` の `groupL0` [eV] から判定する
  (`ramses_compat.rt_group_ids(infofile)` → `{'FUV':1,'LW':2,'HI':3,'HeI':4,'HeII':5}`; `ds.rt_group_ids` も同じ)。
- 読み込みは `ds = ramses_compat.load(infofile)` (yt.load の置き換え)。yt 4.4 に対する次の回避を含む:
  - amr ファイルの ordering `hilbert2t` を読めるようにする。
  - two-tier の出力では yt の Hilbert key による domain の絞り込みを切る。切らないと球や箱の選択で
    細かい level のセルと粒子を黙って取りこぼす (info の DOMAIN 表が 2 層の区間の hull のため)。
  - `fields=` を渡すと RT 変数に hydro の名前が付く不具合の回避。
  - 粒子の `birth_time` を生の値 `particle_birth_epoch` として読む (yt に conformal time として変換させない)。
  - family 3-9 を particle type `POPIII, supernova, dead, BH, SFC, PSC, sink_cloud` として登録。
- 放射の強度: `J21` は LW 群 (11.2-13.6 eV) の平均強度 [1e-21 erg/s/cm2/Hz/sr] (平均 12.4 eV、幅 2.4 eV の決め打ち)。
  `G0` は平均エネルギーが 5.4-13.6 eV の群 (FUV + LW) のエネルギーフラックスの和を Habing flux 1.6e-3 erg/cm2/s で割ったもの。
  RAMSES の光電加熱 (`PEH_all_FUV`) の G0 と同じ定義で、群の平均エネルギーは `info_rt` の `egy` を使う
  (`ramses_compat.rt_G0_factors(infofile)`、`ds.rt_G0_factors`)。
- `ramses_compat.load_rockstar(fn)`: rockstar-galaxies の halo 構造体 (288 bytes) を yt に読ませる。
- `ramses_compat.merge_halo_catalogs(...)`: MPI 実行で rank ごとに分かれた halo catalog を 1 つにまとめる。

## ugvtk (入れ子の一様格子 VTK)

動画は作らない。読み込みだけ:

```python
import sys; sys.path.append('/home/takashi/src/ramses_analysis/lib')
from ugvtk import ugvtk_load
ugvtk_load.list_sets(datadir)                  # {prefix: {nstep: [level, ...]}}
d = ugvtk_load.load(datadir, 'SFC12_1.0Myr')   # nstep 省略で最新
g = d[d['levels'][-1]]                         # 一番細かい level
g['x'], g['nH'], g['T'], g['Np_LW'], g['J21'], g['G0']  # 座標 [pc] と (NI,NI,NI) の配列
```

VTK の中の放射は `Np_bin1..` と群番号で書かれているので、`info_rt` から判定した名前 (`Np_FUV`, `Np_LW`, ...) を付ける。
ks 版ランの実データ (`4sigmaM10/pop2_compare/C_eps1`, `5sigmaM5e10`) で読めることを確認済み (2026-12-06)。
takashi 版のコードが書いた VTK は未確認 (現行のランにまだ `ugvtk/` が無い)。

## 元のライブラリから直した点 (形式以外)

- `radial_plots.py`: `-rmax`/`-rmin` の条件が逆で常に箱の境界までの球を取っていた → 既定 10 kpc が効くように。
  `quantities.total_mass()` が yt 4.4 で落ちるので直接足す。
- `radial_movies.py`: ライブラリの場所を自分のディレクトリから決める。
- `plot_galaxy_evolution.py`: 子プロセスが落ちると親が永久に待つ → その step を飛ばして続行。
- `plot_BH_evolution.py`: 宇宙論パラメータを info ファイルから読む (元は h=0.7, Ωm=0.27 の決め打ち)。
- `make_halo_catalog.py`: MPI 実行で空の rank 0 のファイルだけを `catalog.0.h5` にしていた → 全 rank 分をまとめる。
- unyt の `input_units=` キーワードを位置引数に。

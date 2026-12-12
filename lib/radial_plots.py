# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   1Dプロットを作成
#   (various_plots.pyをできるだけ流用)
#
# Example:
#  - 全領域のプロット
#    python radial_plots.py workdir -dd datadir -step 1 -rmin 1 -rmax 1e3
#  - ハロー周辺のプロット
#    python radial_plots.py workdir -dd datadir -step 1 -obj halo -rmin 1 -rmax 1e3
#  - 星周辺のプロット
#    python radial_plots.py workdir -dd datadir -step 1 -obj star -rmin 1 -rmax 1e3
#
# Input:
#      workdir: working directory
#      -step step: プロットするデータのステップ数 
#      -dd datadir: data directory (assumed to be the same as workdir in default)
#      -obj object_type: object type (halo or star)
#      -id object_id: object id (mass order for halo; birth redshift order for star)
#
#------------------------------------------------------------------------------#


#---------------------------------------------------#
#        environment dependent configuration        #
#---------------------------------------------------#
#
from socket import gethostname
#
# ホスト名から環境を推定
#
hostname=gethostname()
print ("hostname = "+hostname, flush=True)

#
#draco
#
if 'draco' in hostname: #dracoという文字列がhostnameに含まれれば
    print ("\n*** configuration for draco used ***\n", flush=True)
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '~/local/bin/python'
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
#
#an
#
elif 'an' in hostname: #anという文字列がhostnameに含まれれば
    print ("\n*** configuration for an used ***\n", flush=True)
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '/opt/local/Anaconda/anaconda2/bin/python'
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
#
#その他 (MBPを想定)
#
else:
    print ("\n*** configuration for MBP or others used ***\n", flush=True)
    DWARFDIR = '~/projects/dwarf'
    PYTHON = 'python2.7'
    import matplotlib
#---------------------------------------------------#
#---------------------------------------------------#

#-------- imoprt libraies --------#

import numpy as np
import sys
import glob
import os
import argparse
import matplotlib.pyplot as plt
import time
import yt
import shutil


#from yt.extensions.astro_analysis.halo_analysis.api import HaloCatalog
#上の書き方だとp.annotate_halo()でエラーが発生、plot_modifications.py内でis_instanceの書き方に不整合？
try:
    from yt.extensions.astro_analysis.halo_analysis.halo_catalog import HaloCatalog
except ImportError:
    from yt_astro_analysis.halo_analysis import HaloCatalog #新しい yt_astro_analysis
#from yt.extensions.attic.halo_mass_function.api import *

#local library
sys.path.append(os.path.expanduser(DWARFDIR+'/python/lib'))

#scale factorのtableを取得するための関数
from get_scale_factor_table import get_scale_factor_table
import ramses_compat #出力形式 (ks版/takashi版) の違いを吸収するモジュール
import halo_track    #ハローの番号を step をまたいで固定する (halo_track.dat)

#------------------------------   paser  ----------------------------#
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description='''general analysis of Ramses data at given step'''
)
parser.add_argument('workdir',help='working directory')
parser.add_argument('-step',help='step of files to be converted', default='-1', required=True)
parser.add_argument('-dd', '--datadir',  type=str, default='',
                    help='name of data directory (default: same as workdir)')
parser.add_argument('-obj', '--object_type',  type=str, default='sim',
                    help='object type (sim, halo, dmax or star)')
parser.add_argument('-id', '--object_id',  type=int, default=1,
                    help='object id (mass order for halo; idp for star)')
parser.add_argument('--DM_only', action='store_true',
                    help='skip hydro shapshots')
parser.add_argument('-pvs', '--plot_variables',type=str, default='all',
                     help='variables to be plotted (either all, nH)')
parser.add_argument('-vmin',type=float, default=None,
                    help='upper limit of plot')
parser.add_argument('-vmax',type=float, default=None,
                    help='lower limit of plot')
parser.add_argument('-rmin',type=float, default=1e0,
                    help='inner radius of plot [pc]')
parser.add_argument('-rmax',type=float, default=1e4,
                    help='outer radius of plot [pc]')
parser.add_argument('-rbulk',type=float,
                    help='radius for bulk velocity [pc] (default: 10 times minimum cell size)')
parser.add_argument('-Nr',type=int, default=32,
                    help='Number of radial bins')
parser.add_argument('-hcen', "--halo_center", default='bary',
                    help='halo center used for plot center: either bary (barycenter) or hf (halo finder)')
parser.add_argument('-nosub', '--no_vmean_subtraction', action='store_true',
                    help="no shell-mean velocity subtraction")

args = parser.parse_args()


#-------------- initial set-up -------------#

yt.enable_parallelism() #MPI並列を有効化
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

#workdir
workdir=os.path.expanduser(args.workdir) #working directory

#datadirを定義
if args.datadir == '':
    datadir=workdir 
else:
    datadir=os.path.expanduser(args.datadir)

#解析する天体の種類 (sim, halo or star)
object_type=args.object_type
if object_type not in ["sim", "halo", "dmax", "star"]:
    print ('object type should be either sim(ulation box), halo, density maximum of halo or star, but %s is specified\nexiting...'%object_type)
    sys.exit()
#天体のid
i_obj = args.object_id

if object_type == "sim":
    outname_prefix = "sim"
elif object_type == "halo":
    outname_prefix = "halo%d"%i_obj
elif object_type == "dmax":
    outname_prefix = "dmax%d"%i_obj
elif object_type == "star":
    outname_prefix = "idp%d"%i_obj

#プロットする量
pvars = args.plot_variables.split()
print ("plot variables: {:}".format(pvars))

#最大値・最小値の設定
vmin = args.vmin
if vmin is not None:
    print ("vmin = ", vmin)
vmax = args.vmax
if vmax is not None:
    print ("vmax = ", vmax)

#該当ステップのファイルを取得
step=args.step
#ステップ数の値をチェック
if int(step) < 0:
    print ('non-negative step number should be given (step=%d)\nexiting...',int(step), flush=True)
    exit()

#infoファイル
infofile="output_%05d/info_%05d.txt"%(int(step),int(step))
infofile_fp = os.path.abspath(datadir+"/"+infofile) #full path

if rank == 0:
    print ("\ninfofile (full path):%s\n"%infofile_fp, flush=True)

#ファイルの存在チェック
if not os.path.isfile(datadir+'/'+infofile):
    print ("%s not found\neixting..."%(datadir+'/'+infofile), flush=True)
    sys.exit()

#プロット保存用のサブディレクトリ
anldir=workdir+"/"+"analysis/%05d"%int(step)+"/"+outname_prefix
if rank == 0 and not os.path.isdir(anldir):
    print ("create %s"%anldir, flush=True)
    os.makedirs(anldir) #ディレクトリが無ければ作成
comm.barrier()

if rank == 0:
    print ("move to %s"%anldir, flush=True)
os.chdir(anldir)

#subtract bulk velocity locally
if args.no_vmean_subtraction:
    vmean_sub = False
else:
    vmean_sub = True
    print ('subtract bulk velocity locally using shell-averaged velocity')


#------------------------------------- read data -----------------------------------#
#セル変数の内容
FIELDS = ["Density",
          "x-velocity", "y-velocity", "z-velocity",
          "Pressure",
          "Metallicity",
          "xHI", "xHII", "xHeII", "xHeIII"]
#粒子変数の内容（追加分）
EPF= [('particle_family', 'b'),      #byte size
      ('particle_tag', 'b'),         #byte size
      ('particle_birth_epoch', 'd'), #double size
      ('particle_metallicity', 'd')] #double size

XH_RAMSES=0.76 #defined by RAMSES in cooling_module.f90
YHE_RAMSES=0.24 #defined by RAMSES in cooling_module.f90
mH_RAMSES=yt.YTArray(1.6600000e-24,"g") #defined by RAMSES in cooling_module.f90
kB_RAMSES=yt.YTArray(1.3806200e-16,"erg/K") #defined by RAMSES in cooling_module.f90
gamma_RAMSES=5./3
cgs_pc = 3.08568e18           # pc (in cm)

#平均分子量を考慮した温度の定義
def _my_temperature(field, data):
    #y(i): abundance per hydrogen atom
    XH_RAMSES=0.76 #defined by RAMSES in cooling_module.f90
    YHE_RAMSES=0.24 #defined by RAMSES in cooling_module.f90
    mH_RAMSES=yt.YTArray(1.6600000e-24,"g") #defined by RAMSES in cooling_module.f90
    kB_RAMSES=yt.YTArray(1.3806200e-16,"erg/K") #defined by RAMSES in cooling_module.f90

    dn=data["ramses","Density"].in_cgs()
    pr=data["ramses","Pressure"].in_cgs()
    yHI=data["ramses","xHI"]
    yHII=data["ramses","xHII"]
    yHe = YHE_RAMSES*0.25/XH_RAMSES
    yHeII=data["ramses","xHeII"]*yHe
    yHeIII=data["ramses","xHeIII"]*yHe
    yH2=1.-yHI-yHII
    yel=yHII+yHeII+2*yHeIII
    mu=(yHI+yHII+2.*yH2 + 4.*yHe) / (yHI+yHII+yH2 + yHe + yel)
    return pr/dn * mu * mH_RAMSES / kB_RAMSES

#マッハ数の定義
def _Mach(field, data):
    dn=data["ramses","Density"]
    pr=data["ramses","Pressure"]
    cI2 = pr/dn #等温音速
    vx=data["ramses","x-velocity"]
    vy=data["ramses","y-velocity"]
    vz=data["ramses","z-velocity"]
    v2 = vx**2 + vy**2 + vz**2
    mach = np.sqrt(v2/cI2)
    return mach

#金属度 [Z_solar]の定義
def _Zmetal_in_Zsun(field, data):
    Zmetal=data["ramses","Metallicity"]
    Zmetal_in_Zsun = Zmetal/0.02 #devided by Zsun = 0.02
    return Zmetal_in_Zsun

#フロア付き (phase diagramに利用)
def _Zmetal_in_Zsun_floor(field, data):
    floor_value = 1e-7
    Zmetal=data["ramses","Metallicity"]
    Zmetal_in_Zsun = Zmetal/0.02 #devided by Zsun = 0.02
    Zmetal_in_Zsun[Zmetal_in_Zsun < floor_value] = floor_value #フロアを課す
    return Zmetal_in_Zsun

#化学組成比 y(i) = n(i)/nH
#HI
def _yHI(field, data):
    yHI=data["ramses","xHI"]
    return yHI
#HII
def _yHII(field, data):
    yHII=data["ramses","xHII"]
    return yHII
#H2
def _yH2(field, data):
    yHI=data["ramses","xHI"]
    yHII=data["ramses","xHII"]
    yH2=(1.-yHI-yHII)*0.5
    return yH2
#フロア付き (phase diagramに利用)
def _yH2_floor(field, data):
    floor_value = 1e-8
    yHI=data["ramses","xHI"]
    yHII=data["ramses","xHII"]
    yH2=(1.-yHI-yHII)*0.5
    yH2[yH2 < floor_value] = floor_value #フロアを課す
    return yH2



###########################
# データの読み込み
###########################
#yt.funcs.mylog.setLevel(1) #log表示レベルの設定

ds = ramses_compat.load(infofile_fp, fields=FIELDS, extra_particle_fields=EPF)

if not args.DM_only:
    ds.add_field(("gas","my_temperature"),function=_my_temperature, units="K",sampling_type="cell")
    ds.add_field(("gas","Mach"),function=_Mach, units="1",sampling_type="cell")
    ds.add_field(("gas","Zmetal_in_Zsun"),function=_Zmetal_in_Zsun, units="1",sampling_type="cell")
    ds.add_field(("gas","Zmetal_in_Zsun_floor"),function=_Zmetal_in_Zsun_floor, units="1",sampling_type="cell")
    ds.add_field(("gas","yHI"),function=_yHI, units="1",sampling_type="cell")
    ds.add_field(("gas","yHII"),function=_yHII, units="1",sampling_type="cell")    
    ds.add_field(("gas","yH2"),function=_yH2, units="1",sampling_type="cell")
    ds.add_field(("gas","yH2_floor"),function=_yH2_floor, units="1",sampling_type="cell")

#meta data
reg = ds.unit_registry
code_length = reg.lut['code_length'][0]                #code_length
current_redshift = ds.current_redshift                 #redshift
hubble_constant  = ds.hubble_constant                  #hubble_constant h [100 km/s/Mpc]
omega_m = ds.omega_matter                              #omega matter
omega_l = ds.omega_lambda                              #omega lambda
boxsize_in_cMpc_h = ds.domain_width.in_units('Mpccm/h')[0] #boxsize in [cMpc/h]
boxsize_in_kpc = ds.domain_width.in_units('kpc')[0] #boxsize in [kpc]

    
#############################################################
# birth_epochからbirth redsfhitを得るためのデータを読み込み
#############################################################
#outputディレクトリ中のnamelistからrt_starの値を取得
#Ramsesではrt_star=.true.だとuse_proper_timeが.true.になって、birth_epochにproper_timeが保存される

#namlistからrt_starの値を取得
#namelist_file = glob.glob(datadir+'/*.nml')[0]
#namelist_file = glob.glob(datadir+'/namelist.nml')[0] #temporary

# #namelistの名前を変えつつあるのでそれに対応
# if os.path.isfile(datadir+'/namelist.nml'):
#     #namelist_file = glob.glob(datadir+'/namelist.nml')[0] #namelist.nmlがあればそれを使う
#     namelist_file = datadir+'/namelist.nml' #namelist.nmlがあればそれを使う    
# #else:
#     #namelist_file = glob.glob(datadir+'/*.nml')[0] #無ければ、とりあえず一つ使ってみる
    

namelist_file = os.path.abspath(datadir+"/output_%05d/namelist.txt"%(int(step))) #<- xcで計算したとき、このファイルは文字化け（？）して読み取れない
print ("read {:} to check the value of rt_star".format(namelist_file))
f = open(namelist_file, "r")
rt_star = False #デフォルト値
for i,line in enumerate(f.readlines()):
    line = line.split('!')[0] #!によるcomment outの手前だけを読む
    if 'rt_star' in line:
        if '.true.' in line.lower(): #小文字にしてから判定
            rt_star = True
            print ("rt_star = .true.   -->  unit for particle_birth_epoch is physical time")
        else:
            rt_star = False
            print ("rt_star = .false.   -->  unit for particle_birth_epoch is confromal time")
f.close()

friedman_file=None

#get_scale_factor_table.pyの関数を呼び出してcode timeとaexpの対応を取得
#注意: シミュレーションの宇宙論パラメータとtableを作成する際の宇宙論パラメータが異なると結構 (factor ~ 2くらい) 値がずれることがあるので注意
aexp_frd,hexp_frd,tau_frd,t_frd = get_scale_factor_table(omega_m,omega_l,hubble_constant*100)

if rt_star:
    time_frd = t_frd #look-back time
else:
    time_frd = tau_frd #conformal time

#過去から現在への順に並んだnumpy arrayに変換
aexp_frd = np.array(aexp_frd[::-1])
time_frd = np.array(time_frd[::-1])

#線形補間でtimeからredshiftを計算
def codetime_to_redshift(t):
    if t < time_frd[0] or time_frd[-1] < t:
        print ("time is not within the range given by the table\nt = {:}, tmin = {:}, tmax = {:}\nexiting...".format(
            t, time_frd[0], time_frd[-1]))
        sys.exit()

    i0 = np.where(time_frd < t)[0][-1] #tを超えない最大のindex
    i1 = i0+1
    aexp = (t - time_frd[i0]) /  (time_frd[i1] - time_frd[i0]) * (aexp_frd[i1] - aexp_frd[i0]) \
        + aexp_frd[i0]
    z_redshift = 1./aexp - 1.
    return z_redshift


#線形補間でredshiftからtUniv[yr]を計算
def redshift_to_tUniv(zred):
    cgs_yr = 3.1556926e7          # 1年 (in s)
    cgs_pc = 3.08568e18           # pc (in cm)
    H0 = hubble_constant*1e2*1e5/(1e6*cgs_pc) #hubble constant H0 [km/s Mpc-1]

    aexp = 1. / (zred + 1.)
    if aexp < aexp_frd[0] or aexp_frd[-1] < aexp:
        print ("aexp is not within the range given by the table {:}\naexp = {:}, aexpmin = {:}, aexpmax = {:}\nexiting...".format(
            friedman_file, aexp, aexp_frd[0], aexp_frd[-1]))
        sys.exit()

    i0 = np.where(aexp_frd < aexp)[0][-1] #aexpを超えない最大のindex
    i1 = i0+1
    print (aexp, aexp_frd[i0], aexp_frd[i1])
    time = (aexp - aexp_frd[i0]) /  (aexp_frd[i1] - aexp_frd[i0]) * (time_frd[i1] - time_frd[i0]) \
        + time_frd[i0]
    tUniv0 = time_frd[0] * 1./H0 / cgs_yr #tableの最初の時刻を0とする (z~1e4)
    tUniv = time * 1./H0 / cgs_yr - tUniv0
    print ("t_Univ = {:.3e} yr at zred =  {:.3e}, t_Univ0 = {:.3e} yr at present".format(tUniv, zred, -tUniv0))    
    return tUniv

tUniv=redshift_to_tUniv(current_redshift)

####################################
# ハローカタログの読み込み
####################################

#Rockstar -> FOF -> HOPの順で読み込めるか調べる
#どれも存在しなければ、hc_found = False

#カタログ名
hc_name_rock = "../halo_catalogs_rock/catalog/catalog.0.h5"
hc_name_fof = "../halo_catalogs_fof/catalog/catalog.0.h5"
hc_name_hop = "../halo_catalogs_hop/catalog/catalog.0.h5"

#ハローカタログを探査
if os.path.isfile(hc_name_rock):     #Rockstarハローカタログが存在するなら
    hds_rock = yt.load(hc_name_rock)
    hc = HaloCatalog(halos_ds=hds_rock,output_dir="../halo_catalogs_rock/catalog2")
    hc_found = True
elif os.path.isfile(hc_name_fof):     #FOFハローカタログが存在するなら
    hds_fof = yt.load(hc_name_fof)
    hc = HaloCatalog(halos_ds=hds_fof,output_dir="../halo_catalogs_fof/catalog2")
    hc_found = True
elif os.path.isfile(hc_name_hop):     #HOPハローカタログが存在するなら
    hds_hop = yt.load(hc_name_hop)
    hc = HaloCatalog(halos_ds=hds_hop,output_dir="../halo_catalogs_hop/catalog2")
    hc_found = True
else:                                 #ハローカタログが存在しないなら
    hc_found = False

#ハローカタログが存在すれば読み込み
if hc_found:
    hc.load()
    hc.create()

#object_typeがhaloなのにハローカタログが存在しない場合は修了
if object_type == "halo" and not hc_found:
    print ("object_type = halo, but no halo catalog found\nexiting...")
    sys.exit()


#--------------- オブジェクトの取得 -----------------#

#------- wholeの場合 -------#
if object_type == "sim":
    #全領域で計算
    print ('\n** plot around simulation box center')
    #計算領域の中心 in code_unit
    pos_obj = yt.YTArray([0.5,0.5,0.5],'code_length',registry = ds.unit_registry)
    

#------- halo/dmaxの場合 -------#
#elif object_type == "halo":
elif object_type in ["halo","dmax"]:    
    #(i_obj)番目に重たいハローを取得
    ad_hc=hc.halos_ds.all_data()
    Nhalo = len(ad_hc['particle_mass'])
    #追跡表 (workdir/halo_track.dat; halo_track.py) があれば番号 i_obj のハロー、無ければ (i_obj)番目に重たいハロー
    arg_halo = halo_track.select(workdir, step, i_obj, ad_hc['particle_mass'].in_units('Msun'), ad_hc['particle_identifier'])
    if arg_halo is None:
        print ("halo {:} is not available at step {:} (total number of halos = {:})\nexiting...".format(i_obj,step,Nhalo))
        sys.exit()

    mass_obj=ad_hc['particle_mass'][arg_halo].in_units('Msun')
    pos_obj=ad_hc['particle_position'][arg_halo]
    rvir_obj=ad_hc['virial_radius'][arg_halo].in_units('kpc')

    #halos_dsのcode_lengthが1となっていて、単純にcenter=pos_objとすると不整合が生じるのでunit registryを変更
    #他の量については、plot時の影響は無さそうなのでこのままでok
    pos_obj = yt.YTArray(pos_obj.in_units('cm'),'cm',registry = ds.unit_registry).in_units('code_length')

    print ('\n** plot around halo %d (tracked id if halo_track.dat exists, otherwise mass rank) **'%(i_obj))
    print ('mass: %4.2e Msun'%(mass_obj))    
    print ('position: ', pos_obj)
    print ('virial radius: ', rvir_obj)

    #------- dmaxの場合 -------#
    #プロットの中心をhalo virial半径内の質量最大の点に変更
    if object_type == "dmax":    
        radius = rvir_obj
        region = ds.sphere(pos_obj,radius)
        nHmax = region.max('H_nuclei_density')
        #中心を密度最大点に設定
        pos_obj = yt.YTArray(region.argmax('H_nuclei_density')).in_units('code_length')

        print ('plot center is set to the position of density maximum: ', pos_obj, ', maximum density: ', nHmax)

        #プロットの中心をhalo finderでの値からhalo virial半径内の重心に変更
    elif args.halo_center == 'bary':     
        radius = rvir_obj
        region = ds.sphere(pos_obj,radius)

        mass = region['DM','particle_mass']
        posx = region['DM','particle_position_x']
        posy = region['DM','particle_position_y']
        posz = region['DM','particle_position_z']        

        m_halo = mass[:].sum()
        x_gc = (posx[:]*mass[:]).sum()/m_halo
        y_gc = (posy[:]*mass[:]).sum()/m_halo
        z_gc = (posz[:]*mass[:]).sum()/m_halo

        #中心を重心に設定
        pos_obj = yt.YTArray([x_gc,y_gc,z_gc])

        print ('plot center is set to the position of gravity center: ', pos_obj, ', halo mass: ', m_halo.in_units('Msun'))
        

#------- starの場合 -------#
elif object_type == "star":
    # idp = i_obj の星を取得 (idp is particle identification number used in Ramses, PopIIおよびPopIIIは生まれた順にidpで番号付けされている)
    ad = ds.all_data()
    idp_list =  np.array(ad['star','particle_identity'].tolist() + ad['POPIII','particle_identity'].tolist() + 
                         ad['supernova','particle_identity'].tolist() + ad['dead','particle_identity'].tolist()
                         + ad['BH','particle_identity'].tolist(),dtype=int).tolist()
    
    if i_obj not in idp_list:
        print ("i_obj = {:} is not in the idp list = {:}\nexiting...".format(i_obj,idp_list))
        sys.exit()    

    for star_type_cand in ['star', 'POPIII', 'supernova', 'dead', 'BH']:
        if i_obj in np.array(ad[star_type_cand,'particle_identity'].tolist(),dtype=int):
            star_type = star_type_cand
            arg_star = np.array(ad[star_type_cand,'particle_identity'].tolist(),dtype=int).tolist().index(i_obj)
            break
    
    #星の情報を取得
    pos_obj = ad[star_type,'particle_position'][arg_star]
    be_obj = ad[star_type,'particle_birth_epoch'][arg_star]
    birth_redshift_obj = codetime_to_redshift(float(be_obj))
    mass_obj = ad[star_type,'particle_mass'][arg_star].in_units('Msun')

    print ('\n** plot around a %s with idp = %d **'%(star_type,i_obj))
    print ('mass: %4.2e M_sun'%mass_obj)
    print ('position: ', pos_obj)
    print ('birth epoch: t = ', be_obj, ', z = ', birth_redshift_obj)



######################################################
#            球領域を取得
######################################################


#中心
center = pos_obj

#Do not analyze the region beyond periodic boundary (TODO: make code compatible with the periodic boundary)
r_comp_bnd = min(np.min(center[:]), np.min(yt.YTArray(1,'code_length',registry = ds.unit_registry)-center[:]))
print ('center = {:}\n-> limit the analysis to r < {:} to avoid possible problem due to (periodic) boundaries'.format(center,r_comp_bnd))


#解析に用いる半径radiusの球を定義
#(条件が逆になっていて -rmax が常に無視され、箱の境界までの球を取っていたのを修正 2026-12-06)
if args.rmax is None:
    radius = r_comp_bnd
else:
    radius = min(r_comp_bnd, ds.quan(args.rmax, "pc")) #次元を追加して計算ボックスまでの距離との小さい方を取得

#球領域を取得
sphere = ds.sphere(center,radius)

#binを作る際の最小・最大の半径を定義
#dxmin = sphere['gas','dx'].min().in_units('pc')
dxmin = sphere['gas','dx'].min().to_value('pc')
if args.rmin is None:
    rmin = dxmin
else:
    rmin = min(args.rmin, dxmin)
#rmax = radius.in_units('pc')
rmax = radius.to_value('pc')

#--------- AMRデータ (leaf cellのみのデータが取得可能) ----------#
x = sphere['gas','x']-center[0]      #relative to center
y = sphere['gas','y']-center[1]      #relative to center
z = sphere['gas','z']-center[2]      #relative to center

#各leaf cellの半径 in pc
rpc = np.sqrt(x**2+y**2+z**2).to_value('pc') #ndarray in pc

#----------- radial binの作成 -------------#
Nr = args.Nr

print ("*** KS DEBUG *** rmin, rmax, Nr: ", rmin, rmax, Nr)

rbnd_cand = np.array([0]+[2.*rmin * (rmax/(2.*rmin))**((float(i))/(Nr-1)) for i in range(Nr)])  #各binのboundary (zero start) (0, rmin,...,rmax)
rbnd = [0]
Ncell1D = []
rbnd_prev = 0
for i in range(len(rbnd_cand)-1):
    #candidate binに含まれるcellの数
    Ncell = np.count_nonzero((rbnd_cand[i] < rpc) & (rpc < rbnd_cand[i+1]))

    #cellが存在しないbinは作らない
    if Ncell == 0: continue

    #新しいbinを作成
    rbnd_new = rbnd_cand[i+1]
    rbnd.append(rbnd_new)
    Ncell1D.append(Ncell)
    rbnd_prev = rbnd_new

#List -> numpy array
rbnd = np.array(rbnd)
Ncell = np.array(Ncell)

#単純平均でbinの値とする
rbin = (rbnd[1:]+rbnd[:-1])/2
Nr = len(rbin)

# #半径binを作成
# Nr = args.Nr
# # rbnd = np.array([rmin * (rmax/rmin)**(float(i)/Nr) for i in range(Nr+1)])  #各binのboundary
# # rbin = (rbnd[:-1]+rbnd[1:])/2.                                          #各binの中心値
# rbin = np.array([rmin * (rmax/rmin)**(float(i)/(Nr-1)) for i in range(Nr)])  #各binの値
# rbnd = np.array([0]+[rmin * (rmax/rmin)**((float(i)+0.5)/(Nr-1)) for i in range(Nr)])  #各binのboundary (zero start)

# rbnd = np.array([0]+[rmin * (rmax/rmin)**((float(i))/(Nr-1)) for i in range(Nr)])  #各binのboundary (zero start) (0, rmin,...,rmax)
# rbin = (rbnd[1:]+rbnd[:-1])/2

print ('rbnd: ', rbnd)
print ('rbin: ', rbin)
print ('Ncell1D: ', Ncell1D)


# #large-scaleのbulk velocityを使うと、small-scaleで逆にoffsetが乗ってしまうので、適当な半径内のbulk-velocityを使うようにしてみる
# if args.rbulk is not None:
#     radius_bulk = ds.quan(args.rbulk, "pc") #次元を追加
#     print ('use bulk velocity of the sphere within the given radius rbulk = {:}'.format(radius_bulk))
# else:
#     dxmin = sphere['gas','dx'].min()
#     radius_bulk = 10*dxmin.in_units('pc')  #minimum cell sizeの10倍をデフォルトに
#     print ('use bulk velocity of the sphere within the radius rbulk = 10 x dx_min = {:}'.format(radius_bulk))
    
# sphere_bulk = ds.sphere(center,radius_bulk)
# bulk_vel = sphere_bulk.quantities.bulk_velocity()

#total mass
#total_mass = sphere.quantities.total_mass()
#yt 4.4 では quantities.total_mass() が ('nbody','particle_mass') を複数の particle type (io, sink, sink_csv)
#にまたがって読もうとして KeyError になるので、(gas, particle) を直接足す
total_mass = ds.arr([sphere['gas','cell_mass'].sum().to_value('Msun'), sphere['io','particle_mass'].sum().to_value('Msun')], 'Msun')

#particle info
DM = sphere['DM','particle_mass'].in_units('Msun')                 #DM particles
pop2 = sphere['star','particle_mass'].in_units('Msun')             #Pop II stars
pop3 = sphere['POPIII','particle_mass'].in_units('Msun')           #living Pop III stars
supernova = sphere['supernova','particle_mass'].in_units('Msun')   #Pop III stars taking place SNe
dead = sphere['dead','particle_mass'].in_units('Msun')             #Pop III stars after SNe
BH = sphere['BH','particle_mass'].in_units('Msun')                 #Pop III remnant BHs
SFC = sphere['SFC','particle_mass'].in_units('Msun')               #Star-Forming Clouds
PSC = sphere['PSC','particle_mass'].in_units('Msun')               #Passive Stellar Clusters

#particle number
N_DM = len(DM)
N_pop2 = len(pop2)
N_pop3 = len(pop3)
N_sn = len(supernova)
N_dead = len(dead)
N_BH = len(BH)
N_SFC = len(SFC)
N_PSC = len(PSC)    

#mass
M_DM = DM.sum()
M_pop2 = pop2.sum()
M_pop3 = pop3.sum()
M_sn = supernova.sum()
M_dead = dead.sum()
M_BH = BH.sum()  #sink粒子がmassを保持しているのでBH粒子はテスト粒子（位置と速度はだいたい一致すると期待）


#summary of sphere
print ('##############################################################################')
print ('summary of spherical region')
print ('center:', center)
print ('radius:', radius)
print ('total mass (gas, particle): ', total_mass.in_units('Msun'))
#print ("bulk velocity (to be subtracted):", bulk_vel.in_units("km/s"))
#print ("bulk velocity for r < sqrt(rmin*rmax) (to be subtracted):", bulk_vel.in_units("km/s"))
# print ('Number of particles (DM, Pop II, Pop III, SN, dead, BH): {:}, {:}, {:}, {:}, {:}, {:}'.format(
#     N_DM, N_pop2, N_pop3,N_sn,N_dead,N_BH), flush=True)
# print ('Mass of particles (DM, Pop II, Pop III, SN, dead, BH): {:.2e}, {:.2e}, {:.2e}, {:.2e}, {:.2e}, {:.2e}'.format(
#     M_DM, M_pop2, M_pop3,M_sn,M_dead,M_BH), flush=True)
print ('Number of particles (DM, Pop II, Pop III, BH, SFC, PSC): {:}, {:}, {:}, {:}, {:}, {:}'.format(
    N_DM, N_pop2, N_pop3, N_BH, N_SFC, N_PSC), flush=True)        
print ('Mass of particles (DM, Pop II, Pop III): {:.2e}, {:.2e}, {:.2e}'.format(
    M_DM, M_pop2, M_pop3), flush=True)
print ('##############################################################################')

######################################################
#            radial データ解析                       #
######################################################

#--------- AMRデータ (leaf cellのみのデータが取得可能) ----------#
x = sphere['gas','x']-center[0]      #relative to center
y = sphere['gas','y']-center[1]      #relative to center
z = sphere['gas','z']-center[2]      #relative to center
mass = sphere['gas','cell_mass']
volume = sphere['gas','cell_volume']
pressure = sphere['gas','pressure']
vx = sphere['gas','velocity_x']
vy = sphere['gas','velocity_y']
vz = sphere['gas','velocity_z']
temp = sphere['gas','my_temperature']
yHI = sphere['gas','yHI']
yHII = sphere['gas','yHII']
yH2 = sphere['gas','yH2']
Zm = sphere['gas','Zmetal_in_Zsun']


if 'rt' in dir(ds.fields):
    from yt.frontends.ramses.field_handlers import RTFieldFileHandler
    p = RTFieldFileHandler.get_rt_parameters(ds).copy()
    p.update(ds.parameters)
    cgs_c =  2.99792458e10     #light velocity

    #RT群の番号は info_rt のエネルギー範囲から判定 (並びはコードによって違う)
    #名前の付かない群 (ks版のX線の群など) は番号の小さい順に X1, X2, X3 とする
    ig = ds.rt_group_ids
    ngroups = int(p.get("nGroups", 0))
    ig_X = [i for i in range(1,ngroups+1) if i not in ig.values()]
    def _Np(i):
        if i is None or i > ngroups: return None
        return sphere['ramses-rt','Photon_density_%d'%i]*p["unit_pf"]/cgs_c
    NpFUV = _Np(ig.get('FUV'))
    NpLW = _Np(ig.get('LW'))
    NpHI = _Np(ig.get('HI'))
    NpHeI = _Np(ig.get('HeI'))
    NpHeII = _Np(ig.get('HeII'))
    NpXI = _Np(ig_X[0]) if len(ig_X) > 0 else None
    NpXII = _Np(ig_X[1]) if len(ig_X) > 1 else None
    NpXIII = _Np(ig_X[2]) if len(ig_X) > 2 else None
else:
    NpFUV = None
    NpLW = None
    NpHI = None
    NpHeI = None
    NpHeII = None
    NpXI = None
    NpXII = None
    NpXIII = None
    

# #Do not analyze the region beyond periodic boundary (TODO: make code compatible with the periodic boundary)
# r_comp_bnd = min(np.min(center[:]), np.min(yt.YTArray(1,'code_length',registry = ds.unit_registry)-center[:]))
# print ('limit the analysis to r < {:} to avoid possible complication due to periodic boundaries'.format(r_comp_bnd.in_units('pc')))


# #KS DEBUG
# print ('KS TEST: uniform-gas solid rotation w/ vphi/r  = 1 km/s/kpc')
# vx = y*yt.YTArray(-1e1,'km/s/kpc')
# vy = x*yt.YTArray(1e1,'km/s/kpc')
# vz *= 0e0
# mass = mass/mass * yt.YTArray(1,'g')

#半径
#r = np.sqrt(x**2+y**2+z**2).to_value('pc') #ndarray in pc

#print ('r:', r)


#方向ベクトル
#ゼロ割を防ぐために分母に1e-20を足す (r=0の原点のセルは、どちらにせよvr/vtが定義できないため、nx/ny/nz=0となってok)
eps = 1e-20
nx = x.to_value('pc')/(rpc+eps)
ny = y.to_value('pc')/(rpc+eps)
nz = z.to_value('pc')/(rpc+eps)


#1D変数 (nan初期化)
dM1D = np.full(Nr,np.nan)
Menc1D = np.full(Nr,np.nan)
dV1D = np.full(Nr,np.nan)
rgas1D = np.full(Nr,np.nan)
vx1D = np.full(Nr,np.nan)
vy1D = np.full(Nr,np.nan)
vz1D = np.full(Nr,np.nan)
jx1D = np.full(Nr,np.nan)
jy1D = np.full(Nr,np.nan)
jz1D = np.full(Nr,np.nan)
vr1D = np.full(Nr,np.nan)
vturb1D = np.full(Nr,np.nan)
rho1D = np.full(Nr,np.nan)
prs1D = np.full(Nr,np.nan)
T1D = np.full(Nr,np.nan)
yHI1D = np.full(Nr,np.nan)
yHII1D = np.full(Nr,np.nan)
yH21D = np.full(Nr,np.nan)
Zm1D = np.full(Nr,np.nan)
dEkin1D = np.full(Nr,np.nan)
dEth1D = np.full(Nr,np.nan)
dMom1D = np.full(Nr,np.nan)
if NpFUV is not None: NpFUV1D = np.full(Nr,np.nan)
if NpLW is not None: NpLW1D = np.full(Nr,np.nan) 
if NpHI is not None: NpHI1D = np.full(Nr,np.nan) 
if NpHeI is not None: NpHeI1D = np.full(Nr,np.nan)
if NpHeII is not None: NpHeII1D = np.full(Nr,np.nan)
if NpXI is not None: NpXI1D = np.full(Nr,np.nan) 
if NpXII is not None: NpXII1D = np.full(Nr,np.nan) 
if NpXIII is not None: NpXIII1D = np.full(Nr,np.nan) 

#----------------------------- rho、dM、dV、vmeanの取得 --------------------------------#
for i in range(Nr):
    #シェルに含まれるセルのindex
    index_in_shell = (rbnd[i] <= rpc) & (rpc < rbnd[i+1])
    
    #シェル内の基本量の和
    dN = np.count_nonzero(index_in_shell)
    dvolume = volume[index_in_shell].sum()
    dmass = mass[index_in_shell].sum()
    dEkin = (0.5*mass[index_in_shell] \
        * (vx[index_in_shell]**2 + vy[index_in_shell]**2 + vz[index_in_shell]**2)).sum()
    dEth = (pressure[index_in_shell]*volume[index_in_shell]/(gamma_RAMSES-1.0)).sum()
    dMom = ((nx[index_in_shell]*vx[index_in_shell] +
           ny[index_in_shell]*vy[index_in_shell] +
           nz[index_in_shell]*vz[index_in_shell])*mass[index_in_shell]).sum()


    #vmean (shell-averaged mean velocity)
    vx_ave = (vx[index_in_shell]*mass[index_in_shell]).sum()/dmass
    vy_ave = (vy[index_in_shell]*mass[index_in_shell]).sum()/dmass
    vz_ave = (vz[index_in_shell]*mass[index_in_shell]).sum()/dmass

    #subtract bulk velocity of shell
    if vmean_sub:    
        vx[index_in_shell] -= vx_ave
        vy[index_in_shell] -= vy_ave
        vz[index_in_shell] -= vz_ave


    #vr, j
    #速度場の分解
    vr_ave = ((nx[index_in_shell]*vx[index_in_shell] +
           ny[index_in_shell]*vy[index_in_shell] +
           nz[index_in_shell]*vz[index_in_shell])*mass[index_in_shell]).sum()/dmass
    jx_ave = ((y[index_in_shell]*vz[index_in_shell] - z[index_in_shell]*vy[index_in_shell])*mass[index_in_shell]).sum()/dmass
    jy_ave = ((z[index_in_shell]*vx[index_in_shell] - x[index_in_shell]*vz[index_in_shell])*mass[index_in_shell]).sum()/dmass
    jz_ave = ((x[index_in_shell]*vy[index_in_shell] - y[index_in_shell]*vx[index_in_shell])*mass[index_in_shell]).sum()/dmass
    
    
    #vturb2
    #各leaf cellの半径 with unit
    r = np.sqrt(x**2+y**2+z**2)
    #rotational velocity assuming rigid rotation with j within each shell
    vrotx = jy_ave*nz[index_in_shell]/r[index_in_shell] - jz_ave*ny[index_in_shell]/r[index_in_shell]
    vroty = jz_ave*nx[index_in_shell]/r[index_in_shell] - jx_ave*nz[index_in_shell]/r[index_in_shell]
    vrotz = jx_ave*ny[index_in_shell]/r[index_in_shell] - jy_ave*nx[index_in_shell]/r[index_in_shell]
    #turbulent velocity square
    vturb2_ave = (((vx[index_in_shell]-nx[index_in_shell]*vr_ave - vrotx)**2 \
                   + (vy[index_in_shell]-ny[index_in_shell]*vr_ave - vroty)**2 \
                   + (vz[index_in_shell]-nz[index_in_shell]*vr_ave - vrotz)**2) \
                  * mass[index_in_shell]).sum()/dmass

    #other vars
    r_ave = (r[index_in_shell]*mass[index_in_shell]).sum()/dmass #mass-weighted radius within each shell
    rho_ave = dmass/dvolume
    prs_ave = (pressure[index_in_shell]*volume[index_in_shell]).sum()/dvolume #volume-weighted pressure
    temp_ave = (temp[index_in_shell]*mass[index_in_shell]).sum()/dmass #mass-weighted temperature
    yHI_ave = (yHI[index_in_shell]*mass[index_in_shell]).sum()/dmass #total HI mass / total Hnuc mass
    yHII_ave = (yHII[index_in_shell]*mass[index_in_shell]).sum()/dmass #total HI mass / total Hnuc mass
    yH2_ave = (yH2[index_in_shell]*mass[index_in_shell]).sum()/dmass #total HI mass / total Hnuc mass
    Zm_ave = (Zm[index_in_shell]*mass[index_in_shell]).sum()/dmass #total HI mass / total Hnuc mass
    if NpFUV is not None: NpFUV_ave = (NpFUV[index_in_shell]*volume[index_in_shell]).sum()/dvolume #FUV photons / shell volume
    if NpLW is not None: NpLW_ave = (NpLW[index_in_shell]*volume[index_in_shell]).sum()/dvolume #LW photons / shell volume
    if NpHI is not None: NpHI_ave = (NpHI[index_in_shell]*volume[index_in_shell]).sum()/dvolume #HI ionizing photons / shell volume
    if NpHeI is not None: NpHeI_ave = (NpHeI[index_in_shell]*volume[index_in_shell]).sum()/dvolume #HeI ionizing photons / shell volume
    if NpHeII is not None: NpHeII_ave = (NpHeII[index_in_shell]*volume[index_in_shell]).sum()/dvolume #HeII ionizing photons / shell volume
    if NpXI is not None: NpXI_ave = (NpXI[index_in_shell]*volume[index_in_shell]).sum()/dvolume #X-ray (bin1) photons / shell volume
    if NpXII is not None: NpXII_ave = (NpXII[index_in_shell]*volume[index_in_shell]).sum()/dvolume #X-ray (bin2)  photons / shell volume
    if NpXIII is not None: NpXIII_ave = (NpXIII[index_in_shell]*volume[index_in_shell]).sum()/dvolume #X-ray (bin3)  photons / shell volume    


    #1D変数にデータを格納
    dM1D[i] = dmass.to_value('Msun')
    dV1D[i] = dvolume.to_value('pc**3')
    rgas1D[i] = r_ave.to_value('pc')
    rho1D[i] = rho_ave.to_value('g/cm**3')
    vx1D[i] = vx_ave.to_value('km/s')
    vy1D[i] = vy_ave.to_value('km/s')
    vz1D[i] = vz_ave.to_value('km/s')
    vr1D[i] = vr_ave.to_value('km/s')
    jx1D[i] = jx_ave.to_value('km/s*pc')
    jy1D[i] = jy_ave.to_value('km/s*pc')
    jz1D[i] = jz_ave.to_value('km/s*pc')    
    vturb1D[i] = np.sqrt(vturb2_ave.to_value('km**2/s**2'))
    prs1D[i] = prs_ave.to_value('g/cm/s**2')
    T1D[i] = temp_ave.to_value('K')
    yHI1D[i] = yHI_ave.to_value('1')
    yHII1D[i] = yHII_ave.to_value('1')
    yH21D[i] = yH2_ave.to_value('1')
    Zm1D[i] = Zm_ave.to_value('1')
    dEkin1D[i] = dEkin.to_value('erg')
    dEth1D[i] = dEth.to_value('erg')
    dMom1D[i] = dMom.to_value('Msun*km/s')        
    # if NpLW is not None: NpLW1D[i] = NpLW_ave.to_value('cm**-3')
    # if NpHI is not None: NpHI1D[i] = NpHI_ave.to_value('cm**-3')
    # if NpHeI is not None: NpHeI1D[i] = NpHeI_ave.to_value('cm**-3')
    # if NpHeII is not None: NpHeII1D[i] = NpHeII_ave.to_value('cm**-3')
    # if NpXI is not None: NpXI1D[i] = NpXI_ave.to_value('cm**-3')
    # if NpXII is not None: NpXII1D[i] = NpXII_ave.to_value('cm**-3')
    # if NpXIII is not None: NpXIII1D[i] = NpXIII_ave.to_value('cm**-3')

    if NpFUV is not None: NpFUV1D[i] = NpFUV_ave
    if NpLW is not None: NpLW1D[i] = NpLW_ave
    if NpHI is not None: NpHI1D[i] = NpHI_ave
    if NpHeI is not None: NpHeI1D[i] = NpHeI_ave
    if NpHeII is not None: NpHeII1D[i] = NpHeII_ave
    if NpXI is not None: NpXI1D[i] = NpXI_ave
    if NpXII is not None: NpXII1D[i] = NpXII_ave
    if NpXIII is not None: NpXIII1D[i] = NpXIII_ave    

    #print ('i,rbin[i],dN,dmass,rho: ',i,rbin[i],dN,dmass,dmass/dvolume)

#Menc
Menc_prev=0
for i in range(Nr):
    Menc1D[i]=Menc_prev+dM1D[i]
    Menc_prev = Menc1D[i]


#-------------- particleデータ ----------------#
#DM
mDM = sphere['DM','particle_mass']
xDM = sphere['DM','particle_position_x']
yDM = sphere['DM','particle_position_y']
zDM = sphere['DM','particle_position_z']
#pop2
mpop2 = sphere['star','particle_mass']
xpop2 = sphere['star','particle_position_x']
ypop2 = sphere['star','particle_position_y']
zpop2 = sphere['star','particle_position_z']
#pop3
mpop3 = sphere['POPIII','particle_mass']
xpop3 = sphere['POPIII','particle_position_x']
ypop3 = sphere['POPIII','particle_position_y']
zpop3 = sphere['POPIII','particle_position_z']

#particleの半径
rDM = np.sqrt((xDM-center[0])**2+(yDM-center[1])**2+(zDM-center[2])**2).to_value('pc') #ndarray in pc
rpop2 = np.sqrt((xpop2-center[0])**2+(ypop2-center[1])**2+(zpop2-center[2])**2).to_value('pc') #ndarray in pc
rpop3 = np.sqrt((xpop3-center[0])**2+(ypop3-center[1])**2+(zpop3-center[2])**2).to_value('pc') #ndarray in pc

#1D変数 (nan初期化)
MDMenc1D = np.full(Nr,np.nan)
Mpop2enc1D = np.full(Nr,np.nan)
Mpop3enc1D = np.full(Nr,np.nan)
rhoDM1D = np.full(Nr,np.nan)
rhopop21D = np.full(Nr,np.nan)
rhopop31D = np.full(Nr,np.nan)


for i in range(Nr):
    #periodic boundaryを超えたら解析終了 (そういう場合は存在しないことになっている)
    #if rbnd[i+1] > r_comp_bnd.to_value('pc'): break

    #シェルに含まれるmass
    dmassDM = mDM[(rbnd[i] < rDM) & (rDM < rbnd[i+1])].sum()
    dmasspop2 = mpop2[(rbnd[i] < rpop2) & (rpop2 < rbnd[i+1])].sum()
    dmasspop3 = mpop3[(rbnd[i] < rpop3) & (rpop3 < rbnd[i+1])].sum()

    #シェルのvolume 
    dvolume = 4.*np.pi * rbin[i]**2 * (rbnd[i+1]-rbnd[i]) * cgs_pc**3   #dv = 4 pi r^2 dr (in cgs)

    #density
    rhoDM1D[i] = dmassDM.to_value('g')/dvolume #in g/cm3
    rhopop21D[i] = dmasspop2.to_value('g')/dvolume #in g/cm3
    rhopop31D[i] = dmasspop3.to_value('g')/dvolume #in g/cm3    

    #enclosed mass
    if i == 0:
        MDMenc1D[i] = dmassDM.to_value('Msun') #半径内のmassを全てカウント
        Mpop2enc1D[i] = dmasspop2.to_value('Msun') #半径内のmassを全てカウント
        Mpop3enc1D[i] = dmasspop3.to_value('Msun') #半径内のmassを全てカウント
    else:
        MDMenc1D[i] = MDMenc1D[i-1] + dmassDM.to_value('Msun')
        Mpop2enc1D[i] = Mpop2enc1D[i-1] + dmasspop2.to_value('Msun')
        Mpop3enc1D[i] = Mpop3enc1D[i-1] + dmasspop3.to_value('Msun')    

######################################################
#                 プロット作成 　　　                  #
######################################################

#######################
# 共通のsetup用関数
#######################
def setup_fig_common(fig, ax):
    ax.set_position([0.2,0.2,0.6,0.5])

    #use log scale
    ax.set_xscale('log')
    ax.set_yscale('log')

    #set x-axis
    ax.set_xlabel('r [pc]')

    if args.rmin is not None:
        rmin_plot = rmin
    else:
        rmin_plot = rbin[0]*0.9
    if args.rmax is not None:
        rmax_plot = rmax
    else:
        rmax_plot = rbin[-1]*1.1
    ax.set_xlim(rmin_plot,rmax_plot)

    #余白に情報を書き込み
    #fig=ax.figure #axesの所属しているfigureを取得

    #プロット対象
    if outname_prefix == "sim":
        txt="simulation box"
    elif outname_prefix[:4] == "halo":
        txt= r"halo {:}:".format(i_obj) + "\n" + \
            r"$M_{{vir}} = {:.2g}\ M_\odot, r_\mathrm{{vir}} = {:3.1f}\ \mathrm{{kpc}}$".format(float(mass_obj),float(rvir_obj))
    elif outname_prefix[:4] == "dmax":
        txt= r"halo {:} at nHmax = {:.2e}:".format(i_obj,nHmax) + "\n" + \
            r"$M_{{vir}} = {:.2g}\ M_\odot, r_\mathrm{{vir}} = {:3.1f}\ \mathrm{{kpc}}$".format(float(mass_obj),float(rvir_obj))
    elif outname_prefix[:3] == "idp":
        txt= r"idp {:}, type {:}:".format(i_obj,star_type) + "\n" + \
            r"$ M_\mathrm{{star}} = {:4.1f}\ M_\odot, z_\mathrm{{form}} = {:6.2f}$".format(float(mass_obj),birth_redshift_obj)
    else:
        txt="something wrong?"    
    fig.text(0.01,0.90,txt, size=8)

    #step数/プロット幅/プロット中心/redshift
    fig.text(0.01,0.85,"#{:}".format(step), size=8)  #step数
    fig.text(0.01,0.81,"radius={:}".format(radius), size=8) #プロット幅
    fig.text(0.01,0.77,"cen=[{:.7f}, {:.7f}, {:.7f}]".format(float(center[0]),float(center[1]),float(center[2])), size=8) #プロットの中心
    #fig.text(0.01,0.73,"z={:.8f}".format(current_redshift),transform=fig.transFigure, size=8) #redshift
    fig.text(0.01,0.73,"z={:.8f}, tUniv={:.9e} yr".format(current_redshift,tUniv),transform=fig.transFigure, size=8) #redshift

    #file info
    fig.text(0.01, 0.01, infofile_fp, transform=fig.transFigure, size=8) 

    #particle情報
    # fig.text(0.5,0.95,"particle # (DM, Pop2, Pop3, SN, dead, BH)", size=8) 
    # fig.text(0.5,0.92,'= {:}, {:}, {:}, {:}, {:}, {:}'.format(N_DM, N_pop2, N_pop3,N_sn,N_dead,N_BH), size=8) 
    # fig.text(0.5,0.87,'particle mass [Msun] (DM, Pop2, Pop3_tot)', size=8)
    # fig.text(0.5,0.84,'= {:.2e},  {:.2e},  {:.2e}'.format(M_DM.to_value() ,M_pop2.to_value() ,(M_pop3+M_sn+M_dead+M_BH).to_value()), size=8)          
    fig.text(0.5,0.95,"particle # (DM, Pop2, Pop3, BH, SFC, PSC)", size=8) 
    fig.text(0.5,0.92,'= {:}, {:}, {:}, {:}, {:}, {:}'.format(N_DM, N_pop2,N_pop3,N_BH,N_SFC,N_PSC), size=8) 
    fig.text(0.5,0.87,'particle mass [Msun] (DM, Pop2, Pop3)', size=8)
    fig.text(0.5,0.84,'= {:.2e},  {:.2e},  {:.2e}'.format(M_DM.to_value() ,M_pop2.to_value() ,M_pop3.to_value()), size=8)

#######################
# 実際にプロットを作成
#######################


#-------- enclosed mass ----------#
fig, ax = plt.subplots()
cmap = plt.get_cmap("tab10") 
setup_fig_common(fig, ax)

#BE mass (w/ p_ext = p)
M_sol = 1.9891e+33 #solar mass
c_G = 6.6726e-08 #Newton's constant
MBE = 1.18 * np.power(prs1D,1.5) / np.power(rho1D, 2) / c_G**1.5 / M_sol

#plot
ax.plot(rbin,Menc1D,label='gas')
ax.plot(rbin,MDMenc1D,label='DM')
if np.max(Mpop2enc1D+Mpop3enc1D) > 0:
    ax.plot(rbin,Mpop2enc1D+Mpop3enc1D,label='star')
    ax.plot(rbin,Menc1D+Mpop2enc1D+Mpop3enc1D,'--',label='gas+star')
ax.plot(rbin,MBE,label='M_BE',color=cmap(4))
ax.legend()

#set y-axis
from matplotlib.ticker import LogLocator 
ax.set_ylabel('Mass [Msun]')
ymin,ymax=ax.get_ylim()
#ax.set_ylim(2e1,max(ymax,1e10))
#ax.set_ylim(2e1,max(ymax,1e10))
#ax.set_ylim(1e6,max(ymax,1e10)) #for debug
ax.yaxis.set_major_locator(LogLocator(base=10., numticks=20))

# #KS DEBUG
# for i in range(len(Menc1D)):
#     print ('i, rbin, Menc1D: ', i, rbin[i], Menc1D[i])

#output figure
outname = outname_prefix+'_1DMenc_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)


#-------- density ----------#
fig, ax = plt.subplots()
setup_fig_common(fig, ax)

#plot
ax.plot(rbin,rho1D,label='gas')
ax.plot(rbin,rhoDM1D,label='DM')
ax.plot(rbin,rhopop21D+rhopop31D,label='star')
ax.legend()

#set y-axis
from matplotlib.ticker import LogLocator 
ax.set_ylabel('rho [g/cm-3]')
ymin,ymax=ax.get_ylim()
ax.set_ylim(1e-27,max(ymax,1e-18))
ax.yaxis.set_major_locator(LogLocator(base=10., numticks=20))

#output figure
outname = outname_prefix+'_1Drho_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)


#-------- number density ----------#
fig, ax = plt.subplots()
setup_fig_common(fig, ax)

#plot
rho2nH = XH_RAMSES/mH_RAMSES.to_value('g')
ax.plot(rbin,rho1D*rho2nH)

#set y_axis
ax.set_ylabel('nH [cm-3]')

#output figure
outname = outname_prefix+'_1DnH_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)


#-------- temperature ----------#
fig, ax = plt.subplots()
setup_fig_common(fig, ax)

#plot
ax.plot(rbin,T1D)

#set y-axis
ax.set_ylabel('T [cm-3]')
ymin,ymax=ax.get_ylim()
ax.set_ylim(min(ymin,1e1),max(ymax,1e5))

#output figure
outname = outname_prefix+'_1DT_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)


#-------- velocities ----------#
fig, ax = plt.subplots()
cmap = plt.get_cmap("tab10") 
setup_fig_common(fig, ax)

#Kepler velocity
M_sol = 1.9891e+33 #solar mass
c_G = 6.6726e-08 #Newton's constant
pc = 3.08568e+18 #parsec
vKep = np.sqrt((c_G*M_sol*(Menc1D+MDMenc1D+Mpop2enc1D+Mpop3enc1D)) / (rbin*pc)) / 1e5 #in km/s
vesc = np.sqrt(2e0) * vKep
cs1D = np.sqrt(prs1D/rho1D)*1e-5 #in km/s

# print ('vr1D: ', vr1D)
# print ('vphi1D: ', vphi1D)
# print ('vt1D: ', vt1D)
vrot1D = np.sqrt(jx1D**2+jy1D**2+jz1D**2)/rgas1D

#plot
ax.plot(rbin,-vr1D,'-',color=cmap(0),label=r'$v_r$ (in/out)')
ax.plot(rbin,vr1D,'--',color=cmap(0))
ax.plot(rbin,vrot1D,'-',color=cmap(1),label=r'$v_\mathrm{rot}$')
ax.plot(rbin,vturb1D,'-',color=cmap(2),label=r'$v_\mathrm{turb}$')
#ax.plot(rbin,vKep,':',color=cmap(3),label=r'$v_{Kep}$')
ax.plot(rbin,vesc,':',color=cmap(3),label=r'$v_{esc}$')
ax.plot(rbin,cs1D,':',color=cmap(4),label=r'$c_{s}$')
ax.legend()

print ("vr1D: ", vr1D.max())
print ("vrot1D: ", vrot1D.max())
print ("vturb1D: ", vturb1D.max())
print ("vesc: ", vesc.max())
ymax = max(np.abs(vr1D).max(), vrot1D.max(), vturb1D.max(), vesc.max())

#set y-axis
ax.set_ylabel('v [km/s]')
#ymin,ymax=ax.get_ylim()
#print ("ymin,ymax: ", ymin,ymax)
ax.set_ylim(1e-1,ymax*2)
#ax.set_ylim(1e-1,1e2)  #for debug

#output figure
outname = outname_prefix+'_1Dv_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)

#-------- chemical compositions ----------#
fig, ax = plt.subplots()
setup_fig_common(fig, ax)

#plot
ax.plot(rbin,yHI1D,label='yHI')
ax.plot(rbin,yHII1D,label='yHII')
ax.plot(rbin,yH21D,label='yH2')
ax.plot(rbin,np.maximum(Zm1D,1e-9),label='max(Z,1e-9)')
ax.legend()

#set y-axis
ax.set_ylabel('yi = ni/nH, Z [Zsun]')
ax.set_ylim(1e-10,3e0)
ax.yaxis.set_major_locator(LogLocator(base=10., numticks=20))

#output figure
outname = outname_prefix+'_1Dchem_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)

#-------- photon densities ----------#
fig, ax = plt.subplots()
setup_fig_common(fig, ax)

#plot
if NpFUV is not None: ax.plot(rbin,NpFUV1D,label='FUV')
if NpLW is not None: ax.plot(rbin,NpLW1D,label='LW')
if NpHI is not None: ax.plot(rbin,NpHI1D,label='HI')
if NpHeI is not None: ax.plot(rbin,NpHeI1D,label='HeI')
if NpHeII is not None: ax.plot(rbin,NpHeII1D,label='HeII')
if NpXI is not None: ax.plot(rbin,NpXI1D,label='X1 (200-400eV)')
if NpXII is not None: ax.plot(rbin,NpXII1D,label='X2 (400-800eV)')
if NpXIII is not None: ax.plot(rbin,NpXIII1D,label='X3 (800-1600eV)')

ax.legend()

#set y-axis
ax.set_ylabel('Nphoton [cm-3]')
ymin,ymax=ax.get_ylim()
ax.set_ylim(1e-10,max(ymax,1e4))
ax.yaxis.set_major_locator(LogLocator(base=10., numticks=20))

#output figure
outname = outname_prefix+'_1Dphoto_s{:}.png'.format(step)
print ('outputting ',outname)
plt.savefig(outname)


#-------- save data ----------#
#output name
outname = outname_prefix+'_gas1D_s{:}.dat'.format(step)
#header for output file
ofl = open(outname,'w')
ofl.write('#1D profile for info_file = {:}\n'.format(infofile_fp))
ofl.write('#tUniv_yr={:.12e}\n'.format(tUniv))
ofl.write('#i, Ncell, rbin [pc], rgas [pc],  nH [cm-3], T [K], Menc [Msun], vr [km/s], vturb [km/s], cs [km/s], v[xyz] [km/s], j_[xyz] [cm^2/s], dEkin [erg], dEth [erg], dMom [Msun*km/s]\n')

for i in range(Nr):
    fmt='{:3d} {:5d}' + ' {:.6e}'*17 + '\n'
    ofl.write(fmt.format(i, Ncell1D[i], rbin[i], rgas1D[i], rho1D[i]*rho2nH, T1D[i], 
                         Menc1D[i], vr1D[i], vturb1D[i], cs1D[i],
                         vx1D[i], vy1D[i], vy1D[i], jx1D[i], jy1D[i], jz1D[i],
                         dEkin1D[i], dEth1D[i], dMom1D[i]))

ofl.close()

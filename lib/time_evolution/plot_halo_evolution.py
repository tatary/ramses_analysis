# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   ytを使ってハロー形成史のプロットを作成 (銀河形成史のDM only版)
#   DM質量、ビリアル半径を取得しプロット
#
# Example:
#    python plot_halo_evolution.py workdir -dd datadir
#
# Input:
#      workdir: working directory
#      -dd datadir: data directory (assumed to be the same as workdir in default)
#      -obj object_type: object type (halo or sim or zoom)
#      -id object_id: object id (mass order for halo; birth redshift order for star)
#      -sb step_begin: initial step
#      -se step_end: final step
#      -s skip: interval of steps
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
#an
#
if 'an' in hostname: #anという文字列がhostnameに含まれれば
    print ("\n*** configuration for an used ***\n", flush=True)
    DWARFDIR = '~/ramses/dwarf'
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
#
#その他 (MBPを想定)
#
else:
    print ("\n*** configuration for MBP or others used ***\n", flush=True)
    DWARFDIR = '~/projects/dwarf'
    import matplotlib
#---------------------------------------------------#
#---------------------------------------------------#

#-------- imoprt libraies --------#

#environment dependent setup
#set DWARFDIR, PYTHON, import matplotlib
# from ..env_dep_setup import DWARFDIR,PYTHON,FFMPEG
#lib_path = DWARFDIR+'/python/lib'
#-------- set local library path --------#
import sys
filedir = __file__.rsplit('/',1)[0]
lib_path=filedir+'/..' #time_evolutionの1つ上のディレクトリ
sys.path.append(lib_path)

import numpy as np
import subprocess
import sys
import glob
import linecache
import os
import re
from multiprocessing import Process, Lock, Queue
import argparse
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import scipy
import time
import yt

#from yt.extensions.astro_analysis.halo_analysis.api import HaloCatalog
#上の書き方だとp.annotate_halo()でエラーが発生、plot_modifications.py内でis_instanceの書き方に不整合？
from yt.extensions.astro_analysis.halo_analysis.halo_catalog import HaloCatalog
from yt.extensions.attic.halo_mass_function.api import *

#local library
#sys.path.append(os.path.expanduser(DWARFDIR+'/python/lib'))

#scale factorのtableを取得するための関数
from get_scale_factor_table import get_scale_factor_table

#------------------------------   paser  ----------------------------#
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description='''generate movie for general analysis of Ramses data'''
)
parser.add_argument('workdir',help='working directory')
parser.add_argument('-dd', '--datadir',  type=str, default='',
                    help='name of data directory (default: same as workdir)')
parser.add_argument('-obj', '--object_type',  type=str, default='halo',
                    help='object type (sim, halo, zoom)')
parser.add_argument('-id', '--object_id',  type=int, default=1,
                    help='object id (mass order for halo)')
parser.add_argument('-s','--skip', type=int, default=1,
                    help="num of steps skipping data")
parser.add_argument('-sb', '--step_begin', type=int, default=-1,
                    help='beginning step (default: -1 --> from the beginning of files)')
parser.add_argument('-se', '--step_end', type=int, default=-1,
                    help='end step (default: -1 --> to the end of files)')
parser.add_argument('-np','--n_process',  type=int, default=1,
                    help="number of processes (number of python call)")
parser.add_argument('-hcen', "--halo_center", default='bary',
                    help='halo center used for plot center: either bary (barycenter) or hf (halo finder)')

args = parser.parse_args()

#--------- initialization ------------#

#workdir
workdir=os.path.expanduser(args.workdir) #working directory
workdir = os.path.abspath(workdir) #full pathに変換

#datadirを定義
if args.datadir == '':
    datadir=workdir 
else:
    datadir=os.path.expanduser(args.datadir)
datadir = os.path.abspath(datadir) #full pathに変換

#解析する天体の種類 (sim, halo or star)
object_type=args.object_type
if object_type not in ["sim", "halo", "zoom"]:
    print ('object type should be either sim(ulation box), halo, or zoom (region), but %s is specified\nexiting...'%object_type)
    sys.exit()
#天体のid
i_obj = args.object_id

if object_type == "sim":
    outname_prefix = "sim"
elif object_type == "zoom":    
    outname_prefix = "zoom"
elif object_type == "halo":
    outname_prefix = "halo%d"%i_obj

#利用するステップ番号
ibeg = int(args.step_begin) #何番目のファイルから使うか
iend = int(args.step_end)   #何番目のファイルまで使うか
iskip=int(args.skip)        #何ファイル毎に使うか

#------------ set steps used for movie ------------#
#modify steps based on parameters
if ibeg >= 0:
    print ("only data with step >= %d are considered"%ibeg, flush=True)
if iend >= 0:
    print ("only data with step <= %d are considered"%iend, flush=True)
if iskip != 1:
    print ("only data with mod(step,%d) == 0 are considered"%iskip, flush=True)


#----- outputディレクトリのリストからstepのリストを作成 ------#
output_dirs = glob.glob(datadir+'/output_*')

if len(output_dirs) == 0:
    print ("no output directory found in %s"%datadir, flush=True)

steps=[0]*len(output_dirs) #配列を確保
for i in range(len(output_dirs)):
    steps[i] = int((output_dirs[i].split('_')[-1])) # e.g output_00001 -> 000001
steps =  sorted(steps) #ソート

steps_org=steps[:]
steps=[]
for step in steps_org:
    if ibeg >= 0:
        if step < ibeg: continue
    if iend >= 0:
        if step > iend: continue
    #stepのskipによるmodがzeroでなければそのデータをスキップ
    if step%iskip != 0: continue
    steps.append(step)

stot = len(steps)
print ("stot, steps: ",stot, steps, flush=True)


######################################################
# yt関連の設定
#####################################################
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


######################################################
# 各ステップで共通のパラメータの読み込み
# - 何かしらstepを与えてファイルを読み込む
######################################################
def read_parameter(step):

    #infoファイル
    infofile="output_%05d/info_%05d.txt"%(int(step),int(step))
    infofile_fp = os.path.abspath(datadir+"/"+infofile) #full path
    print ("\nread parameters from info file: %s\n"%infofile_fp, flush=True)

    # #info ファイルの存在チェック
    # if not os.path.isfile(datadir+'/'+infofile):
    #     print ("{:} not found\ncannot read meta data\ntry next step...".format(datadir+'/'+infofile, step), flush=True)
    #     return None

    #infoファイルのロード
    ds = yt.load(infofile_fp, fields=FIELDS, extra_particle_fields=EPF)        

    #meta data
    hubble_constant  = ds.hubble_constant                  #hubble_constant h [100 km/s/Mpc]
    omega_m = ds.omega_matter                              #omega matter
    omega_l = ds.omega_lambda                              #omega lambda
    boxsize_in_cMpc_h = ds.domain_width.in_units('Mpccm/h')[0] #boxsize in [cMpc/h]

    print ('omega_m = {:.4e}, omega_l = {:.4e}, h = {:.4e}, boxsize = {:.4e}'.format(
        omega_m,omega_l,hubble_constant, boxsize_in_cMpc_h), flush=True)    

    #refvar = ivar10 should exist in zoom run    
    is_zoom = 'ivar10' in dir(ds.fields.ramses) 

    return omega_m, omega_l, hubble_constant, is_zoom

#############################################################
# z -> tUnivの変換のための関数
# クロージャを使うことで、scale_factor_tableの作成を一回に限る (一回につき数秒かかかるので)
#############################################################
#線形補間でredshiftからtUniv[yr]を計算
def gen_redshift_to_tUniv(Omega_m,Omega_l,hubble):
    cgs_yr = 3.1556926e7          # 1年 (in s)
    cgs_pc = 3.08568e18           # pc (in cm)
    H0_invsec = hubble*1e2*1e5/(1e6*cgs_pc) #hubble constant h [100 km/s Mpc-1] -> 1/sec

    #get_scale_factor_table.pyの関数を呼び出してcode timeとaexpの対応を取得
    #注意: シミュレーションの宇宙論パラメータとtableを作成する際の宇宙論パラメータが異なると結構 (factor ~ 2くらい) 値がずれることがあるので注意
    aexp_frd,hexp_frd,tau_frd,t_frd = get_scale_factor_table(Omega_m,Omega_l,hubble_constant*100)

    #過去から現在への順に並んだnumpy arrayに変換
    aexp_frd = np.array(aexp_frd[::-1])
    t_frd = np.array(t_frd[::-1])

    #KS DEBUG
    # for i in range(len(aexp_frd)):
    #     print ('i, a, z, t[Myr]: ', i, aexp_frd[i], 1./aexp_frd[i]-1, (t_frd[i]-t_frd[0])/H0_invsec/cgs_yr/1e6)


    def comp_tUniv(zred):
        aexp = 1. / (zred + 1.)
        if aexp < aexp_frd[0] or aexp_frd[-1] < aexp:
            print ("aexp is not within the range given by the table {:}\naexp = {:}, aexpmin = {:}, aexpmax = {:}\nexiting...".format(
                friedman_file, aexp, aexp_frd[0], aexp_frd[-1]))
            sys.exit()

        i0 = np.where(aexp_frd < aexp)[0][-1] #aexpを超えない最大のindex
        i1 = i0+1
        #print (aexp, aexp_frd[i0], aexp_frd[i1])
        time = (aexp - aexp_frd[i0]) /  (aexp_frd[i1] - aexp_frd[i0]) * (t_frd[i1] - t_frd[i0]) \
            + t_frd[i0]
        tUniv0 = t_frd[0] * 1./H0_invsec / cgs_yr #tableの最初の時刻を0とする (z~1e4)
        tUniv = time * 1./H0_invsec / cgs_yr - tUniv0
        # print ("t_Univ = {:.3e} yr at zred =  {:.3e}, t_Univ0 = {:.3e} yr at present".format(tUniv, zred, -tUniv0))    
        return tUniv
    return comp_tUniv

######################################################
# 与えられたステップのデータを読み込む関数
######################################################
#
# - infoファイルとハローカタログからデータを取得
# - virial半径内の各質量も取得
# - 引数
#  * step: ステップ数
#  * q: multiprocessingにおいて、データを格納する際に利用 (オプション変数)
# - 返り値
#  * data_step: そのステップのデータ、うまく読み込めない場合はNoneを返す
#
######################################################
#def read_step(step):
def read_step(step,q=None):    
    #--------------------------------
    #ファイルの存在チェック/読み込み
    #--------------------------------
    #------------ infoファイル -------------#
    infofile="output_%05d/info_%05d.txt"%(int(step),int(step))
    infofile_fp = os.path.abspath(datadir+"/"+infofile) #full path

    print ("\ninfofile (full path):%s"%infofile_fp, flush=True)

    #info ファイルの存在チェック
    if not os.path.isfile(datadir+'/'+infofile):
        print ("{:} not found\nskip step {:}".format(datadir+'/'+infofile, step), flush=True)
        if q is not None:
            q.put(None,block=False) #for multiprocessing
            return
        else:
            return None

    #infoファイルのロード
    ds = yt.load(infofile_fp, fields=FIELDS, extra_particle_fields=EPF)

    #------------ ハローカタログ -------------#
    #Rockstar -> FOF -> HOPの順で読み込めるか調べる
    #どれも存在しなければ、hc_found = False
    if object_type == "halo":

        #解析済みデータ保存用のサブディレクトリ
        anldir=workdir+"/"+"analysis/%05d"%int(step)
        print ("analysis directory (full path):%s"%anldir, flush=True)

        #カタログ名
        hc_name_rock = anldir+'/'+"halo_catalogs_rock/catalog/catalog.0.h5"
        hc_name_fof = anldir+'/'+"halo_catalogs_fof/catalog/catalog.0.h5"
        hc_name_hop = anldir+'/'+"halo_catalogs_hop/catalog/catalog.0.h5"

        #ハローカタログを順番に探査して存在をチェック
        if os.path.isfile(hc_name_rock):     #Rockstarハローカタログが存在するなら
            hc_name = hc_name_rock
            hc_found = True
        elif os.path.isfile(hc_name_fof):     #FOFハローカタログが存在するなら
            hc_name = hc_name_fof
            hc_found = True
        elif os.path.isfile(hc_name_hop):     #HOPハローカタログが存在するなら
            hc_name = hc_name_hop
            hc_found = True
        else:                                 #ハローカタログが存在しないなら
            hc_found = False

        if not hc_found:
            print ("halo catalog not found\nskip step {:}".format(step), flush=True)
            if q is not None:
                q.put(None,block=False) #for multiprocessing
                return
            else:
                return None

        #ハローカタログのロード
        if hc_found:
            hds = yt.load(hc_name)
            hc = HaloCatalog(halos_ds=hds,output_dir=anldir+'/'+"halo_catalogs_reloaded/catalog")

    #--------------- オブジェクトの取得 -----------------#
    #------- wholeの場合 -------#
    if object_type in ["sim","zoom"]:
        #全領域で計算
        print ('\n** around simulation box center')
        #計算領域の中心 in code_unit
        pos_obj = yt.YTArray([0.5,0.5,0.5],input_units='code_length',registry = ds.unit_registry)

        #limit to zoom region
        if object_type  == 'zoom':
            #refvar > 0.5の領域を完全に含む立方体を求める
            ad = ds.all_data()
            refvar = ad['ramses','var10']     #variable for refinement (refvar > some_threshold can be refined)
            x = ad['gas','x']-pos_obj[0]      #relative to center
            y = ad['gas','y']-pos_obj[1]      #relative to center
            z = ad['gas','z']-pos_obj[2]      #relative to center
            width = max(abs(x[refvar].min()),  x[refvar].max(),
                        abs(y[refvar].min()),  y[refvar].max(),
                        abs(z[refvar].min()),  z[refvar].max()).in_units('kpc')
            print ('zoom region with Lbox = {:.4e}'.format(width))
            
        #entire box
        else:
            boxsize_in_kpc = ds.domain_width.in_units('kpc')[0] #boxsize in [kpc]
            width = boxsize_in_kpc

            print ('entire region with Lbox = {:.4e}'.format(width))            

        #解析に利用する領域を定義 (全データを利用)
        left_edge = pos_obj[:] - width #boxの左下を定義
        right_edge = pos_obj[:] + width #boxの右上を定義       
        region = ds.box(left_edge,right_edge)
        
        #dummy value (for compalitibility with the current data format)
        mvir_obj = ds.quan(-1.0,'Msun')  #dummy
        rvir_obj =  width  #dummy
        




    #------- haloの場合 -------#
    elif object_type == "halo":
        #(i_obj)番目に重たいハローを取得
        ad_hc=hc.halos_ds.all_data()
        Nhalo = len(ad_hc['particle_mass'])
        if i_obj > Nhalo:
            print ("i_obj = {:} but the total nubmer of halo = {:}\nexiting...".format(i_obj,Nhalo))
            sys.exit()    

        arg_halo=np.argsort(ad_hc['particle_mass'])[-(i_obj)] # 対応するハローのindex
        mvir_obj=ad_hc['particle_mass'][arg_halo].in_units('Msun')
        pos_obj=ad_hc['particle_position'][arg_halo]
        rvir_obj=ad_hc['virial_radius'][arg_halo].in_units('kpc')

        #halos_dsのcode_lengthが1となっていて、単純にcenter=pos_objとすると不整合が生じるのでunit registryを変更
        #他の量については、plot時の影響は無さそうなのでこのままでok
        pos_obj = yt.YTArray(pos_obj.in_units('cm'),input_units='cm',registry = ds.unit_registry).in_units('code_length')
        radius_obj = rvir_obj


        print ('\n** read %d th most massive halo **'%(i_obj))
        print ('mass: %4.2e Msun'%(mvir_obj))    
        print ('position: ', pos_obj)
        print ('virial radius: ', rvir_obj)

        #reset center if args.halo_center is given
        if args.halo_center == 'bary':     
            region = ds.sphere(pos_obj,rvir_obj)

            mass = region['DM','particle_mass']
            posx = region['DM','particle_position_x']
            posy = region['DM','particle_position_y']
            posz = region['DM','particle_position_z']        

            m_halo = mass[:].sum()
            x_gc = (posx[:]*mass[:]).sum()/m_halo
            y_gc = (posy[:]*mass[:]).sum()/m_halo
            z_gc = (posz[:]*mass[:]).sum()/m_halo

            #重心を密度最大点に設定
            pos_obj = yt.YTArray([x_gc,y_gc,z_gc])

            print ('plot center is set to the position of gravity center: ', pos_obj, ', halo mass: ', m_halo.in_units('Msun'))

        #解析に利用する領域を定義
        region = ds.sphere(pos_obj,rvir_obj) #viraial半径の球を取得

    #--------------------------------
    #データの読み込み
    #--------------------------------
    #redshiftを取得
    current_redshift = ds.current_redshift                 #redshift

    #mass of particles in virial radius
    Mdm = region['DM','particle_mass'].in_units('Msun').sum()                 #DM particles
    Mpop2 = region['star','particle_mass'].in_units('Msun').sum()             #Pop II stars
    Mpop3 = region['POPIII','particle_mass'].in_units('Msun').sum()           #living Pop III stars
    Msupernova = region['supernova','particle_mass'].in_units('Msun').sum()   #Pop III stars taking place SNe
    Mdead = region['dead','particle_mass'].in_units('Msun').sum()             #Pop III stars after SNe
    Mbh = region['BH','particle_mass'].in_units('Msun').sum()                 #Pop III remnant BHs

    #mass of gas in virial radius
    Mgas = region['gas','cell_mass'].in_units('Msun').sum()                     #gas

    #number of BHs
    Nbh = len(region['BH','particle_mass'])

    #--------------------------------
    # データの格納
    #--------------------------------
    data_step = {}
    #時刻等
    data_step['step']=step
    data_step['zred']=current_redshift
    data_step['tUniv']=redshift_to_tUniv(current_redshift)/1e6 # in Myr
    #ハローの情報
    data_step['Mvir']=mvir_obj.to_value()
    data_step['Rvir']=rvir_obj.to_value()                      # in kpc
    data_step['position_x']=pos_obj[0].to_value()
    data_step['position_y']=pos_obj[1].to_value()
    data_step['position_z']=pos_obj[2].to_value()
    #virial半径内の情報
    data_step['Mdm'] = Mdm.to_value()
    data_step['Mpop2'] = Mpop2.to_value()    
    data_step['Mpop3'] = Mpop3.to_value()
    data_step['Mgas'] = Mgas.to_value()    
    data_step['Nbh'] = Nbh

    #KS DEBUG
    print ('pid = {:}, step = {:}, Mdm = {:.2e}, Mpop2 = {:.2e}, Mpop3 = {:.2e}, Nbh = {:}'.format(
        os.getpid(), step, Mdm, Mpop2, Mpop3, Nbh), flush=True)


    if q is not None: 
        q.put(data_step) #for multiprocessing
        return
    else:
        return data_step

##########################################################################
#                     各ステップのデータ解析を実行                           #
##########################################################################

#データコンテナの初期化
data_history = []

#パラメータの読み込み
for step in steps:
    #infoファイル
    infofile="output_%05d/info_%05d.txt"%(int(step),int(step))
    #info ファイルの存在チェック
    if not os.path.isfile(datadir+'/'+infofile):
        print ("{:} not found\ntry next step...".format(datadir+'/'+infofile, step), flush=True)
    else:
        omega_m, omega_l, hubble_constant, is_zoom = read_parameter(step) #最初にinfofileが見つかったステップでパラメータを取得
        break #一つ見つかれば完了
    if step == steps[-1]:
        print ('info_file not found in all given steps = {:}\nexiting...'.format(steps))
        sys.exit()

#クロージャを使ってtUnivをredshiftの関数として作成
redshift_to_tUniv = gen_redshift_to_tUniv(omega_m,omega_l,hubble_constant)

#zoom runかのチェック
if not is_zoom and object_type == 'zoom':
    print ('** ERROR ** this is not zoom run, but obj = zoom is chosen\nexiting...')
    sys.exit()

#-----------------------------------------------------------------------------
# ** Non-parallel Ver. **
#-----------------------------------------------------------------------------
# #データを読み込んでコンテナに格納
# for i in range(stot):
#     #与えられたステップのデータを読み込み
#     data_step = read_step(steps[i]) 
#     #データがうまく読み込めたら追加
#     if data_step is not None: 
#         data_history.append(data_step)

#-----------------------------------------------------------------------------
# ** Parallel Ver. **
#　少しややこしいが、Queueを使うことでサブプロセスで得られた結果をメインプロセスが取得可能
#-----------------------------------------------------------------------------
parallel_proc=[0]*stot
q = Queue()   #multi-processにおいて、計算結果をq.put()に格納

#KS DEBUG
print ('\n** Begin analysing data **\n',flush=True)

#ループを並列度毎に分割
n_process=args.n_process
for i0 in list(range(stot))[::n_process]:
    i1 = min(i0+n_process,stot) #[i0,i1]の範囲でループを回すことで、並列数以下のサイズを実現

    #プロセスを開始
    for i in range(i0,i1):
        parallel_proc[i] = Process(target=read_step, args=(steps[i],q))
        parallel_proc[i].start()

    #データを読み取り
    #queueのデータを取り出さないとプロセスが終われずデッドロックが発生するようなので注意
    for i in range(i0,i1): #並列数以下のサイズのループ
        data_step = q.get()
        print ('i, step, data_step: ', i, steps[i], data_step)
        if data_step is not None:  #データが存在するステップの場合は配列に格納
            data_history.append(data_step)

    #各cpuのプロセスが完了するまで待機
    for i in range(i0,i1):            
        parallel_proc[i].join()

#KS DEBUG
print ('\n** End of analysing data **\n',flush=True)


#データを若い順にソート (は終わった順でqに結果が入るため)
data_history_tmp = data_history
data_history = sorted(data_history_tmp, key=lambda x:x['step']) 
    
##########################################################################
#               解析データをファイル出力/プロット                            #
##########################################################################

# 時間発展の図/データはtime_evolutionディレクトリに保存
figdir=workdir+"/time_evolution/"
if not os.path.isdir(figdir):
    print ("create %s"%figdir, flush=True)
    os.makedirs(figdir) #ディレクトリが無ければ作成
print ("move to %s"%figdir, flush=True)
os.chdir(figdir)

#データの書き出し
print ("save history data...")
outname = '{:}_history.dat'.format(outname_prefix,i_obj)

print ("output {:}".format(outname))
with open(outname, mode='w') as f:
    f.write('#step, zred, tUniv[Myr], Mvir[Msun], Rvir[kpc], pos[code_length], Mdm, Mpop2, Mpop3, Mgas, Nbh\n')
    for data_step in data_history:
        f.write(('{:d}' + ' {:.6e}' + 3*' {:.3e}' + 3*' {:.12e}' + 4*' {:.3e}' + ' {:d}\n').format(
            data_step['step'],
            data_step['zred'],
            data_step['tUniv'],            
            data_step['Mvir'],
            data_step['Rvir'],
            data_step['position_x'],
            data_step['position_y'],
            data_step['position_z'],            
            data_step['Mdm'],
            data_step['Mpop2'],
            data_step['Mpop3'],
            data_step['Mgas'],
            data_step['Nbh']))


#------------------  プロット --------------------#
#get tUniv for some zred
zred_label=[30,20,16,14,12,11,10,9]
tUniv_label= [redshift_to_tUniv(zred)/1e6 for zred in zred_label] #in Myr
#print ('tUniv_label: ', tUniv_label)

#initialize data array
zred = np.zeros(len(data_history))
tUniv = np.zeros(len(data_history))
Mvir = np.zeros(len(data_history))
Rvir = np.zeros(len(data_history))
Mdm = np.zeros(len(data_history))
Mpop2 = np.zeros(len(data_history))
Mpop3 = np.zeros(len(data_history))
Mgas = np.zeros(len(data_history))
Nbh = np.zeros(len(data_history))

#set data array
for i,data_step in enumerate(data_history):
    zred[i] = data_step['zred']
    tUniv[i] = data_step['tUniv']
    Mvir[i] = data_step['Mvir']
    Rvir[i] = data_step['Rvir']
    Mdm[i] = data_step['Mdm']
    Mpop2[i] = data_step['Mpop2']
    Mpop3[i] = data_step['Mpop3']
    Mgas[i] = data_step['Mgas']    
    Nbh[i] = data_step['Nbh']    



#create fig/ax/ax2 with common setups
# - ax2 is ax for top xaxis
def fig_ax_common():
    tmin = 1e2 #initial time in Myr
    tmax = 5.7e2 #final time in Myr    
    fig, ax = plt.subplots()

    #ax
    ax.set_position([0.2,0.2,0.6,0.6])
    ax.set_xlabel(r'$t_\mathrm{univ}$ [Myr]')
    ax.set_xlim(tmin,tmax)
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(50.))    

    #ax2
    ax2 = ax.twiny()
    ax2.set_position([0.2,0.2,0.6,0.6])
    ax2.set_xticks(tUniv_label)
    ax2.set_xticklabels(zred_label)
    ax2.set_xlabel('z')
    ax2.set_xlim(tmin,tmax)

    #fig
    if outname_prefix == 'halo':
        fig.text(0.01, 0.95, 'halo{:}'.format(i_obj), transform=fig.transFigure, size=8)
    elif outname_prefix == 'sim': 
        fig.text(0.01, 0.95, 'simulation box', transform=fig.transFigure, size=8)         
    elif outname_prefix == 'zoom': 
        fig.text(0.01, 0.95, 'zoom region', transform=fig.transFigure, size=8)         

    fig.text(0.01, 0.02, '{:}'.format(datadir), transform=fig.transFigure, size=8) 

    return fig, ax, ax2

#-------- Mvir --------#
if object_type == 'halo':
    fig, ax, ax2 = fig_ax_common()
    ax.set_yscale('log')
    ax.set_ylabel(r'$M_\mathrm{vir}\ [M_\mathrm{sun}]$')

    #plot
    ax.plot(tUniv,Mvir)

    #output
    outname = '{:}_Mvir.png'.format(outname_prefix,i_obj)
    print ("output {:}".format(outname))
    plt.savefig(outname)

#-------- Rvir/Lbox --------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
if object_type == 'halo':
    ax.set_ylabel(r'$R_\mathrm{vir}\ [\mathrm{kpc}]$')
elif object_type in ['sim','zoom']:
    ax.set_ylabel(r'$L_\mathrm{box}\ [\mathrm{kpc}]$')

#plot
ax.plot(tUniv,Rvir)

#output
if object_type == 'halo':
    outname = '{:}_Rvir.png'.format(outname_prefix,i_obj)
elif object_type in ['sim','zoom']:
    outname = '{:}_Lbox.png'.format(outname_prefix,i_obj)
print ("output {:}".format(outname))
plt.savefig(outname)


#-------- each mass component --------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
ax.set_ylabel(r'$M\ [M_\mathrm{sun}]$')

#plot
#ax.plot(tUniv,Mvir, label='Mvir') #for debug
ax.plot(tUniv,Mdm, label='DM')
ax.plot(tUniv,Mpop2, label='Pop II')
ax.plot(tUniv,Mpop3, label='Pop III')
ax.plot(tUniv,Mgas, label='gas')
################################################
#  *** WARNING *** TENTATIVE  *** WARNING ***  #
################################################
Mbh_each = 1e2 #assume all BH particles have mass of 1e2 Msun
################################################
#  *** WARNING *** TENTATIVE  *** WARNING ***  #
################################################
ax.plot(tUniv,Nbh*1e2, label='BH')
ax.legend()

ymin,ymax=ax.get_ylim()
#ax.set_ylim(max(ymin,9e1),)
ax.set_ylim(9e1,)
from matplotlib.ticker import LogLocator 
ax.yaxis.set_major_locator(LogLocator(base=10., numticks=20))

#output
outname = '{:}_Meach.png'.format(outname_prefix,i_obj)
print ("output {:}".format(outname))
plt.savefig(outname)





    

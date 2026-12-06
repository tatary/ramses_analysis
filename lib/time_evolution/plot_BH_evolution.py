# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   ログファイル(logsp*)を読み取ってBHの時間進化プロットを作成
#    - M
#    - Mdot
#    - L
#
#
# Example:
#    python galaxy_formation.py workdir -dd datadir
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
parser.add_argument('-s','--skip', type=int, 
                    help="num of steps skipping data")
parser.add_argument('-sb', '--step_begin', type=int, 
                    help='beginning step')
parser.add_argument('-se', '--step_end', type=int,
                    help='end step')
parser.add_argument('-ta', '--time_ave', type=str, default='-1',
                    help='averaging time for calculation of mdot (not averaged if <0;  default =-1)')
parser.add_argument('-va', '--virtual_accretion',
                    help='consider virutal BH growth with given Mdot formula (BHL or SR20)')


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

#データの間引き
if args.step_begin is not None:
    print ("only data with step >= %d are considered"%args.step_begin, flush=True)
if args.step_end is not None:
    print ("only data with step <= %d are considered"%args.step_end, flush=True)
if args.skip is not None:
    print ("only data with mod(step,%d) == 0 are considered"%args.skip, flush=True)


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

#------ クロージャを使ってtUnivをredshiftの関数として作成 --------#
#cosmological parameters (TODO: automatic detection?)
hubble_constant  = 0.7                  #hubble_constant h [100 km/s/Mpc]
omega_m = 0.27                              #omega matter
omega_l = 0.73                              #omega lambda
#datadir の info ファイルが読めればそちらの値を使う
import ramses_compat
_cosmo = ramses_compat.read_cosmology(datadir)
if _cosmo is not None:
    omega_m, omega_l, hubble_constant = _cosmo
    print ("cosmological parameters from info file: omega_m = {:}, omega_l = {:}, h = {:}".format(omega_m, omega_l, hubble_constant))
else:
    print ("info file not found -> use default cosmological parameters: omega_m = {:}, omega_l = {:}, h = {:}".format(omega_m, omega_l, hubble_constant))
redshift_to_tUniv = gen_redshift_to_tUniv(omega_m,omega_l,hubble_constant)
vec_redshift_to_tUniv = np.vectorize(redshift_to_tUniv) #vectorize

##############################################################
# logfile読み取りのための関数
##############################################################
def read_logfile(isp):
    #ファイル名
    fn = '{:}/logsink{:}'.format(datadir,isp)
    print ('reading {:}'.format(fn))

    #ファイル読み込み    
    #arr = np.loadtxt(fn)
    arr = np.loadtxt(fn,ndmin=2) #自動で1D arrayにならないようにndminを指定

    #データ数
    ndata = len(arr[:,0])

    #与えられたパラメータに応じてデータの間引き 
    ibeg = 0  #最初のデータ
    iend = ndata #最後のデータ
    iskip = 1 #データ間隔
    if args.step_begin is not None:
        ibeg = max(ibeg,args.step_begin)
    if args.step_end is not None:
        iend = min(iend,args.step_end)
    if args.skip is not None:
        iskip = args.skip

    #get data
    fine_step= arr[ibeg:iend:iskip,1]
    zred= arr[ibeg:iend:iskip,2]
    Msink= arr[ibeg:iend:iskip,3]
    Mdot= arr[ibeg:iend:iskip,4]
    Lum= arr[ibeg:iend:iskip,5]
    ninf= arr[ibeg:iend:iskip,6]
    vinf= arr[ibeg:iend:iskip,7]
    csinf= arr[ibeg:iend:iskip,8]

    #tUniv
    tUniv = vec_redshift_to_tUniv(zred)/1e6 #Myr

    #store data
    sink_data = {}   #data container
    sink_data['isp'] = isp
    sink_data['fine_step'] = fine_step
    sink_data['zred'] = zred
    sink_data['tUniv'] = tUniv
    sink_data['Msink'] = Msink
    sink_data['Mdot'] = Mdot
    sink_data['Lum'] = Lum
    sink_data['ninf'] = ninf
    sink_data['vinf'] = vinf
    sink_data['csinf'] = csinf

    return sink_data
    

#############################################################
#               BEGIN READING DATA                          #
#############################################################
logfiles = glob.glob(datadir+'/logsink*')

#logファイルが存在するsinkのid
sp_list = [int(logfile.split('logsink')[-1]) for logfile in logfiles]
sp_list.sort() #ソート
print ('sink(s) found: id = {:}'.format(sp_list))


multi_sink_data=[0]*len(sp_list)
for i,isp in enumerate(sp_list):
    multi_sink_data[i] = read_logfile(isp)

# #KS DEBUG
# print (multi_sink_data)
    

############################################################
#                  BEGIN PLOTTING                          #
############################################################

# 時間発展の図/データはtime_evolutionディレクトリに保存
figdir=workdir+"/time_evolution/"
if not os.path.isdir(figdir):
    print ("create %s"%figdir, flush=True)
    os.makedirs(figdir) #ディレクトリが無ければ作成
print ("move to %s"%figdir, flush=True)
os.chdir(figdir)

#get tUniv for some zred
zred_label=[30,20,16,14,12,11,10,9]
tUniv_label= [redshift_to_tUniv(zred)/1e6 for zred in zred_label] #in Myr
#print ('tUniv_label: ', tUniv_label)

#create fig/ax/ax2 with common setups
# - ax2 is ax for top xaxis
def fig_ax_common():
    tmin = 1e2 #initial time in Myr
    tmax = 5.5e2 #final time in Myr    
    fig, ax = plt.subplots()

    #ax
    ax.set_position([0.25,0.25,0.6,0.6])
    ax.set_xlabel(r'$t_\mathrm{univ}$ [Myr]')
    ax.set_xlim(tmin,tmax)

    #ax2
    ax2 = ax.twiny()
    ax2.set_position([0.25,0.25,0.6,0.6])
    ax2.set_xticks(tUniv_label)
    ax2.set_xticklabels(zred_label)
    ax2.set_xlabel('z')
    ax2.set_xlim(tmin,tmax)

    #fig
    fig.text(0.01, 0.02, '{:}'.format(datadir), transform=fig.transFigure, size=8) 

    return fig, ax, ax2

#--------- Msink ----------#

#------------------- mass evolution plot--------------------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
ax.set_ylabel(r'$M_\mathrm{sink}\ [M_\mathrm{sun}]$')

#plot
for i,isp in enumerate(sp_list):
    Msink = multi_sink_data[i]['Msink']
    tUniv = multi_sink_data[i]['tUniv']
    ax.plot(tUniv,Msink, label='sink{:}'.format(isp))

ax.legend()

#output
outname = 'BH_Mass.png'
print ("output {:}".format(outname))
plt.savefig(outname)

#------------------- mdot plot--------------------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
ax.set_ylabel(r'$\dot{M}_\mathrm{sink}\ [M_\mathrm{sun}/\mathrm{yr}]$')

#plot
for i,isp in enumerate(sp_list):
    Mdot = multi_sink_data[i]['Mdot']
    tUniv = multi_sink_data[i]['tUniv']
    ax.plot(tUniv,Mdot, label='sink{:}'.format(isp))

ax.legend()

#output
outname = 'BH_Mdot.png'
print ("output {:}".format(outname))
plt.savefig(outname)


#------------------- ninf plot--------------------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
ax.set_ylabel(r'$n_\infty\ [\mathrm{cm}^{-3}]$')

#plot
for i,isp in enumerate(sp_list):
    ninf = multi_sink_data[i]['ninf']
    tUniv = multi_sink_data[i]['tUniv']
    ax.plot(tUniv,ninf, label='sink{:}'.format(isp))

plt.title('ambient density')
ax.legend()

#output
outname = 'BH_ninf.png'
print ("output {:}".format(outname))
plt.savefig(outname)

#------------------- vinf/csinf plot--------------------#
fig, ax, ax2 = fig_ax_common()
cmap = plt.get_cmap("tab10") 
ax.set_yscale('log')
ax.set_ylabel(r'$v_\infty,\ c_{s,\infty}\ [\mathrm{km/s}]$')

#plot
for i,isp in enumerate(sp_list):
    vinf = multi_sink_data[i]['vinf']
    csinf = multi_sink_data[i]['csinf']    
    tUniv = multi_sink_data[i]['tUniv']
    ax.plot(tUniv,vinf,'-',color=cmap(i), label='sink{:}'.format(isp))
    ax.plot(tUniv,csinf,'--',color=cmap(i))    

ax.set_ylim(1e-1,)
ax.legend()
plt.title('relative (solid) and sound (dashed) velocities')

#output
outname = 'BH_vinf.png'
print ("output {:}".format(outname))
plt.savefig(outname)


#------------------- virtual mdot plot--------------------#
fig, ax, ax2 = fig_ax_common()
ax.set_yscale('log')
ax.set_ylabel(r'$\dot{M}_\mathrm{sink}\ [M_\mathrm{sun}/\mathrm{yr}]$')

#Kepler velocity
M_sol = 1.9891e+33 #solar mass
cgs_G = 6.6726e-08 #Newton's constant
XH_RAMSES=0.76 #defined by RAMSES in cooling_module.f90
YHE_RAMSES=0.24 #defined by RAMSES in cooling_module.f90
mH_RAMSES=1.66e-24 #hydrogen mass (defined by RAMSES in cooling_module.f90)
cgs_yr = 3.1556926e7          # 1年 (in s)

#plot
for i,isp in enumerate(sp_list):
    rhoinf = multi_sink_data[i]['ninf'] * mH_RAMSES / XH_RAMSES #in g/cm3
    vinf = multi_sink_data[i]['vinf']*1e5   #in cm/s
    csinf = multi_sink_data[i]['csinf']*1e5 #in cm/s
    Msink = multi_sink_data[i]['Msink']*M_sol #in g
    tUniv = multi_sink_data[i]['tUniv'] 

    Mdot_BHL = 4.*np.pi*(cgs_G*Msink)**2 * rhoinf / (csinf**2 + vinf**2)**1.5 / (M_sol/cgs_yr)

    ax.plot(tUniv,Mdot_BHL, label='sink{:}'.format(isp))

plt.title('accretion rate estimated with the BHL formula')
ax.set_ylim(1e-12,)
ax.legend()

#output
outname = 'BH_virtual_Mdot.png'
print ("output {:}".format(outname))
plt.savefig(outname)


  


# #------------------- mdot evolution plot--------------------#

# print "writing %s"%outname_mdot

# #tave < 0 ならmdotの計算の際に平均とらない
# if tave < 0:
#     print "no averaging for mdot"
# else:
#     print "averaging mdot for %e yr"%tave

# #initialize
# plt.figure(figsize=(8,6))
# fig, ax1 = plt.subplots(1,1)
# #fig = plt.figure(figsize=(8,6))
# #ax1 = fig.add_axes([0.2, 0.2, 0.7, 0.7]) # color barの位置とサイズ
# ax1.set_yscale("log")
# ax1.set_xlabel(r'$t\ \mathrm{[yr]}$')
# ax1.set_ylabel(r'$\dot{M}_\mathrm{sink}\ [M_\odot/\mathrm{yr}]$')
# title = 'Mdot: %1.6e yr/%d step'%(max_time,max_step)
# ax1.set_title(title,fontsize=20)


# #軸の範囲
# ymin=1e-5
# ymax=1e0
# ax1.set_ylim(ymin,ymax)
# if args.t_from_spform: #t_from_spform の判定が真のとき
#     ax1.set_xlim(0,max_time-t_spform) #x軸の範囲を指定


# #get mdot
# for i_pid in range(len(sps_datas)):
#     #データを昇順に戻す
#     n_step=len(sps_datas[i_pid]['step'][::-1])
#     time=sps_datas[i_pid]['time'][::-1]
#     mass=sps_datas[i_pid]['mass'][::-1]

#     #mdotを時間平均する場合
#     if tave > 0:
#         times=[]
#         mdots=[]    
#         #mdotを時間幅taveで平均するために、t_ave間隔でtimeを取得
#         for i_step in range(n_step):
#             #最初のデータを保存
#             if i_step == 0:
#                 t_tmp = time[0]
#                 m_tmp = mass[0]
#                 continue
#             #時間がt_ave以上進んでいたら、mdotを計算してデータを格納
#             if time[i_step] > t_tmp+tave:
#                 mdot = (mass[i_step]-m_tmp)/(time[i_step]-t_tmp)
#                 t_tmp = time[i_step]
#                 m_tmp = mass[i_step]
#                 times.append(t_tmp)
#                 mdots.append(mdot)            
        
#     #mdotを時間平均しない場合
#     else:
#         times = time
#         mdots = np.zeros(n_step)
#         #データは昇順に並び換え済み
#         for i_step in range(n_step-1):
#             mdots[i_step] = (mass[i_step+1]-mass[i_step])/(time[i_step+1]-time[i_step])

#     #plot
#     pid = pids[i_pid]    
#     ax1.plot(times,mdots,'-', color=cmap(pid2tab20(pid)))

# ####################################################
# #               mdot total                         #
# ####################################################
# if args.total_mass:
#     #データを昇順に戻す
#     n_step=len(tot_data['step'][::-1])
#     time=tot_data['time'][::-1]
#     mass=tot_data['mass'][::-1]

#     #mdotを時間平均する場合
#     if tave > 0:
#         times=[]
#         mdots=[]    
#         #mdotを時間幅taveで平均するために、t_ave間隔でtimeを取得
#         for i_step in range(n_step):
#             #最初のデータを保存
#             if i_step == 0:
#                 t_tmp = time[0]
#                 m_tmp = mass[0]
#                 continue
#             #時間がt_ave以上進んでいたら、mdotを計算してデータを格納
#             if time[i_step] > t_tmp+tave:
#                 mdot = (mass[i_step]-m_tmp)/(time[i_step]-t_tmp)
#                 t_tmp = time[i_step]
#                 m_tmp = mass[i_step]
#                 times.append(t_tmp)
#                 mdots.append(mdot)            

#     #mdotを時間平均しない場合
#     else:
#         times = time
#         mdots = np.zeros(n_step)
#         #データは昇順に並び換え済み
#         for i_step in range(n_step-1):
#             mdots[i_step] = (mass[i_step+1]-mass[i_step])/(time[i_step+1]-time[i_step])

#     #plot
#     ax1.plot(times,mdots,'k--')


        
# #     ax1.plot(time_ave,mdot_ave,'*',label='pid=%d'%pid)
# #plt.legend()
# plt.tight_layout()
# plt.savefig(outname_mdot)    # save figure

# # #--------------------- specific mdot plot -----------------------------#

# # print "writing %s"%outname_smdot

# # #tave < 0 ならmdotの計算の際に平均とらない
# # if tave < 0:
# #     print "no averaging for specific mdot"
# #     tave = 0.
# # else:
# #     print "averaging specific mdot for %e yr"%tave

# # #initialize
# # plt.figure(figsize=(8,6))
# # fig, ax1 = plt.subplots(1,1)
# # #fig = plt.figure(figsize=(8,6))
# # #ax1 = fig.add_axes([0.2, 0.2, 0.7, 0.7]) # color barの位置とサイズ
# # ax1.set_yscale("log")
# # ax1.set_xlabel(r'$t\ \mathrm{[yr]}$')
# # ax1.set_ylabel(r'$\dot{M}_\mathrm{sink}/M_\mathrm{sink}\ [/\mathrm{yr}]$')
# # title = 'Mdot/M: %1.6e yr/%d step'%(max_time,max_step)
# # ax1.set_title(title,fontsize=20)


# # ymin=1e-6
# # ymax=1e-2
# # ax1.set_ylim(ymin,ymax)


# # #get mdot
# # for i_pid in range(len(sps_datas)):
# #     #データを昇順に戻す
# #     n_step=len(sps_datas[i_pid]['step'][::-1])
# #     time=sps_datas[i_pid]['time'][::-1]
# #     mass=sps_datas[i_pid]['mass'][::-1]

# #     #mdotを時間平均する場合
# #     times=[]
# #     smdots=[]    
# #     #mdotを時間幅taveで平均するために、t_ave間隔でtimeを取得
# #     for i_step in range(n_step):
# #         #最初のデータを保存
# #         if i_step == 0:
# #             t_tmp = time[0]
# #             m_tmp = mass[0]
# #             continue
# #         #時間がt_ave以上進んでいたら、mdotを計算してデータを格納
# #         if time[i_step] > t_tmp+tave:
# #             smdot = (mass[i_step]-m_tmp)/(time[i_step]-t_tmp) / ((mass[i_step]+m_tmp)/2.)
# #             t_tmp = time[i_step]
# #             m_tmp = mass[i_step]
# #             times.append(t_tmp)
# #             smdots.append(smdot)            

# #     #plot
# #     pid = pids[i_pid]    
# #     ax1.plot(times,smdots,'-', color=cmap(pid2tab20(pid)))

# # plt.tight_layout()
# # plt.savefig(outname_smdot)    # save figure

# #------------------- separation evolution plot--------------------#


# #get separation data
# #全てのペアについてfor文を回す
# seps_data=[]
# for i_pid1 in range(len(sps_datas)):
#     for i_pid2 in range(i_pid1+1, len(sps_datas)):

#         #各sink粒子データ
#         sp1_datas = sps_datas[i_pid1]
#         sp2_datas = sps_datas[i_pid2]

#         #考慮するpairが与えられているときは、それらについてだけ調べる
#         pid1 = sp1_datas["pid"]
#         pid2 = sp2_datas["pid"]        
#         if args.sep_pairs != None:
#             if not (([pid1,pid2] in sep_pairs) or ([pid2,pid1] in sep_pairs)): continue

#         #両sink粒子データがあるステップを取得
#         step1 = sp1_datas["step"]
#         step2 = sp2_datas["step"]
#         step_tmp = step1+step2
#         step12 = sorted([x for x in set(step_tmp) if step_tmp.count(x) > 1]) # 2つのstepを結合した配列いおいて要素が重複しているものを抽出

#         if len(step12) == 0: continue #ステップに重なりが無ければ次のペアへ

#         sep_data={}
#         sep_data["pid1"]=sp1_datas["pid"] #ペアのうちのsink粒子1のpid
#         sep_data["pid2"]=sp2_datas["pid"] #ペアのうちのsink粒子2のpid
#         sep_data["step"]=step12

#         print "caculating sepration for pid1, pid2 = ", sep_data["pid1"], sep_data["pid2"]

#         #time&separation
#         sep_data["time"]=np.zeros(len(step12))
#         sep_data["separation"]=np.zeros(len(step12))
        

#         #各stepにおけるtimeとseparationを取得
#         for (nstep,step) in enumerate(step12):
#             nstep1 = sp1_datas['step'].index(step) #stepに対応する粒子1のindex
#             nstep2 = sp2_datas['step'].index(step) #stepに対応する粒子2のindex
            
#             #時刻
#             sep_data["time"][nstep] = sp1_datas['time'][nstep1]

#             #粒子1と2の距離の自乗
#             r2 = (sp1_datas['x'][nstep1]-sp2_datas['x'][nstep2])**2 \
#                 + (sp1_datas['y'][nstep1]-sp2_datas['y'][nstep2])**2 \
#                 + (sp1_datas['z'][nstep1]-sp2_datas['z'][nstep2])**2

#             #粒子1と2のseparationを格納
#             sep_data["separation"][nstep] = np.sqrt(r2)
            
#         #ペアのデータ配列に格納
#         seps_data.append(sep_data)


#         # print "pid1: ", sep_data["pid1"]
#         # print "pid2: ", sep_data["pid2"]
#         # print "step: ", sep_data["step"]                
#         # print "separation: ", sep_data["separation"]

# #plot separation
# print "writing %s"%outname_sep

# #initialize
# plt.figure(figsize=(8,6))
# fig, ax1 = plt.subplots(1,1)
# #fig = plt.figure(figsize=(8,6))p
# #ax1 = fig.add_axes([0.2, 0.2, 0.7, 0.7]) # color barの位置とサイズ
# ax1.set_yscale("log")
# ax1.set_xlabel(r'$t\ \mathrm{[yr]}$')
# ax1.set_ylabel(r'$\Delta r\ [\mathrm{au}]$')
# title = 'separation: %1.6e yr/%d step'%(max_time,max_step)
# ax1.set_title(title,fontsize=20)


# #軸の範囲
# ymin=1e1
# ymax=1e4
# #ax1.set_ylim(ymin,ymax)
# if args.t_from_spform: #t_from_spform の判定が真のとき
#     ax1.set_xlim(0,max_time-t_spform) #x軸の範囲を指定

# #plot
# for sep_data in seps_data:
#     pid1 = sep_data["pid1"]
#     pid2 = sep_data["pid2"]
#     # if args.sep_pairs != None:
#     #     if not (([pid1,pid2] in sep_pairs) or ([pid2,pid1] in sep_pairs)): continue
#     ax1.plot(sep_data["time"],sep_data["separation"],'-', color=cmap(pid2tab20(pid1)), lw=3)
#     ax1.plot(sep_data["time"],sep_data["separation"],dashes=[4,4], color=cmap(pid2tab20(pid2)), lw=3)    

    
# plt.tight_layout()
# plt.savefig(outname_sep)    # save figure


# #------------------- sp_evolution (mass/mdot/sep in one figure) --------------------#

# print "writing %s"%outname_spevl

# #initialize
# fig = plt.figure(figsize=(8,8))
# ax1 = fig.add_axes((0.2, 0.7, 0.7, 0.25))               #mass
# ax2 = fig.add_axes((0.2, 0.45, 0.7, 0.25), sharex=ax1)   #mdot
# ax3 = fig.add_axes((0.2, 0.2, 0.7, 0.25), sharex=ax2)   #separation

# #ラベルの表示・非表示
# ax1.tick_params(labelbottom=False)
# ax2.tick_params(labelbottom=False)
# ax2.xaxis.set_tick_params(top=True,direction = "inout")
# ax3.xaxis.set_tick_params(top=True,direction = "inout")


# #ax1の軸
# ax1.set_ylabel(r'$M\ [M_\odot]$')
# #ax1.set_ylim(0,2e2)
# #ax2の軸
# ax2.set_yscale("log")
# ax2.set_ylabel(r'$\dot{M}\ [M_\odot/\mathrm{yr}]$')
# ax2.set_ylim(1e-5,5e-2)
# ax2.set_yticks([1e-5,1e-4,1e-3,1e-2])
# #ax3の軸
# ax3.set_yscale("log")
# ax3.set_xlabel(r'$t\ \mathrm{[yr]}$')
# ax3.set_ylabel(r'$\Delta r\ [\mathrm{au}]$')
# ax3.set_ylim(1e2,3e4)
# #ax3.set_ylim(3e1,8e3)


# #x軸
# if args.t_from_spform and ibeg == 0: #t_from_spform の判定が真で、かつ、ibeg > 0のとき
#     ax3.set_xlim(0,(max_time-t_spform)*0.95) #x軸の範囲を指定 (mdotのグラフの右端が切れてしまうので少し余裕を持たせる)

# #-------------- ax1 (mass) のプロット ------------#
# for i_pid in range(len(sps_datas)):
#     pid = pids[i_pid]
#     ax1.plot(sps_datas[i_pid]['time'], sps_datas[i_pid]['mass'] ,label='pid=%d'%pid, color=cmap(pid2tab20(pid)))
# if args.total_mass:
#     ax1.plot(tot_data['time'], tot_data['mass'], 'k--', label='total') #total massのプロット
# ax1.set_ylim(0,)

# #-------------- ax2 (mdot) のプロット ------------#
# #get mdot
# for i_pid in range(len(sps_datas)):
#     #データを昇順に戻す
#     n_step=len(sps_datas[i_pid]['step'][::-1])
#     time=sps_datas[i_pid]['time'][::-1]
#     mass=sps_datas[i_pid]['mass'][::-1]

#     #mdotを時間平均する場合
#     if tave > 0:
#         times=[]
#         mdots=[]    
#         #mdotを時間幅taveで平均するために、t_ave間隔でtimeを取得
#         for i_step in range(n_step):
#             #最初のデータを保存
#             if i_step == 0:
#                 t_tmp = time[0]
#                 m_tmp = mass[0]
#                 continue
#             #時間がt_ave以上進んでいたら、mdotを計算してデータを格納
#             if time[i_step] > t_tmp+tave:
#                 mdot = (mass[i_step]-m_tmp)/(time[i_step]-t_tmp)
#                 t_tmp = time[i_step]
#                 m_tmp = mass[i_step]
#                 times.append(t_tmp)
#                 mdots.append(mdot)            
        
#     #mdotを時間平均しない場合
#     else:
#         times = time
#         mdots = np.zeros(n_step)
#         #データは昇順に並び換え済み
#         for i_step in range(n_step-1):
#             mdots[i_step] = (mass[i_step+1]-mass[i_step])/(time[i_step+1]-time[i_step])

#     #plot
#     pid = pids[i_pid]    
#     ax2.plot(times,mdots,'-', color=cmap(pid2tab20(pid)))

# #mdot total
# if args.total_mass:
#     #データを昇順に戻す
#     n_step=len(tot_data['step'][::-1])
#     time=tot_data['time'][::-1]
#     mass=tot_data['mass'][::-1]

#     #mdotを時間平均する場合
#     if tave > 0:
#         times=[]
#         mdots=[]    
#         #mdotを時間幅taveで平均するために、t_ave間隔でtimeを取得
#         for i_step in range(n_step):
#             #最初のデータを保存
#             if i_step == 0:
#                 t_tmp = time[0]
#                 m_tmp = mass[0]
#                 continue
#             #時間がt_ave以上進んでいたら、mdotを計算してデータを格納
#             if time[i_step] > t_tmp+tave:
#                 mdot = (mass[i_step]-m_tmp)/(time[i_step]-t_tmp)
#                 t_tmp = time[i_step]
#                 m_tmp = mass[i_step]
#                 times.append(t_tmp)
#                 mdots.append(mdot)            

#     #mdotを時間平均しない場合
#     else:
#         times = time
#         mdots = np.zeros(n_step)
#         #データは昇順に並び換え済み
#         for i_step in range(n_step-1):
#             mdots[i_step] = (mass[i_step+1]-mass[i_step])/(time[i_step+1]-time[i_step])

#     #plot
#     ax2.plot(times,mdots,'k--')


# #-------------- ax3 (separation) のプロット ------------#

# #sep_pairs = [[0,1],[0,2],[2,3],[0,4],[0,5],[0,6],[5,7]]
# #print sep_pairs

# for sep_data in seps_data:
#     pid1 = sep_data["pid1"]
#     pid2 = sep_data["pid2"]
#     # if args.sep_pairs != None:
#     #     if not (([pid1,pid2] in sep_pairs) or ([pid2,pid1] in sep_pairs)): continue
#     ax3.plot(sep_data["time"],sep_data["separation"],'-', color=cmap(pid2tab20(pid1)), lw=2)
#     ax3.plot(sep_data["time"],sep_data["separation"],dashes=[4,4], color=cmap(pid2tab20(pid2)), lw=2)

# #ax3.set_ylim(1e2,)
# #-------------- プロットの保存 -------------------#
# plt.savefig(outname_spevl)    # save figure




# #---------------------- trajectory components のプロット ---------------------#
# if args.plot_trajectory:
#     outname_pos=dir_figs+'/'+args.prefix+"sp_trajX"+args.suffix+'.png'
#     outname_vel=dir_figs+'/'+args.prefix+"sp_trajV"+args.suffix+'.png'
#     print "writing %s and %s"%(outname_pos,outname_vel)

#     #----------------- position -----------------#
#     plt.figure(figsize=(8,6))
#     fig, ax1 = plt.subplots(1,1)
#     ax1.set_xlabel(r'$t\ \mathrm{[yr]}$')
#     ax1.set_ylabel(r'$x,y,z\ [\mathrm{au}]$')

#     for i_pid in range(len(sps_datas)):
#         pid = pids[i_pid]

#         #simulqtion boxでの値
#         x_sim = sps_datas[i_pid]['x']
#         y_sim = sps_datas[i_pid]['y']
#         z_sim = sps_datas[i_pid]['z']

#         #平均値
#         x_ave=np.mean(x_sim)
#         y_ave=np.mean(y_sim)
#         z_ave=np.mean(z_sim)

#         #プロット
#         ax1.plot(sps_datas[i_pid]['time'],x_sim-x_ave,'-',label='x-%.1e au'%x_ave, color=cmap(pid2tab20(pid)))
#         ax1.plot(sps_datas[i_pid]['time'],y_sim-y_ave,'--',label='y-%.1e au'%y_ave, color=cmap(pid2tab20(pid)))
#         ax1.plot(sps_datas[i_pid]['time'],z_sim-z_ave,'-.',label='z-%.1e au'%z_ave, color=cmap(pid2tab20(pid)))    

#     #-------------- プロットの保存 -------------------#
#     plt.legend(fontsize=10)
#     plt.tight_layout()
#     plt.savefig(outname_pos)    # save figure


#     #----------------- velosicty -----------------#
#     plt.figure(figsize=(8,6))
#     fig, ax1 = plt.subplots(1,1)
#     ax1.set_xlabel(r'$t\ \mathrm{[yr]}$')
#     ax1.set_ylabel(r'$v_x,v_y,v_z\ [\mathrm{km/s}]$')

#     for i_pid in range(len(sps_datas)):
#         pid = pids[i_pid]

#         #simulqtion boxでの値
#         vx_sim = sps_datas[i_pid]['vx']
#         vy_sim = sps_datas[i_pid]['vy']
#         vz_sim = sps_datas[i_pid]['vz']

#         #平均値
#         vx_ave=np.mean(vx_sim)
#         vy_ave=np.mean(vy_sim)
#         vz_ave=np.mean(vz_sim)                

#         #velocity from position
#         time = sps_datas[i_pid]['time'][::-1] #逆向きにしておく (元々が逆向き)
#         x_sim = sps_datas[i_pid]['x'][::-1] #逆向きにしておく (元々が逆向き)
#         y_sim = sps_datas[i_pid]['y'][::-1] #逆向きにしておく (元々が逆向き)
#         z_sim = sps_datas[i_pid]['z'][::-1] #逆向きにしておく (元々が逆向き)

#         vx_pos = []
#         t_pos = []

#         delta_t = 5e2 #time separation to obatin velocity from position change
#         t0=time[0]
#         x0=x_sim[0]

#         for i in range(len(time)):
#             if i == 0: continue #skip
#             if time[i] > t0+delta_t:
#                 t_pos.append((time[i]+t0)/2.)
#                 vx_pos.append((x_sim[i] - x0)*cgs_au/((time[i]-t0)*cgs_yr)/1e5)
#                 t0=time[i]
#                 x0=x_sim[i]
        
#         #プロット
#         ax1.plot(sps_datas[i_pid]['time'],vx_sim-vx_ave,'-',label='vx-%.1e km/s'%vx_ave, color=cmap(pid2tab20(pid)))
#         ax1.plot(t_pos,vx_pos-vx_ave,'*',label='vxpos-%.1e km/s'%vx_ave, color=cmap(pid2tab20(pid)))
#        # ax1.plot(sps_datas[i_pid]['time'],vy_sim-vy_ave,'--',label='vy-%.1e km/s'%vy_ave, color=cmap(pid2tab20(pid)))
#         #ax1.plot(sps_datas[i_pid]['time'],vz_sim-vz_ave,'-.',label='vz-%.1e km/s'%vz_ave, color=cmap(pid2tab20(pid)))    

#     #-------------- プロットの保存 -------------------#
#     plt.legend(fontsize=10)
#     plt.tight_layout()
#     plt.savefig(outname_vel)    # save figure
    

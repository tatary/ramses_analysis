# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   Ramsesデータからハローカタログを作成
#
# Example:
#    python make_halo_catalog.py workdir -dd datadir -step 1 -fm fof
#    python make_halo_catalog.py workdir -dd datadir -step 1 -fm hop
#    mpirun -n 3 python make_halo_catalog.py workdir -dd datadir -step 1 -fm rock
#
# Input:
#      workdir: working directory
#      -step step: プロットするデータのステップ数 
#      -dd datadir: data directory (assumed to be the same as workdir in default)
#      -fm: finder method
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

env_type = None
#
#draco
#
if 'draco' in hostname: #dracoという文字列がhostnameに含まれれば
    print ("\n*** configuration for draco used ***\n", flush=True)
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '~/local/bin/python'
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
    env_type = 'draco'
#
#an
#
elif 'an' in hostname: #anという文字列がhostnameに含まれれば
    print ("\n*** configuration for an used ***\n", flush=True)
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '/opt/local/Anaconda/anaconda2/bin/python'
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
    env_type = 'an'
#
#その他 (MBPを想定)
#
else:
    print ("\n*** configuration for MBP or others used ***\n", flush=True)
    DWARFDIR = '~/projects/dwarf'
    PYTHON = 'python2.7'
    import matplotlib
    env_type = 'Mac'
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

print ('calling: ', ' '.join(sys.argv), flush=True)


if env_type == 'an':
    from yt.extensions.astro_analysis.halo_analysis.api import HaloCatalog #少し新しい書き方だが今はこれも古い？
else:
    #from yt_astro_analysis.halo_analysis import HaloCatalog #新しい書き方
    #from yt.extensions.astro_analysis.halo_analysis import HaloCatalog  #新しい書き方
    from yt_astro_analysis.halo_analysis import HaloCatalog  #上の書き方もうまくいかない

#from yt.extensions.astro_analysis.halo_analysis import HaloCatalog
#from yt.analysis_modules.halo_analysis.api import HaloCatalog #非推奨（昔のやり方）
#from yt.extensions.attic.halo_mass_function.api import *
#from yt_attic.halo_mass_function.api import *

from yt.data_objects.particle_filters import add_particle_filter

# #local library
# sys.path.append(os.path.expanduser(DWARFDIR+'/python/lib'))

#-------- set local library path --------#
import sys
filedir = __file__.rsplit('/',1)[0]
sys.path.append(filedir)
import ramses_compat #出力形式 (ks版/takashi版) の違いを吸収するモジュール
#print ("(KS DEBUG) sys.path = ", sys.path)


#------------------------------   paser  ----------------------------#
parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description='''general analysis of Ramses data at given step'''
)
parser.add_argument('workdir',help='working directory')
parser.add_argument('-step',help='step of files to be converted', default='-1', required=True)
parser.add_argument('-dd', '--datadir',  type=str, default='',
                    help='name of data directory (default: same as workdir)')
parser.add_argument('-fm', '--finder_method',  type=str, default='fof',
                    help='finder method: either fof, hop, or rock (rockstar finder can be used in mpi run with np >= 3')
# parser.add_argument('--Nmin_DM',  type=int, default='50',
#                     help='minimum number of DM partiles for each halo')
args = parser.parse_args()



#-------------- initial set-up -------------#

yt.enable_parallelism() #MPI並列を有効化
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print ("KS DEBUG rank/size = {:}/{:}".format(rank,size))

#workdir
workdir=os.path.expanduser(args.workdir) #working directory

#datadirを定義
if args.datadir == '':
    datadir=workdir 
else:
    datadir=os.path.expanduser(args.datadir)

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
    #print ("\ndatadir:",datadir,", infofile:", infofile,"\n")
    print ("\ninfofile (full path):%s\n"%infofile_fp, flush=True)    

#ファイルの存在チェック
if not os.path.isfile(datadir+'/'+infofile):
    print ("%s not found\neixting..."%(datadir+'/'+infofile), flush=True)
    sys.exit()

#プロット保存用のサブディレクトリ
anldir=workdir+"/"+"analysis/%05d"%int(step)
if rank == 0 and not os.path.isdir(anldir):
    print ("create %s"%anldir, flush=True)
    os.makedirs(anldir) #ディレクトリが無ければ作成
comm.barrier()



if rank == 0:
    print ("move to %s"%anldir, flush=True)
os.chdir(anldir)

#------------------------------------- read data -----------------------------------#
#粒子変数の内容（追加分）
EPF= [('particle_family', 'b'),      #byte size
      ('particle_tag', 'b'),         #byte size
      ('particle_birth_epoch', 'd'), #double size
      ('particle_metallicity', 'd')] #double size
# EPF= [('particle_type', 'b'),      #byte size
#       ('particle_tag', 'b'),         #byte size
#       ('particle_birth_epoch', 'd'), #double size
#       ('particle_metallicity', 'd')] #double size

###########################
# データの読み込み
###########################
#yt.funcs.mylog.setLevel(1) #log表示レベルの設定

# Create a dark matter particle filter
# This will be code dependent, but this function here is true for enzo

ds = ramses_compat.load(infofile_fp, extra_particle_fields=EPF)

ad = ds.all_data()
reg = ds.unit_registry
code_length = reg.lut['code_length'][0]                #code_length
redshift = ds.current_redshift                         #redshift

# #KS DEBUG
# print ("KS DEBUG: ds.fields: ", dir(ds.fields))
# print ("KS DEBUG STOP HERE")
# sys.exit()


#------------------------- detect multiple DM masses (zoom-in simulations) -------------------------------#
min_dm_mass = ad.quantities.extrema(('DM','particle_mass'))[0].in_units('Msun') #minimum DM mass
max_dm_mass = ad.quantities.extrema(('DM','particle_mass'))[1].in_units('Msun') #maximum DM mass

#single DM mass (non-zoom-in)
if min_dm_mass == max_dm_mass:
    if rank == 0:
        print ('Single DM mass Res. run (non-zoom-in sim.)')
    dm_mass = min_dm_mass.in_units('Msun') #DM mass
    if rank == 0:
        print ('DM mass: ', min_dm_mass, flush=True)

#multiple DM mass (zoom-in)
else:
    if rank == 0:
        print ('Multiple DM mass Res. run (zoom-in sim.) --> use only the highest Res. DM particles')

    # Define a new particle filter to isolate all highest resolution DM particles
    # and apply it to dataset
    def MaxResDarkMatter(pfilter, data):
        #return data["particle_mass"] <= 1.01 * min_dm_mass  # (以前の書き方)
        return data[('DM',"particle_mass")] <= 1.01 * min_dm_mass      # (書き方を変えたら動いたが意味はよくわからない)

    add_particle_filter("max_res_dark_matter", function=MaxResDarkMatter, \
                        filtered_type='DM', requires=["particle_mass"])
    ds.add_particle_filter('max_res_dark_matter')

    # If desired, we can see the total number of DM and High-res DM particles
    print("Simulation has %d DM particles." %
              ad['DM','particle_family'].shape)
    print("Simulation has %d Highest Res DM particles." %
              ad['max_res_dark_matter', 'particle_family'].shape)

#------------------------------------- ハロー解析 -----------------------------------#
#minimum mass halo
# hmass_min= (args.Nmin_DM*min_dm_mass).to_value()
# if rank == 0:
#     print ("Minimum halo mass: %1.2e x M_DM = %1.2e Msun"%(args.Nmin_DM,hmass_min), flush=True)

finder_method=args.finder_method #finder method (fof/hop/rock)
if not finder_method in ['fof','hop','rock']:
    if rank == 0:
        print ("finder method %s should be either fof, hop, or rock\nexiting..."%finder_method)
        sys.exit()

#カタログ用ディレクトリ
dir_catalog="halo_catalogs_{:}/catalog".format(finder_method)

#----------------- FOF ------------------#
if finder_method == 'fof':
    if rank == 0:
        print ("FOF halo finder is chosen")
    #並列数が大きいときにナゼかFOFがコケるっぽい
    if size >= 3:
        if rank == 0:
            print ("parallel size %d > 2    ->    FOF halo finder may not work. "%size, flush=True)
            print ("eixiting to avoid possible freeze", flush=True)
        sys.exit()

    #古いcatalogを削除
    if rank == 0 and os.path.isdir("halo_catalogs_fof"):
        shutil.rmtree("halo_catalogs_fof")
    comm.barrier()

    if min_dm_mass == max_dm_mass:
        hc = HaloCatalog(data_ds=ds, finder_method='fof', output_dir=dir_catalog,
                     finder_kwargs={"dm_only": False,"ptype":"DM"})
    else:
        # print ('** ERROR ** FOF halo finder is currently not compatible with zoom run. It seems that I need to manually set linking length using negative value (KS TODO)')
        # print ('exiting...')
        # sys.exit()
        Nbase = ds.domain_dimensions[0] #number of base grid on a side
        ldiff = int(np.round(np.log2(max_dm_mass/min_dm_mass)/3.)) #difference between base and zoom levels
        d_ave = 1. /(Nbase*2**ldiff)                               #average particle distance in zoom region (code_unit)
        fof_link = 0.2 * d_ave   #linking length
        print ('linking length = {:} (code_unit)'.format(fof_link))

        hc = HaloCatalog(data_ds=ds, finder_method='fof', output_dir=dir_catalog,
                     finder_kwargs={"dm_only": False,"ptype":"max_res_dark_matter","link":-fof_link})

#----------------- HOP ------------------#
if finder_method == 'hop':
    if rank == 0:
        print ("HOP halo finder is chosen")
        #並列数が大きいときHOPもコケるっぽい
        if size >= 3:
            print ("parallel size %d > 2    ->    HOP halo finder may not work. "%size, flush=True)
            print ("eixiting to avoid possible freeze", flush=True)
            sys.exit()
    #古いcatalogを削除
    if rank == 0 and os.path.isdir("halo_catalogs_hop"):
        shutil.rmtree("halo_catalogs_hop")
    comm.barrier()

    if min_dm_mass == max_dm_mass:
        hc = HaloCatalog(data_ds=ds, finder_method='hop', output_dir=dir_catalog,
                     finder_kwargs={"dm_only": False,"ptype":"DM"})
    else:
        hc = HaloCatalog(data_ds=ds, finder_method='hop', output_dir=dir_catalog,
                     finder_kwargs={"dm_only": False,"ptype":"max_res_dark_matter"})
        

#----------------- ROCKSTAR ------------------#
if finder_method == 'rock':
    if rank == 0:
        print ("Rockstar halo finder is chosen")
        if size < 3:
            print ("parallel size %d < 3    ->    Rockstar halo finder can be used in mpi run with >=3 processes\n exiting..."%size, flush=True)
            sys.exit()

    #古いcatalog等を削除
    if rank == 0 and os.path.isdir("rockstar_halos"):
        shutil.rmtree("rockstar_halos")
    if rank == 0 and os.path.isdir("halo_catalogs_rock"):
        shutil.rmtree("halo_catalogs_rock")        
    comm.barrier()

    if min_dm_mass == max_dm_mass:
        hc = HaloCatalog(data_ds=ds, finder_method='rockstar',output_dir=dir_catalog,
                            finder_kwargs={"dm_only": False, 'particle_type':'DM'})
    else:
        hc = HaloCatalog(data_ds=ds, finder_method='rockstar',output_dir=dir_catalog,
                            finder_kwargs={"dm_only": False, 'particle_type':'max_res_dark_matter'})


#-------------------------- カタログ作成 -----------------#                
#ytのバージョンアップのせいで環境によって書き分けが必要になっている
#当初の記述
if env_type == 'an':
    # hc.add_filter("quantity_value", "particle_mass", ">", hmass_min, "Msun") #mass filter
    hc.create() #halo catalog 作成

    #全cpuに対するハローの数を求める（もっと単純な方法ありそう）
    print ("KS DEBUG dir(hc): ", dir(hc))
    print ("KS DEBUG hc.halos_ds: ", hc.halos_ds)

    Nhalo_loc = np.array(len(hc.catalog),np.float32)
    rbuf = np.zeros(1,np.float32)
    comm.Allreduce(Nhalo_loc, rbuf, op=MPI.SUM)
    Nhalo_glob=rbuf[0]

    #最後に表示、サイズゼロのカタログは後々のエラーの原因になり得るので削除
    if rank == 0:
        print ('\n###################################')
        if Nhalo_glob > 0:
            print ('Number of halos (above threshold mass): %d'%Nhalo_glob, flush=True)
            #halo mass
            ad = hc.halos_ds.all_data()
            print ("halo masses (including halos below threshold mass):", np.sort(ad['particle_mass'].in_units('Msun'))[::-1])
            print ("numbers of composing particles (including halos below threshold mass):", np.sort(ad['particle_mass'].in_units('Msun')/min_dm_mass)[::-1])

        else:
            print ("Halo not found\ndelete catalog with no halo for posssible future problems", flush=True)
            if finder_method == 'fof':
                shutil.rmtree('halo_catalogs_fof')
            if finder_method == 'hop':
                shutil.rmtree('halo_catalogs_hop')                        
            if finder_method == 'rock':
                shutil.rmtree('halo_catalogs_rock')
        print ('###################################')


else:
    #最近のバージョンアップに対応した記述（再読み込みしないとカタログデータが存在しない？？）
    hc.create() #ひとまずhalo catalogのhdf5を作成 (python側にはデータが残らなくなっている模様)
    #データファイルをリロード
    #rockstarのbinファイル (ハローが無いときは生成されない)
    if finder_method == 'rock':
        hc_name = "halo_catalogs_rock/catalog/halos_0.0.bin"
        if not os.path.isfile(hc_name):
            print ("no halo found\nexitting...")
            sys.exit()
    #HDF5ファイル (fof、または、hopのとき、ハローが無くても生成される)
    else:
        hc_name = glob.glob(dir_catalog+'/*/*')[0] #バージョンが変わってデフォルトでのカタログの名前が変わっているので注意 (e.g., halo_catalogs_fof/catalog/info_00007/info_00007.0.h5)
    print ("KS DEBUG hc_name: ", hc_name)
    if finder_method == 'rock':
        hds = ramses_compat.load_rockstar(hc_name) #rockstar-galaxies の構造体に対応
    else:
        hds = yt.load(hc_name)

    #カタログ用ディレクトリ2
    dir_catalog2="halo_catalogs_{:}/catalog2".format(finder_method)

    #再読み込み
    try:
        hc2 = HaloCatalog(halos_ds=hds,output_dir=dir_catalog2)
    except TypeError:
        comm.barrier()            
        if rank == 0:        
            print('Error in loading {:} most likely due to the size-zero halo catalog'.format(hc_name))
            print('remove the catalog for avoiding future confusion: {:}'.format(dir_catalog))
            shutil.rmtree(dir_catalog)
        sys.exit()

    # hc2.add_filter("quantity_value", "particle_mass", ">", hmass_min, "Msun") #mass filter (新たに保存されるhdf5のカタログには効く)
    hc2.load()

    hc2.create(save_halos=True) #再読み込みしてhalo catalogを作成 (今度はpython側にはデータが残る、新たに作成されるhdf5はfilterが効く)

    #再読み込みした際にfilterをかけて保存されたhdf5データを過去の保存場所にコピー（for backward compatibility）
    #MPI並列だとハローが rank ごとのファイル (halos_0.0.h5, halos_0.1.h5, ...) に分かれて保存される
    #(Rockstar では rank 0 のファイルは空) ので、最初の 1 個をコピーするのではなく全部をつないで書く
    comm.barrier()
    hc_name_old = "halo_catalogs_{:}/catalog/catalog.0.h5".format(finder_method) #古い名前
    if rank == 0:
        hc_names2 = sorted(glob.glob(dir_catalog2+'/*/*.h5')) #最近の名前 (再読み込みした際にできたファイル)
        nhalo_merged = ramses_compat.merge_halo_catalogs(hc_names2, hc_name_old)
        print ("merge {:} into {:} ({:} halos) to absorb filename change depending on yt versions".format(hc_names2, hc_name_old, nhalo_merged))
    comm.barrier()

    #最後に表示、サイズゼロのカタログは後々のエラーの原因になり得るので削除
    if rank == 0:
        print ('\n###################################')
        #halo mass, number
        ad = hc2.halos_ds.all_data()
        print ('Number of halos (including halos below threshold mass): %d'%len(ad['particle_mass']), flush=True)

        print ("halo masses (including halos below threshold mass):", np.sort(ad['particle_mass'].in_units('Msun'))[::-1])
        print ("numbers of composing particles (including halos below threshold mass):", np.sort(ad['particle_mass'].in_units('Msun')/min_dm_mass)[::-1])

        print ('###################################')



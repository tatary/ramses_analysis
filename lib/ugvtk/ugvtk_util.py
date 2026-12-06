#! /bin/env python3
# last updated : 2020/9
# -*- coding: utf-8 -*-
#
# read uniform grid data of AMR simulation
#
# Example:
#
# import ugvtk
# fn = "cb128.8.vtk"
# x, y, z, u, step, time = ugvtk.read( fn )
#
import numpy as np
import struct
import re

#fn = '/Users/s_gi_mbp/projects/dwarf/data/constL_static/n0L37T2Zp/uniform_data/cb128.7.vtk'

def read(fn):

    precision_type = "single"
    #precision_type = "double"

    size_float = 4 #単精度実数のサイズ
    size_double = 8 #倍精度実数のサイズ    

    print ("read {:}".format(fn))
    with open(fn,'rb') as f:
        ug = {} #辞書を定義

        max_nline=10000000 #読み込み可能な最大の行数（通常はもっと少ない）

        for i in range(max_nline):
            if i < 14: #ヘッダ部分
                if i == 4:               #DIMENSIONS 
                    line = f.readline()
                    ldec=line.decode()
                    (ni,nj,nk)=[int(num) for num in ldec.split()[1:4]]
                    print ("(ni,nj,nk) = ({:},{:},{:})".format(ni,nj,nk))
                elif i == 5:               #ORIGIN
                    line = f.readline()
                    ldec=line.decode()
                    (x0,y0,z0)=[float(num) for num in ldec.split()[1:4]]
                    print ("(x0,y0,z0) = ({:},{:},{:})".format(x0,y0,z0))
                elif i == 6:               #SPACING
                    line = f.readline()
                    ldec=line.decode()
                    (dx,dy,dz)=[float(num) for num in ldec.split()[1:4]]
                    print ("(dx,dy,dz) = ({:},{:},{:})".format(dx,dy,dz))
                elif i == 9:               #REDSHIFT
                    bdata = f.read(size_float)
                    zred = struct.unpack('>f',bdata)[0]
                    f.read(1) #改行文字を読み飛ばし
                    print ("zred = {:}".format(zred))
                elif i == 11:              #TIME
                    bdata = f.read(size_float)
                    time = struct.unpack('>f',bdata)[0]
                    f.read(1) #改行文字を読み飛ばし
                    print ("time = {:}".format(time))
                else:
                    line = f.readline()

            else:   #データ部分
                if i == 14:
                    print ("read varibles:")
                #変数名
                line = f.readline()
                ldec=line.decode()
                if ldec == '':
                    break
                var = ldec.split()[1]
                print ("{:}".format(var), end=' ')

                # # *** WARNING *** *** WARNING *** *** WARNING *** *** WARNING *** #
                # if 'Np' in var:
                #     print ("\n*** currently skip reading radiation data ***")
                #     break
                # # *** WARNING *** *** WARNING *** *** WARNING *** *** WARNING *** #
                

                #一行読み飛ばし
                line = f.readline()

                #データ本体
                if precision_type == "single":
                    bdata = f.read(ni*nj*nk*size_float)
                    fmt=">{:}f".format(ni*nj*nk)
                else:
                    bdata = f.read(ni*nj*nk*size_double)        #for doulbe-precision data        
                    fmt=">{:}d".format(ni*nj*nk)                #for doulbe-precision data        
                data = struct.unpack(fmt,bdata)
                ug[var] = np.array(data).reshape((ni,nj,nk),order="F")
                #ug[var] = np.array(data).reshape((ni,nj,nk))

                #改行文字を読み飛ばし
                f.read(1)


        #終了
        print ("\nend of read\n")


    #出力形式に合わせて変数を定義
    xu = np.linspace(x0,x0+(ni-1)*dx,ni)
    yu = np.linspace(y0,y0+(nj-1)*dy,nj)
    zu = np.linspace(z0,z0+(nk-1)*dz,nk)

    step_tmp = fn.split('/')[-1].split('.')[-3] #e.g., dirname/cb128.7.vtk -> cb128
    step = int(re.findall('[0-9]+', step_tmp)[0]) #cb128 -> 128


    return [xu, yu, zu, ug, step, time, zred]


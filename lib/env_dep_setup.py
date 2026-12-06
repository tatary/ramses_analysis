# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
#
# Description:
#   ヘッダファイルとして読み込んで、環境毎に異なる設定をおこなう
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
print ("*------- Begin environment dependent configuration -------*")
print ("  hostname = "+hostname)

#
#draco
#
if 'draco' in hostname: #dracoという文字列がhostnameに含まれれば
    print ("  configuration for draco used\n")
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '~/local/bin/python'
    FFMPEG = 'ffmpeg'    
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
#
#an
#
elif 'an' in hostname: #anという文字列がhostnameに含まれれば
    print ("  configuration for an used\n")
    DWARFDIR = '~/ramses/dwarf'
    PYTHON = '~/anaconda3/bin/python'
    FFMPEG = '~/bin/ffmpeg'        
    import matplotlib           
    matplotlib.use('Agg')     #$DISPLAY云々のエラーを回避
#
#その他 (MBPを想定)
#
else:
    print ("  configuration for MBP or others used")
    DWARFDIR = '~/projects/dwarf'
    #PYTHON = '/usr/local/anaconda3/bin/python'
    PYTHON = 'python3'
    FFMPEG = 'ffmpeg'
    import matplotlib

print ("*------- End environment dependent configuration -------*")
    
#---------------------------------------------------#
#---------------------------------------------------#

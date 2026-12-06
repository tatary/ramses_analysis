# -*- coding: utf-8 -*-
#------------------------------------------------------------------------------#
# Friedman eq.を積分して、scale factorとtのtableを作成
# Ramsesで使われているFortranの関数をpythonに移植
# omega_radを考えていないので、z > 1000ぐらいでは結構ずれているので混乱しないように注意
# axp_tauとaxp_tを両方解いている意味もちょっとよくわからない
#
# input:
#  - omega_m (default=0.315)
#  - omega_l (default=0.685)
#  - omega_k (deafult=0)
#  - H0      (in km/s/Mpc; default=67.4)
#
# output:
#  - aexp_frd: scale factor
#  - hexp_frd: hubble parameter = adot/a
#  - tau_frd: conformal time
#  - t_frd: proper time
#------------------------------------------------------------------------------#

import numpy as np


def get_scale_factor_table(omega_m=0.315,omega_l=0.685,H0=67.4):

    
    n_frd=1000     #number of data in the table

    omega_k = 1 - omega_m - omega_l

    #initialize variables
    aexp_frd = np.zeros(n_frd)
    hexp_frd = np.zeros(n_frd)
    tau_frd = np.zeros(n_frd)
    t_frd = np.zeros(n_frd)
    time_tot=0

    #------------------------------------------------#
    # current parameters used in music (KS MODIFIED)
    #------------------------------------------------#
    # real*8::omega_m=0.276,omega_l=0.724,omega_k=0,time_tot # WMAP?
    # real*8::H0=70.3 # km/s/Mpc
    # real*8::omega_m=0.315,omega_l=0.685,omega_k=0,time_tot # Planck?
    # real*8::H0=67.4 # km/s/Mpc    

    # For details, see friedman below.
    # aexp_frd : scale factor
    # hexp_frd : Hubble parameter
    # tau_frd  : conformal time
    # t        : look-back time
    # An info file gives the scale factor and t in lookback time.


    # friedman(omega_m,omega_l,omega_k,\
    #          1.e-6,1.e-3,aexp_frd,hexp_frd,tau_frd,t_frd,n_frd,time_tot)

    #積分の精度、1e-4ぐらいあれば十分そうだが、元々のFortran版では1d-6とされていたので、もしかしたら注意が必要
    alpha_precision = 1e-4

    #tableの最初のscale factor
    aexp_min=1e-4

    #Integrate Friedman equation
    # friedman(omega_m,omega_l,omega_k,\
    #          1e-4,1.e-3,aexp_frd,hexp_frd,tau_frd,t_frd,n_frd,time_tot)
    friedman(omega_m,omega_l,omega_k,\
             alpha_precision,aexp_min,aexp_frd,hexp_frd,tau_frd,t_frd,n_frd,time_tot)    

    # pen(17, file='table.dat', status='replace') #KS ADDED

    # for i in range(n_frd):
    #     print ("KS DEBUG:", aexp_frd[i],hexp_frd[i],tau_frd[i],t_frd[i])

    #aexp=0の値を配列の最初にinsert
    aexp_frd=np.insert(aexp_frd,0,1)
    hexp_frd=np.insert(hexp_frd,0,1)
    tau_frd=np.insert(tau_frd,0,0)
    t_frd=np.insert(t_frd,0,0)

    return aexp_frd,hexp_frd,tau_frd,t_frd
    ############################################################################
    ############################################################################



def dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0):
    dadtau = axp_tau*axp_tau*axp_tau *  \
    ( O_mat_0 + \
      O_vac_0 * axp_tau*axp_tau*axp_tau + \
      O_k_0   * axp_tau )
    dadtau = np.sqrt(dadtau)
    return dadtau

def dadt(axp_t,O_mat_0,O_vac_0,O_k_0):
    dadt   = (1.0e0/axp_t)* \
    ( O_mat_0 + \
      O_vac_0 * axp_t*axp_t*axp_t + \
      O_k_0   * axp_t )
    dadt = np.sqrt(dadt)
    return dadt

def friedman(O_mat_0,O_vac_0,O_k_0,alpha,axp_min,
             axp_out,hexp_out,tau_out,t_out,ntable,age_tot):

    # #######################################################
    # This subroutine assumes that axp = 1 at z = 0 (today) #
    # and that t and tau = 0 at z = 0 (today).              #
    # axp is the expansion factor, hexp the Hubble constant #
    # defined as hexp=1/axp*daxp/dtau, tau the conformal    #
    # time, and t the look-back time, both in unit of 1/H0. #
    # alpha is the required accuracy and axp_min is the     #
    # starting expansion factor of the look-up table.       #
    # ntable is the required size of the look-up table.     #
    # #######################################################

    axp_tau = 1.0e0
    axp_t = 1.0e0
    tau = 0.0e0
    t = 0.0e0
    nstep = 0
  
    while ((axp_tau >= axp_min) or (axp_t >= axp_min)):
        nstep = nstep + 1
        dtau = alpha * axp_tau / dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)
        axp_tau_pre = axp_tau - dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)*dtau/2.e0
        axp_tau = axp_tau - dadtau(axp_tau_pre,O_mat_0,O_vac_0,O_k_0)*dtau
        tau = tau - dtau

        dt = alpha * axp_t / dadt(axp_t,O_mat_0,O_vac_0,O_k_0)
        axp_t_pre = axp_t - dadt(axp_t,O_mat_0,O_vac_0,O_k_0)*dt/2.e0
        axp_t = axp_t - dadt(axp_t_pre,O_mat_0,O_vac_0,O_k_0)*dt
        t = t - dt


    age_tot=-t
    nskip=int(nstep/ntable)
    axp_t = 1.e0
    t = 0.e0
    axp_tau = 1.e0
    tau = 0.e0
    nstep = 0
    nout=0
    t_out[nout]=t
    tau_out[nout]=tau
    axp_out[nout]=axp_tau
    hexp_out[nout]=dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)/axp_tau

    while ( (axp_tau >= axp_min) or (axp_t >= axp_min) ):
  
        nstep = nstep + 1
        dtau = alpha * axp_tau / dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)
        axp_tau_pre = axp_tau - dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)*dtau/2.e0
        axp_tau = axp_tau - dadtau(axp_tau_pre,O_mat_0,O_vac_0,O_k_0)*dtau
        tau = tau - dtau

        dt = alpha * axp_t / dadt(axp_t,O_mat_0,O_vac_0,O_k_0)
        axp_t_pre = axp_t - dadt(axp_t,O_mat_0,O_vac_0,O_k_0)*dt/2.e0
        axp_t = axp_t - dadt(axp_t_pre,O_mat_0,O_vac_0,O_k_0)*dt
        t = t - dt

        if(nstep%nskip==0 and nout < ntable):
            #print ("nstep, nout", nstep, nout)
            t_out[nout]=t
            tau_out[nout]=tau
            axp_out[nout]=axp_tau
            hexp_out[nout]=dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)/axp_tau
            nout=nout+1

    t_out[ntable-1]=t
    tau_out[ntable-1]=tau
    axp_out[ntable-1]=axp_tau
    hexp_out[ntable-1]=dadtau(axp_tau,O_mat_0,O_vac_0,O_k_0)/axp_tau


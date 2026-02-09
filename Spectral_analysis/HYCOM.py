#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 12:18:07 2025

@author: tristan
"""

import sys
sys.path.append('../')  # Or path to which are saved the classes SwotUtilities and PSD
import glob
import numpy as np
import matplotlib.pyplot as plt
from SWOT_utilities import SwotUtilities
from PSD import PSD
import xarray as xr
from scipy.interpolate import RectBivariateSpline



def space_average_1_file(filename, localbox, variable='ssha_filtered', 
                         dt_swot=2000, dt_hycom=1000, win=0.1, smo=5, ci=95):
    '''
    Takes 1 SWOT data file, computes the energy specter from each column and 
    averages it. Also looks for the corresponding HYCOM results file, interpolates the data
    on the SWOT coordinates and computes the average energy specter.

    Parameters
    ----------
    filename : str
        DESCRIPTION.
    localbox : 
        Spacial limits for the data.
    variable : str, optional
        The variable to extract from SWOT. The default is 'ssha_filtered'.
    dt : int, optional
        Spacial resolution (2000 for Expert files, 250 for Unsmoothed). The default is 2000.
    win, smo, ci: float, int, int
        PSD Parameters

    Returns
    -------
    4 lists
            [east_series, east_specters, east_mean, east_fff, east_lat, east_lon], 
            [west_series, west_specters, west_mean, west_fff, west_lat, west_lon],
            [east_hycom_series, east_hycom_specters, east_hycom_mean, east_hycom_fff], 
            [west_hycom_series, west_hycom_specters, west_hycom_mean, west_hycom_fff]
        The distinction east and west is for east and west side of the SWOT swath,
        the the 'fff' are the wavenumbers, 'lat' and 'lon' are the coordinates of the series

    '''
    study = SwotUtilities(filename, localbox)
    if study.isEmpty(localbox):
        return
    if study.find_GOM_file(variable=variable) is None:
        return
    # SWOT lines --------------------------------------------------------------
    # First does the work on the SWOT files, separating the east and the west sides to avoid NaN problems in the middle
    # ======== East lines
    east_series = []
    east_lat = []
    east_lon = []
    east_specters = []
    east_fff = 0
    indices = study.get_indices()
    #indices = None
    for i in study.get_eastern_lines():
        # Gets the spacial along-track series
        if indices is None:
            lon, lat, serie_i, indices = study.get_line(n=i, variable=variable, regularize=True)
        else:
            lon, lat, serie_i, _ = study.get_line(n=i, variable=variable, indices=indices)
        east_series.append(serie_i)
        # Gets the coordinates
        east_lat.append(lat)
        east_lon.append(lon)
        # Computes the energy specter for each line
        spec_i = PSD(serie_i, len(serie_i), dt_swot, win, smo, ci)
        east_fff, hepya, _ = spec_i.specs()
        east_specters.append(hepya)
    east_series = np.array(east_series)
    east_specters = np.array(east_specters)
    
    #  ======== West lines
    # Same thing west of the swath
    west_series = []
    west_lat = []
    west_lon = []
    west_specters = []
    west_fff = 0
    #indices = None
    for i in study.get_western_lines():
        if indices is None:
            lon, lat, serie_i, indices = study.get_line(n=i, variable=variable, regularize=True)
        else:
            lon, lat, serie_i, _ = study.get_line(n=i, variable=variable, indices=indices)
        west_series.append(serie_i)
        west_lon.append(lon)
        west_lat.append(lat)
        spec_i = PSD(serie_i, len(serie_i), dt_swot, win, smo, ci)
        west_fff, hepya, _ = spec_i.specs()
        west_specters.append(hepya)
    west_series = np.array(west_series)
    west_specters = np.array(west_specters)
    
    east_mean = np.mean(east_specters, axis=0)
    west_mean = np.mean(west_specters, axis=0)
    
    # HYCOM interpolation -----------------------------------------------------
    HYCOM_file = study.find_GOM_file(variable=variable)
    ds_hycom = xr.open_dataset(HYCOM_file)
    ds_hycom = ds_hycom.isel(MT=0)
    ds_hycom = ds_hycom.isel(Depth=0)
    ds_hycom = study.subset_ds(ds_hycom, localbox, data_type='HYCOM')
    lon = ds_hycom['Longitude'].values
    lat = ds_hycom['Latitude'].values
    # if variable=='ssha_filtered':
    #     val = ds_hycom['ssh'].values
    # Gets the matching values from the HYCOM file
    if variable=='ugos_filtered':
        val = ds_hycom['u'].values
    elif variable=='vgos_filtered':
        val = ds_hycom['v'].values
    elif variable=='velocity':
        val = np.sqrt(ds_hycom['u'].values**2 + ds_hycom['v'].values**2)
    # Prepares the intrerpolation grid
    f = RectBivariateSpline(lon, lat, val.T)
    
    # ======== East lines
    east_hycom_series = []
    east_hycom_specters = []
    east_hycom_fff = 0
    indices = None
    for i in range(len(east_lon)):
        lon_i = east_lon[i]
        lat_i = east_lat[i]
        if study.type in ['Expert', 'Basic']:   
            # As the expert file has a res of 2000 and HYCOM of 1000, we double the number of points to be interpolated
            lon_i = np.linspace(lon_i[0], lon_i[-1], 2*len(lon_i))
            lat_i = np.linspace(lat_i[0], lat_i[-1], 2*len(lat_i))
        # evaluates the values on the coordinates of SWOT, with the HYCOM data
        serie_i = f.ev(lon_i, lat_i)
        east_hycom_series.append(serie_i)
        # Computes the energy specter
        spec_i = PSD(serie_i, len(serie_i), dt_hycom, win, smo, ci)
        east_hycom_fff, hepya, _ = spec_i.specs()
        east_hycom_specters.append(hepya)
    east_hycom_series = np.array(east_hycom_series)
    east_hycom_specters = np.array(east_hycom_specters)
    
    #  ======== West lines
    west_hycom_series = []
    west_hycom_specters = []
    west_hycom_fff = 0
    indices = None
    for i in range(len(west_lon)):
        lon_i = west_lon[i]
        lat_i = west_lat[i]
        if study.type in ['Expert', 'Basic']:
            # As the expert file has a res of 2000 and HYCOM of 1000, we double the number of points to be interpolated
            lon_i = np.linspace(lon_i[0], lon_i[-1], 2*len(lon_i))
            lat_i = np.linspace(lat_i[0], lat_i[-1], 2*len(lat_i))
        serie_i = f.ev(lon_i, lat_i)
        west_hycom_series.append(serie_i)
        spec_i = PSD(serie_i, len(serie_i), dt_hycom, win, smo, ci)
        west_hycom_fff, hepya, _ = spec_i.specs()
        west_hycom_specters.append(hepya)
    west_hycom_series = np.array(west_hycom_series)
    west_hycom_specters = np.array(west_hycom_specters)
    
    east_hycom_mean = np.mean(east_hycom_specters, axis=0)
    west_hycom_mean = np.mean(west_hycom_specters, axis=0)

    return ([east_series, east_specters, east_mean, east_fff, east_lat, east_lon], 
            [west_series, west_specters, west_mean, west_fff, west_lat, west_lon],
            [east_hycom_series, east_hycom_specters, east_hycom_mean, east_hycom_fff], 
            [west_hycom_series, west_hycom_specters, west_hycom_mean, west_hycom_fff])


def get_slope(k1, k2, k, E):
    i1 = np.argmin(np.abs(k1 - k))
    i2 = np.argmin(np.abs(k2 - k))
    k1 = k[i1]
    k2 = k[i2]
    y1 = E[i1]
    y2 = E[i2]
    return k1, k2, y1, y2, np.log(y1/y2)/np.log(k1/k2)

def plot_slope(ax, k1, y1, k2, y2, slope):
    ax.loglog([k1, k2], [y1, y2], linestyle='--', color='red')
    ax.text(k1, y1, fr'$k^{round(slope, 2)}$')
    

def compute_and_plot_means(treks, loc_boxes, var, res_hycom=1000, 
                           save_directory='./HYCOM/data_averages/'):
    fig = plt.figure()
    for i, t in enumerate(treks):
        ax = fig.add_subplot()
        ax.axhline(1, color='black')
        files_SWOT = glob.glob(f'/home2/base_de_dados/SWOT/v3_0/Expert/*_{t}_*')
        # files_SWOT = ['/home2/base_de_dados/SWOT/SWOT_L3_LR_SSH_Expert_007_188_20231130T022452_20231130T031618_v2.0.1.nc']
        SWOT_mean = []
        HYCOM_mean = []
        for f in files_SWOT:
            print(f)
            output = space_average_1_file(f, loc_boxes[i], variable=var, dt_hycom=res_hycom)
            if output is None:
                continue
            east_swot, west_swot, east_hycom, west_hycom = output
            np.savetxt(f'{save_directory}SWOT_{var}_wavenumbers_t{t}', east_swot[3])
            # East lines
            np.savetxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_east', east_swot[2])
            SWOT_mean.append(east_swot[2])
            
            # West lines
            np.savetxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_west', east_swot[2])
            SWOT_mean.append(west_swot[2])
            
            # HYCOM
            indices = np.where(east_hycom[3] < 1/res_hycom)     # Only keeps the frequencies that can be reached with the HYCOM grade
            np.savetxt(f'{save_directory}HYCOM_{var}_wavenumbers_t{t}', east_hycom[3][indices])
            np.savetxt(f'{save_directory}HYCOM_{var}_t{t}_c{f[-49:-46]}_east', east_hycom[2][indices])
            HYCOM_mean.append(east_hycom[2][indices])
            np.savetxt(f'{save_directory}HYCOM_{var}_t{t}_c{f[-49:-46]}_west', west_hycom[2][indices])
            HYCOM_mean.append(west_hycom[2][indices])
            
            # Plot
            ax.loglog(east_swot[3], (east_swot[2]+west_swot[2])/2, color='cyan', alpha=0.07)
            ax.loglog(east_hycom[3][indices], (east_hycom[2][indices]+west_hycom[2][indices])/2, color='green', alpha=0.1)
        
        SWOT_mean = np.array(SWOT_mean)
        HYCOM_mean = np.array(HYCOM_mean)
        SWOT_mean = np.mean(SWOT_mean, axis=0)
        np.savetxt(f'{save_directory}SWOT_{var}_mean_t{t}', SWOT_mean)
        HYCOM_mean = np.mean(HYCOM_mean, axis=0)
        np.savetxt(f'{save_directory}HYCOM_{var}_mean_t{t}', HYCOM_mean)
        
        ax.loglog(east_swot[3], SWOT_mean, color='blue', label='SWOT v3.0')
        ax.loglog(east_hycom[3][indices], HYCOM_mean, color='darkgreen', label='HYCOM')
        
        # plot the slopes
        # k1, k2, y1, y2, slope1 = get_slope(10**-5, 1/12500, east_swot[3], SWOT_mean)
        # plot_slope(ax, k1, y1, k2, y2, slope1)
        # k1, k2, y1, y2, slope2 = get_slope(1/12500, 1/5000, east_swot[3], SWOT_mean)
        # plot_slope(ax, k1, y1, k2, y2, slope2)
        
        ax.axvline(1/40000, linestyle='--')
        ax.axvline(1/5000, linestyle='--')
        ax.grid()
        ax.set_ylabel(r'Spectral density [$m^2/m$]')
        ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.legend()
        ax.set_ylim(10**-6, 2*10**4)
        ax.set_xlim(5*10**-7, 10**-3)
        plt.title(f'HYCOM & SWOT time average - trek {t}')
        fig.savefig('Test_PSD_HYCOM')
        fig.clear()
    plt.close()


def compute_and_plot_means_no_save(treks, loc_boxes, var, res_hycom=1000):
    fig = plt.figure()
    for i, t in enumerate(treks):
        ax = fig.add_subplot()
        ax.axhline(1, color='black')
        files_SWOT = glob.glob(f'/home2/base_de_dados/SWOT/v3_0/Expert/*_{t}_*')
        # files_SWOT = ['/home2/base_de_dados/SWOT/SWOT_L3_LR_SSH_Expert_007_188_20231130T022452_20231130T031618_v2.0.1.nc']
        SWOT_mean = []
        HYCOM_mean = []
        for f in files_SWOT:
            print(f)
            output = space_average_1_file(f, loc_boxes[i], variable=var, dt_hycom=res_hycom)
            if output is None:
                continue
            east_swot, west_swot, east_hycom, west_hycom = output
            # East lines
            SWOT_mean.append(east_swot[2])
            
            # West lines
            SWOT_mean.append(west_swot[2])
            
            # HYCOM
            indices = np.where(east_hycom[3] < 1/res_hycom)     # Only keeps the frequencies that can be reached with the HYCOM grade
            HYCOM_mean.append(east_hycom[2][indices])
            HYCOM_mean.append(west_hycom[2][indices])
            
            # Plot
            ax.loglog(east_swot[3], (east_swot[2]+west_swot[2])/2, color='cyan', alpha=0.07)
            ax.loglog(east_hycom[3][indices], (east_hycom[2][indices]+west_hycom[2][indices])/2, color='green', alpha=0.1)
        
        SWOT_mean = np.array(SWOT_mean)
        HYCOM_mean = np.array(HYCOM_mean)
        SWOT_mean = np.mean(SWOT_mean, axis=0)
        HYCOM_mean = np.mean(HYCOM_mean, axis=0)
        
        ax.loglog(east_swot[3], SWOT_mean, color='blue', label='SWOT v3.0')
        ax.loglog(east_hycom[3][indices], HYCOM_mean, color='darkgreen', label='HYCOM')
        
        # plot the slopes
        # k1, k2, y1, y2, slope1 = get_slope(10**-5, 1/12500, east_swot[3], SWOT_mean)
        # plot_slope(ax, k1, y1, k2, y2, slope1)
        # k1, k2, y1, y2, slope2 = get_slope(1/12500, 1/5000, east_swot[3], SWOT_mean)
        # plot_slope(ax, k1, y1, k2, y2, slope2)
        
        ax.axvline(1/40000, linestyle='--')
        ax.axvline(1/5000, linestyle='--')
        ax.grid()
        ax.set_ylabel(r'Spectral density [$m^2/m$]')
        ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.legend()
        ax.set_ylim(10**-6, 2*10**4)
        ax.set_xlim(5*10**-7, 10**-3)
        plt.title(f'HYCOM & SWOT time average - trek {t}')
        fig.savefig('Test_PSD_HYCOM')
        fig.clear()
    plt.close()


lon_range = -87, -83
lat_range = 23.3, 29
localbox_188 = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]
swot_file = '/home2/base_de_dados/SWOT/SWOT_L3_LR_SSH_Expert_038_188_20250906T214220_20250906T223346_v2.0.1.nc'
#study_188 = SwotUtilities(swot_file, localbox_188)

lon_range = -95, -91
lat_range = 19.5, 28.5
localbox_231 = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]
swot_file = '/home2/base_de_dados/SWOT/SWOT_L3_LR_SSH_Expert_038_231_20250908T103433_20250908T112559_v2.0.1.nc'
#study_231 = SwotUtilities(swot_file, localbox_231)

treks = ['231']
loc_boxes = [localbox_231]
var = 'velocity'

compute_and_plot_means_no_save(treks, loc_boxes, var, res_hycom=1000)

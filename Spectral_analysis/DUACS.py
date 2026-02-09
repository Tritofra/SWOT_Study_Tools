#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 31 10:15:43 2025

@author: tristan
"""

import sys
sys.path.append('../')
from SWOT_utilities import SwotUtilities
from PSD import PSD
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import xarray as xr
from scipy.interpolate import RectBivariateSpline


def space_average_1_file(filename, localbox, variable='ssha_filtered', 
                         dt=2000, win=0.1, smo=5, ci=95):
    '''
    Takes 1 SWOT data file, computes the energy specter from each column and 
    averages it. Also looks for the corresponding DUACS file, interpolates the data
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
            [east_duacs_series, east_duacs_specters, east_duacs_mean, east_duacs_fff], 
            [west_duacs_series, west_duacs_specters, west_duacs_mean, west_duacs_fff]
        The distinction east and west is for east and west side of the SWOT swath,
        the the 'fff' are the wavenumbers, 'lat' and 'lon' are the coordinates of the series

    '''
    study = SwotUtilities(filename, localbox)
    if study.isEmpty(localbox): # Continues if the file is empty
        return
    
    # SWOT lines --------------------------------------------------------------
    # First does the work on the SWOT files, separating the east and the west sides to avoid NaN problems in the middle
    # ======== East lines
    east_series = []
    east_lat = []
    east_lon = []
    east_specters = []
    east_fff = 0
    indices = study.get_indices()   # along-track indices 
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
        spec_i = PSD(serie_i, len(serie_i), dt, win, smo, ci)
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
        spec_i = PSD(serie_i, len(serie_i), dt, win, smo, ci)
        west_fff, hepya, _ = spec_i.specs()
        west_specters.append(hepya)
    west_series = np.array(west_series)
    west_specters = np.array(west_specters)
    
    east_mean = np.mean(east_specters, axis=0)
    west_mean = np.mean(west_specters, axis=0)
    
    # DUACS interpolation -----------------------------------------------------
    DUACS_file = study.find_DUACS_file()
    ds_duacs = xr.open_dataset(DUACS_file)
    ds_duacs = ds_duacs.isel(time=0)
    ds_duacs = study.subset_ds(ds_duacs, localbox, data_type='DUACS')
    lon = ds_duacs['longitude'].values
    lat = ds_duacs['latitude'].values
    # Gets the matching values from the DUACS file
    if variable=='ssha_filtered':
        val = ds_duacs['sla'].values
    elif variable=='ugos_filtered':
        val = ds_duacs['ugos'].values
    elif variable=='vgos_filtered':
        val = ds_duacs['vgos'].values
    elif variable=='velocity':
        val = np.sqrt(ds_duacs['ugos'].values**2 + ds_duacs['vgos'].values**2)
    # Prepares the intrerpolation grid
    f = RectBivariateSpline(lon, lat, val.T)
    
    # ======== East lines
    east_duacs_series = []
    east_duacs_specters = []
    east_duacs_fff = 0
    indices = None
    for i, l in enumerate(east_lon):
        # evaluates the values on the coordinates of SWOT, with the DUACS data
        serie_i = f.ev(east_lon[i], east_lat[i])
        east_duacs_series.append(serie_i)
        # Computes the energy specter
        spec_i = PSD(serie_i, len(serie_i), dt, win, smo, ci)
        east_duacs_fff, hepya, _ = spec_i.specs()
        east_duacs_specters.append(hepya)
    east_duacs_series = np.array(east_duacs_series)
    east_duacs_specters = np.array(east_duacs_specters)
    
    #  ======== West lines
    west_duacs_series = []
    west_duacs_specters = []
    west_duacs_fff = 0
    indices = None
    for i, l in enumerate(west_lon):
        serie_i = f.ev(west_lon[i], west_lat[i])
        west_duacs_series.append(serie_i)
        spec_i = PSD(serie_i, len(serie_i), dt, win, smo, ci)
        west_duacs_fff, hepya, _ = spec_i.specs()
        west_duacs_specters.append(hepya)
    west_duacs_series = np.array(west_duacs_series)
    west_duacs_specters = np.array(west_duacs_specters)
    
    east_duacs_mean = np.mean(east_duacs_specters, axis=0)
    west_duacs_mean = np.mean(west_duacs_specters, axis=0)

    return ([east_series, east_specters, east_mean, east_fff, east_lat, east_lon], 
            [west_series, west_specters, west_mean, west_fff, west_lat, west_lon],
            [east_duacs_series, east_duacs_specters, east_duacs_mean, east_duacs_fff], 
            [west_duacs_series, west_duacs_specters, west_duacs_mean, west_duacs_fff])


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


def compute_and_plot_means(treks, loc_boxes, var, save_directory='/home2/tristan/SWOT/gulf_of_mexico/DUACS/data_averages/', 
			   SWOT_directory='/home2/base_de_dados/SWOT/v2_0_1/Expert/'):
    '''
    Computes the spacial average of the energy specter for each cycles of each track given.
    For each track, generates a plot of this specter and the one from the matching DUACS file

    Parameters
    ----------
    treks : list of str
        List of the tracks to work on.
    loc_boxes : 
        List of the localboxes of the tracks (has to be in the same order).
    var : str
        variable of interest.
    save_directory :  optional
        The default is '/home2/tristan/SWOT/gulf_of_mexico/DUACS/data_averages/'.
    SWOT_directory :  optional
        The default is '/home2/base_de_dados/SWOT/v2_0_1/Expert/'.

    Returns
    -------
    None.

    '''
    fig = plt.figure()
    for i, t in enumerate(treks):
        # For each tracks, prepares the figure
        ax = fig.add_subplot()
        ax.axhline(1, color='black')
        # Looks for each cycle available
        files_SWOT = glob.glob(f'{SWOT_directory}*Expert_???_{t}_*')
        SWOT_mean = []
        DUACS_mean = []
        for f in files_SWOT:
            print(f)
            # For each cycle, computes the spacial average
            output = space_average_1_file(f, loc_boxes[i], variable=var)
            if output is None:
                continue
            east_swot, west_swot, east_duacs, west_duacs = output
            np.savetxt(f'{save_directory}SWOT_{var}_wavenumbers_t{t}', east_swot[3])
            # East lines
            np.savetxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_east', east_swot[2])
            SWOT_mean.append(east_swot[2])
            
            # West lines
            np.savetxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_west', east_swot[2])
            SWOT_mean.append(west_swot[2])
            
            # DUACS
            indices = np.where(east_duacs[3] < 1/12500)     # Only keeps the frequencies that can be reached with the DUACS grade
            np.savetxt(f'{save_directory}DUACS_{var}_wavenumbers_t{t}', east_duacs[3][indices])
            np.savetxt(f'{save_directory}DUACS_{var}_t{t}_c{f[-49:-46]}_east', east_duacs[2][indices])
            DUACS_mean.append(east_duacs[2][indices])
            np.savetxt(f'{save_directory}DUACS_{var}_t{t}_c{f[-49:-46]}_west', west_duacs[2][indices])
            DUACS_mean.append(west_duacs[2][indices])
            
            # Plot
            ax.loglog(east_swot[3], (east_swot[2]+west_swot[2])/2, color='cyan', alpha=0.07)
            ax.loglog(east_duacs[3][indices], (east_duacs[2][indices]+west_duacs[2][indices])/2, color='orange', alpha=0.1)
        
        SWOT_mean = np.array(SWOT_mean)
        DUACS_mean = np.array(DUACS_mean)
        SWOT_mean = np.mean(SWOT_mean, axis=0)
        np.savetxt(f'{save_directory}/SWOT_{var}_mean_t{t}', SWOT_mean)
        DUACS_mean = np.mean(DUACS_mean, axis=0)
        np.savetxt(f'{save_directory}DUACS_{var}_mean_t{t}', DUACS_mean)
        
        ax.loglog(east_swot[3], SWOT_mean, color='blue', label='SWOT v2.0.1')
        ax.loglog(east_duacs[3][indices], DUACS_mean, color='orange', label='DUACS')
        
        # plot the slopes
        k1, k2, y1, y2, slope1 = get_slope(0.5*10**-5, 1/12500, east_swot[3], SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope1)
        k1, k2, y1, y2, slope2 = get_slope(1/12500, 1/5000, east_swot[3], SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope2)
        
        ax.axvline(1/40000, linestyle='--')     # Plots vertical line for Rossby deformation radius limit
        # ax.axvline(1/5000, linestyle='--')
        ax.grid()
        ax.set_ylabel(r'Spectral density [$m^2/m$]')
        ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.legend()
        ax.set_ylim(10**-6, 2*10**4)
        ax.set_xlim(5*10**-7, 3*10**-4)
        ax.set_title(f'DUACS & SWOT time average - trek {t}')
        # fig.savefig('')
        fig.clear()
    plt.close()


def compute_and_plot_means_no_save(treks, loc_boxes, var, 
			   		SWOT_directory='/home2/base_de_dados/SWOT/v2_0_1/Expert/'):
    '''
    Same as compute_and_plot_means, but without saveing the files
    '''
    fig = plt.figure()
    for i, t in enumerate(treks):
        ax = fig.add_subplot()
        ax.axhline(1, color='black')
        files_SWOT = glob.glob(f'{SWOT_directory}*Expert_???_{t}_*')
        SWOT_mean = []
        DUACS_mean = []
        for f in files_SWOT:
            print(f)
            output = space_average_1_file(f, loc_boxes[i], variable=var)
            if output is None:
                continue
            east_swot, west_swot, east_duacs, west_duacs = output

            # East lines
            SWOT_mean.append(east_swot[2])
            
            # West lines
            SWOT_mean.append(west_swot[2])
            
            # DUACS
            indices = np.where(east_duacs[3] < 1/12500)     # Only keeps the frequencies that can be reached with the DUACS grade
            DUACS_mean.append(east_duacs[2][indices])
            DUACS_mean.append(west_duacs[2][indices])
            
            # Plot
            ax.loglog(east_swot[3], (east_swot[2]+west_swot[2])/2, color='cyan', alpha=0.07)
            ax.loglog(east_duacs[3][indices], (east_duacs[2][indices]+west_duacs[2][indices])/2, color='orange', alpha=0.1)
        
        SWOT_mean = np.array(SWOT_mean)
        DUACS_mean = np.array(DUACS_mean)
        SWOT_mean = np.mean(SWOT_mean, axis=0)
        DUACS_mean = np.mean(DUACS_mean, axis=0)
        
        ax.loglog(east_swot[3], SWOT_mean, color='blue', label='SWOT v2.0.1')
        ax.loglog(east_duacs[3][indices], DUACS_mean, color='orange', label='DUACS')
        
        # plot the slopes
        k1, k2, y1, y2, slope1 = get_slope(0.5*10**-5, 1/12500, east_swot[3], SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope1)
        k1, k2, y1, y2, slope2 = get_slope(1/12500, 1/5000, east_swot[3], SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope2)
        
        ax.axvline(1/40000, linestyle='--')
        # ax.axvline(1/5000, linestyle='--')
        ax.grid()
        ax.set_ylabel(r'Spectral density [$m^2/m$]')
        ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.legend()
        ax.set_ylim(10**-6, 2*10**4)
        ax.set_xlim(5*10**-7, 3*10**-4)
        ax.set_title(f'DUACS & SWOT time average - trek {t}')
        fig.savefig('Test_PSD_DUACS')
        fig.clear()
    plt.close()

    

def plot_means_from_files(treks, loc_boxes, var, save_directory):
    '''
    Same as compute_and_plot_means, but taking the data from the saved files instead of computing them
    '''
    fig = plt.figure(figsize=(6, 5))
    for i, t in enumerate(treks): 
        ax = fig.add_subplot()
        ax.axhline(1, color='black')
        files_SWOT = glob.glob(f'/home2/base_de_dados/SWOT/*_{t}_*')
        for f in files_SWOT:
            #print(f)
            study = SwotUtilities(f, loc_boxes[i])
            if study.isEmpty(loc_boxes[i]):
                continue
            # Load wavenumbers
            swot_k = np.loadtxt(f'{save_directory}SWOT_{var}_wavenumbers_t{t}')
            duacs_k = np.loadtxt(f'{save_directory}DUACS_{var}_wavenumbers_t{t}')
            
            # Load east & west SWOT
            east_swot = np.loadtxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_east')
            west_swot = np.loadtxt(f'{save_directory}SWOT_{var}_t{t}_c{f[-49:-46]}_west')
           
            # Load east & west DUACS
            east_duacs = np.loadtxt(f'{save_directory}DUACS_{var}_t{t}_c{f[-49:-46]}_east')
            west_duacs = np.loadtxt(f'{save_directory}DUACS_{var}_t{t}_c{f[-49:-46]}_west')
            
            # Plot
            ax.loglog(swot_k, (east_swot+west_swot)/2, color='cyan', alpha=0.07)
            ax.loglog(duacs_k, (east_duacs+west_duacs)/2, color='orange', alpha=0.1)
        
        SWOT_mean = np.loadtxt(f'{save_directory}SWOT_{var}_mean_t{t}')
        DUACS_mean = np.loadtxt(f'{save_directory}DUACS_{var}_mean_t{t}')
        
        ax.loglog(swot_k, SWOT_mean, color='blue', label='SWOT')
        ax.loglog(duacs_k, DUACS_mean, color='orange', label='DUACS')
        
        # plot the slopes
        k1, k2, y1, y2, slope1 = get_slope(10**-5, 1/12500, swot_k, SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope1)
        k1, k2, y1, y2, slope2 = get_slope(1/12500, 1/5000, swot_k, SWOT_mean)
        plot_slope(ax, k1, y1, k2, y2, slope2)
        k1, k2, y1, y2, slope3 = get_slope(1/40000, 1/10000, duacs_k, DUACS_mean)
        plot_slope(ax, k1, y1, k2, y2, slope3)
        
        ax.axvline(1/40000, linestyle='--')
        #ax.axvline(1/5000, linestyle='--')
        ax.grid()
        if var=='ssha_filtered':
            ax.set_ylabel(r'Spectral density [$m^2/m$]')
        if var=='velocity':
            ax.set_ylabel(r'Spectral density [$(m^2/s^2)/m$]')
        ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.legend()
        ax.set_ylim(10**-6, 10**5)
        ax.set_xlim(5*10**-7, 3*10**-4)
        ax.set_title(f'DUACS & SWOT {var} time average - trek {t}')
        fig.savefig('Test_PSD_DUACS')
        fig.clear()
    return



lon_range = -87, -83
lat_range = 23, 29.2
localbox_188 = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]

lon_range = -95, -91
lat_range = 19, 29
localbox_231 = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]

treks = ['188']
loc_boxes = [localbox_188]
var = 'velocity'
compute_and_plot_means_no_save(treks, loc_boxes, var='velocity')

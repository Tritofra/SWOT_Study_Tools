#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 13:21:16 2026

@author: tristan
"""

# This script takes SWOT files, computes vertical velocity and compare SSH and 
# w on a same spacial serie


import sys
sys.path.append('/home2/tristan/SWOT/energy_specter')
sys.path.append('/home2/tristan/SWOT/')
import matplotlib.gridspec as gridspec
import glob
import cartopy.crs as ccrs
from SWOT_utilities import SwotUtilities
from esqg_rewrite import SshFieldComputations
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


lon_range = -96, -91
lat_range = 19.4, 29
localbox_231 = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]

file_list = glob.glob('/home2/base_de_dados/SWOT/v3_0/Expert/*_231_*')
file_list.sort()
for swot_file231 in file_list:
    print(swot_file231)
    study = SwotUtilities(swot_file231, localbox_231)
    ds = study.ds
    
    z = [0, -150, -200]
    computations = SshFieldComputations(z, study=study, 
                                        d_lon=2000, d_lat=2000, 
                                        c=1.2, N02=6.72e-6, f0=1.e-4, rho0=1.e+3)
    
    # Compute the vertical velocity
    w = computations.compute_w_v2(filtering='gaussian', cutoff=5000)
    vorticity = study.compute_vorticity(normalize_f=True)
    indices = study.get_indices()
    ssh = study.ds['ssha_filtered'].values[indices, :]      # ssh and coordinates from swot
    lon = study.ds['longitude'].values[indices, :]
    lat = study.ds['latitude'].values[indices, :]
    
    lon_w = computations.lon[3:-3, 3:-3]        # coordinates for w calculated from swot 
    lat_w = computations.lat[3:-3, 3:-3]        # (+-3 because of limit problems with fft)
    
    # n_serie = 50    # Column of swot from which we extract the serie
    # ssh_serie = study.regularize_serie(ssh[:, n_serie])
    # lon_serie = lon[:, n_serie]
    # lat_serie = lat[:, n_serie]
    
    # w_serie_1 = w[1, :, n_serie-7]
    # w_serie_2 = w[2, :, n_serie-7]
    
    
    # Plot the SSH map with the spacial serie line on one side, and the values over the seri on the other
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1])
    
    lon_range = -96, -91
    lat_range = 18, 30
    localbox_map = [lon_range[0], lon_range[1], lat_range[0], lat_range[1]]
    
    # Map --------------------------------------
    
    #SSH
    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_map.coastlines()
    ax_map.set_extent(localbox_map)
    norm = mcolors.Normalize(vmin=-0.1, vmax=0.5)
    mappable = ax_map.pcolormesh(lon, lat, ssh, norm=norm, cmap="Spectral_r")
    ax_map.gridlines(draw_labels=True)
    fig.colorbar(mappable, ax=ax_map, label='SSHA [m]')
    ax_map.set_title('SSHA')
    # ax_map.scatter(lon_serie, lat_serie, color='red', marker='.')
    
    #Velocity
    ax_map_vel = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    ax_map_vel.coastlines()
    ax_map_vel.set_extent(localbox_map)
    norm = mcolors.Normalize(vmin=0, vmax=1)
    vel = np.sqrt(study.ds['ugos_filtered'].values[indices, :]**2 + study.ds['vgos_filtered'].values[indices, :]**2)
    u = study.ds['ugos_filtered'].values[indices, :]
    v = study.ds['vgos_filtered'].values[indices, :]
    #vel = study.ds['ugos_filtered'].values[indices, :]
    #mappable = ax_map_vel.pcolormesh(lon, lat, vel, norm=norm, cmap="magma")
    mappable = ax_map_vel.pcolormesh([[0]], [[0]], [[0]], norm=norm, cmap="magma")
    ax_map_vel.quiver(lon[::3, ::3], lat[::3, ::3], 
                  u[::3, ::3], 
                  v[::3, ::3],
                  vel[::3, ::3], norm=norm, cmap='magma', scale=15)
    ax_map_vel.gridlines(draw_labels=True)
    fig.colorbar(mappable, ax=ax_map_vel, label='|v| [m/s]')
    ax_map_vel.set_title('Geostrophic velocity magnitude')
    
    #Vertical velocity
    ax_map_w = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
    ax_map_w.coastlines()
    ax_map_w.set_extent(localbox_map)
    norm = mcolors.Normalize(vmin=-15, vmax=15)
    mappable = ax_map_w.pcolormesh(lon_w, lat_w, w[2, :, :], norm=norm, cmap="PuOr_r")
    ax_map_w.gridlines(draw_labels=True)
    fig.colorbar(mappable, ax=ax_map_w, label='w [m/year]')
    ax_map_w.set_title(f'w ({z[2]})')
    
    # Serie -------------------------------------
    
    # ax_serie = fig.add_subplot(gs[0, 0])
    # ax_serie.axhline(0, color='black', alpha=0.7)
    # max_ssh = np.max(np.absolute(ssh_serie))
    # ax_serie.plot(lat_serie, ssh_serie/max_ssh, label='SSHA', color='blue')
    
    # max_w_1 = np.max(np.absolute(w_serie_1))
    # max_w_2 = np.max(np.absolute(w_serie_2))
    # ax_serie.plot(lat_serie[3:-3], w_serie_1/max_w_1, label=fr'w/$w_m$ ({z[1]}m) [m/year]', color='orange')
    # ax_serie.plot(lat_serie[3:-3], w_serie_2/max_w_1, label=fr'w/$w_m$ ({z[2]}m) [m/year]', color='red')
    
    # ax_serie.grid()
    # ax_serie.legend()
    # ax_serie.set_ylim((-1, 1))
    
    fig.suptitle(f'Track {study.trek} - Cycle {study.cycle}')
    
    plt.savefig(f'/home2/tristan/SWOT/vertical_velocity/plots_w/plots_ssh_velocity_w/ssh_vel_w_{study.trek}_{study.cycle}_{-z[-1]}m')
    plt.close()




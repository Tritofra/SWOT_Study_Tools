#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 16:36:52 2025

@author: tristan
"""


from PSD import PSD
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import glob
from datetime import datetime, date, timedelta
from copy import copy
from scipy.interpolate import RectBivariateSpline
from scipy.signal import butter, sosfiltfilt
import pandas as pd


class SwotUtilities:
    def __init__(self, filename, localbox):
        '''
        Initiate a SwotUtilities object. The atributes of the object will be
         - filename
         - localbox
         - day : day of the end of the SWOT path
         - hour : hour of the end of the SWOT path
         - cycle
         - trek : track 
         - version
         - ds : xarray.dataset, extracted from the SWOT file
         - normalized : bool, the SWOT data must be between longitudes of -180 and +180.
                        If False, ds hasn4t been normalized and the longitudes are not between
                        -180 and +180. use the method 'normalized_ds' for normalization.

        Parameters
        ----------
        filename : str
            Path to the SWOT file.
        localbox : list
            Size 4 list with longitude min and max, and latitude min and max.
        '''
        self.filename = filename
        name = self.filename.split('/')[-1].split('_')
        self.day = name[8][:8]
        self.hour = name[8][9:11]
        self.cycle = name[5]
        self.trek = name[6]
        self.type = name[4]
        self.version = name[-1][:-3]
        self.localbox = localbox
        self.ds = xr.open_dataset(self.filename)
        self.normalized = False
        
        
    def normalized_ds(self, lon_min, lon_max, ds_entry=None):
        '''
        Normalizes the data set to fit within the min and maxi given longitudes

        Parameters
        ----------
        lon_min : float
        lon_max : float

        Returns
        -------
        self.ds
        '''
        lon = self.ds.longitude.values
        lon[lon < lon_min] += 360
        lon[lon > lon_max] -= 360
        self.ds.longitude.values = lon
        self.normalized = True
        return self.ds
    
    def day_number(self):
        '''
        Gets the number of the day in the year. Example, 02 of february would give 41.
        '''
        d = datetime.strptime(self.day, "%Y%m%d")
        day_of_year = d.timetuple().tm_yday
        day_of_year = str(day_of_year).zfill(3)
        return day_of_year

    
    def find_SWON_file(self, AVISO_path='/montaque/work/previsoes_operacional/AVISO/'):
        '''
        Find the AVISO SWON file corresponding to the SWOT file.

        Parameters
        ----------
        AVISO_path : str, optional
            Path to the AVISO files. The default is 
            '/montaque/work/previsoes_operacional/AVISO/'.

        Returns
        -------
        AVISO_file : str
            Path to the AVISO file

        '''
        AVISO_file = f'{AVISO_path}*global_swon_phy_l3_1hz_{self.day}*'
        if len(glob.glob(AVISO_file)) == 0:
            print('No AVISO SWON file')
            return None
        else : 
            AVISO_file  = glob.glob(AVISO_file)
            AVISO_file.sort()
        return AVISO_file[-1]        
    
    def find_GOM_file(self, GOM_path='/montaque/work/anacarinelara/GOM/GOMb0.01/2023/', variable='ssh'):
        '''
        Find the HYCOM GOM file corresponding to the SWOT file.

        Parameters
        ----------
        GOM_path : str, optional
            Path to the GOM files. The default is 
            '/montaque/work/anacarinelara/GOM/GOMb0.04/2023/'.
        variable : str, optional
            Changes which file is chosen, as not all variables are present in the same file. The default is ssh

        Returns
        -------
        GOM_file : str
            Path to the HYCOM GOM file

        '''
        day = self.day
        year = day[:4]
        hour = self.hour
        if year=='2023':
            if variable=='ssh':
                GOM_file = glob.glob(f'{GOM_path}*{day}_{hour}_2D.nc')
            elif variable=='velocity':
                GOM_file = glob.glob(f'{GOM_path}*{day}_{hour}_0m.nc')
            if len(GOM_file) == 0:
                print('No HYCOM file')
                return None
        else:
            if variable=='ssh':
                GOM_file = glob.glob(f'{GOM_path}*{year}_{self.day_number()}_{hour}_2d.nc')
            elif variable=='velocity':
                GOM_file = glob.glob(f'{GOM_path}*{year}_{self.day_number()}_{hour}_3z.nc')
            if len(GOM_file) == 0:
                print('No HYCOM file')
                return None
        return GOM_file[0]
        
    def find_DUACS_file(self, DUACS_path='/home2/previsao_operacional/AVISO_MAPS/'):
        '''
        Find the DUACS corresponding to the SWOT file

        Parameters
        ----------
        DUACS_path : TYPE, optional
            DESCRIPTION. The default is '/home2/previsao_operacional/AVISO_MAPS/'.

        Returns
        -------
        string
            Path to the DUACS file.

        '''
        DUACS_file = f'{DUACS_path}nrt_global_allsat_phy_l4_{self.day}*'
        if len(glob.glob(DUACS_file))==0:
            print('No DUACS file')
            return None
        else:
            DUACS_file = glob.glob(DUACS_file)
            DUACS_file.sort()
        return DUACS_file[-1]
    
    def subset_ds(self, ds_entry, localbox=None, data_type='DUACS'):
        '''
        Gets the xr dataset but cut to the localbox of interest.

        Parameters
        ----------
        ds_entry : xr dataset
            DUACS full dataset.
        localbox : list, optional
            Size 4 list with longitude min and max, and latitude min and max. 
            The default is None.

        Returns
        -------
        ds_subset : xr dataset

        '''
        ds_subset = copy(ds_entry)
        if localbox is None:
            localbox = self.localbox
        lon_range = localbox[0:2]
        lat_range = localbox[2:4]
        if data_type=='DUACS':
            mask_lon = ((ds_subset.longitude.values <= lon_range[1])
                        & (ds_subset.longitude.values >= lon_range[0]))
            mask_lat = ((ds_subset.latitude.values <= lat_range[1])
                        & (ds_subset.latitude.values >= lat_range[0]))
            indices_lon, indices_lat = np.where(mask_lon)[0], np.where(mask_lat)[0]
            # Apply the masks
            ds_subset = ds_subset.isel(longitude=indices_lon, latitude=indices_lat)      
        elif data_type=='HYCOM':
            mask_lon = ((ds_subset.Longitude.values <= lon_range[1])
                        & (ds_subset.Longitude.values >= lon_range[0]))
            mask_lat = ((ds_subset.Latitude.values <= lat_range[1])
                        & (ds_subset.Latitude.values >= lat_range[0]))
            indices_lon, indices_lat = np.where(mask_lon)[0], np.where(mask_lat)[0]
            # Apply the masks
            ds_subset = ds_subset.isel(Longitude=indices_lon, Latitude=indices_lat)      
        return ds_subset
    
    
    def isEmpty(self, localbox):
        '''
        Checks if the track is empty within the given region

        Parameters
        ----------
        localbox : list
            Size 4 list with longitude min and max, and latitude min and max.

        Returns
        -------
        bool
            True if the track is empty.

        '''
        lon = self.ds.longitude.values
        lon[lon < -180] += 360
        lon[lon > 180] -= 360
        self.ds.longitude.values = lon
        serie = self.ds['ssha_filtered'].values[:, 10]
        lat = self.ds['latitude'].values[:, 10]
        lon = self.ds['longitude'].values[:, 10]
        lon_range = (localbox[0], localbox[1])
        lat_range = (localbox[2], localbox[3])
        mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                (lon_range[0] < lon) & (lon < lon_range[1]))
        indices = np.where(mask)[0]
        serie = serie[indices]
        serie = serie[~np.isnan(serie)]
        if len(serie)==0:
            print('Empty track ')
            plt.close()
            return True
        return False
    
    def regularize_serie(self, serie):
        '''
        From a regular but incomplete serie (with nan points), returns a completed one with 
        linearly interpolated values at the missing points
        '''
        values = copy(serie)
        ok = ~np.isnan(values)
        xp = ok.ravel().nonzero()[0]
        fp = values[~np.isnan(values)]
        x  = np.isnan(values).ravel().nonzero()[0]
        values[np.isnan(values)] = np.interp(x, xp, fp)
        return values
    
    def get_indices(self, n=34):
        '''
        Returns the along-track indices within the localbox for a givne column n
        '''
        if not self.normalized:
            self.ds = self.normalized_ds(-180, 180)
        lat = self.ds['latitude'].values[:, n]
        lon = self.ds['longitude'].values[:, n]
        lon_range = (self.localbox[0], self.localbox[1])
        lat_range = (self.localbox[2], self.localbox[3])
        mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                (lon_range[0] < lon) & (lon < lon_range[1]))
        indices = np.where(mask)[0]
        return indices
    
    def get_lon_lat(self, n=34, indices=None):
        '''
        Returns the longitude and latitude of the pixels within the local box 
        (along-track indices being taken for the column n)
        '''
        if indices is None:
            indices = self.get_indices(n)
        lat = self.ds['latitude'].values[indices, :]
        lon = self.ds['longitude'].values[indices, :]
        return lon, lat
    
    def get_line(self, n, variable='ssha_filtered', regularize=True, indices=None):
        '''
        Get the line of values along the track for the nth column

        Parameters
        ----------
        n : TYPE
            Column.
        variable : str, optional
            Can be 'ssh', if so it is the sum of 'ssha_filtered' and 'mdt. The 
            default is 'ssha_filtered'.
        regularize : bool, optional
            Applies the regularize_serie method. The default is True.
        indices : list or array, optional
            Indices latitude-wise where to retrieve the data. If None, will be 
            calculated with the localbox. The default is None.

        Returns
        -------
        lon : array
        lat : array
        serie : array
        indices : array

        '''
        if not self.normalized:
            self.ds = self.normalized_ds(-180, 180)
        if variable=='ssh':
            serie = self.ds['ssha_filtered'].values[:, n] + self.ds['mdt'].values[:, n]
        elif variable=='velocity':
            serie = np.sqrt(self.ds['ugos_filtered'].values[:, n]**2 + self.ds['vgos_filtered'].values[:, n]**2)
        else:
            serie = self.ds[variable].values[:, n]
        lat = self.ds['latitude'].values[:, n]
        lon = self.ds['longitude'].values[:, n]
        if indices is None:
            lon_range = (self.localbox[0], self.localbox[1])
            lat_range = (self.localbox[2], self.localbox[3])
            mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                    (lon_range[0] < lon) & (lon < lon_range[1]))
            indices = np.where(mask)[0]
        serie = serie[indices]
        lat = lat[indices]
        lon = lon[indices]
        if len(np.where(np.isnan(serie))[0])==len(serie):
            return None
        if regularize:
            serie = self.regularize_serie(serie)
        return lon, lat, serie, indices
    
    def get_inner_lines(self, variable='ssha_filtered', regularize=True, indices=None):
        '''
        Get the spacisl serie from the two columns nearest to the middle gap.

        Parameters
        ----------
        variable : str, optional
            Can be 'ssh', if so it is the sum of 'ssha_filtered' and 'mdt. The 
            default is 'ssha_filtered'.
        regularize : bool, optional
            Applies the regularize_serie method. The default is True.
        indices : list or array, optional
            Indices latitude-wise where to retrieve the data. If None, will be 
            calculated with the localbox. The default is None.

        Returns
        -------
        lon : array
            Longitude from the 29th column.
        lat : array
            Latitude from the 29th column.
        serie_east : array
            Serie from the eastern inner line.
        serie_west : array
            Serie from the western inner line.
        indices : array
            Line indices from which the serie is taken.

        '''
        if not self.normalized:
            self.ds = self.normalized_ds(-180, 180)
        lat1 = self.ds['latitude'].values[0, 29]
        lat2 = self.ds['latitude'].values[0, 38]
        if lat1 < lat2:
            n_east = 38
            n_west = 29
        else:
            n_east = 29
            n_west = 38
        if variable=='ssh':
            serie_east = self.ds['ssha_filtered'].values[:, n_east] + self.ds['mdt'].values[:, n_east]
            serie_west = self.ds['ssha_filtered'].values[:, n_west] + self.ds['mdt'].values[:, n_west]
        else:
            serie_east = self.ds[variable].values[:, n_east]
            serie_west = self.ds[variable].values[:, n_west]
        
        lat = self.ds['latitude'].values[:, 29]
        lon = self.ds['longitude'].values[:, 29]
        if indices is None:
            lon_range = (self.localbox[0], self.localbox[1])
            lat_range = (self.localbox[2], self.localbox[3])
            mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                    (lon_range[0] < lon) & (lon < lon_range[1]))
            indices = np.where(mask)[0]
        serie_east = serie_east[indices]
        serie_west = serie_west[indices]
        lon = lon[indices]
        lat = lat[indices]
        if regularize:
            serie_east = self.regularize_serie(serie_east)
            serie_west = self.regularize_serie(serie_west)
        return lon, lat, serie_east, serie_west, indices
    
    def get_eastern_lines(self):
        '''
        Get the indices of the lines east of the middle gap.

        Returns
        -------
        range(...)
        '''
        
        if not self.normalized:
            self.ds = self.normalized_ds(-180, 180)
        if self.type=='Expert' or self.type=='Basic':
            lon1 = self.ds['longitude'].values[0, 29]
            lon2 = self.ds['longitude'].values[0, 38]
            if lon1 > lon2:
                return [i for i in range(38, 64)]
            else:
                return [i for i in range(29, 3, -1)]
        if self.type=='Unsmoothed':
            lon1 = self.ds['longitude'].values[0, 100]
            lon2 = self.ds['longitude'].values[0, 400]
            if lon1 > lon2:
                return [i for i in range(282, 514)]
            else:
                return [i for i in range(236, 4, -1)]
    
    def get_western_lines(self):
        '''
        Get the indices of the lines west of the middle gap.

        Returns
        -------
        range(...)'''
        if not self.normalized:
            self.ds = self.normalized_ds(-180, 180)
        if self.type=='Expert' or self.type=='Basic':
            lat1 = self.ds['longitude'].values[0, 29]
            lat2 = self.ds['longitude'].values[0, 38]
            if lat1 < lat2:
                return [i for i in range(38, 64)]
            else:
                return [i for i in range(29, 3, -1)]
        if self.type=='Unsmoothed':
            lat1 = self.ds['longitude'].values[0, 100]
            lat2 = self.ds['longitude'].values[0, 400]
            if lat1 < lat2:
                return [i for i in range(282, 514)]
            else:
                return [i for i in range(236, 4, -1)]
    
    def plot_map(self, ax_map=None, localbox_map=None, variable='ssha_filtered', vminmax = (-0.1, 0.28), 
                 coord_serie=None, color_serie=None, add_colorbar=True):
        '''
        Plots the map of the given variable.

        Parameters
        ----------
        ax_map : matplotlib.pyplot.axes, optional
            If None, creates one. The default is None.
        localbox_map : list
            Size 4 list with longitude min and max, and latitude min and max.
        variable : str, optional
            The default is 'ssha_filtered'.
        vminmax : tuple, optional
            Max and min of the colormap. The default is (-0.1, 0.28).
        coord_serie : tuple, optional
            Longitudde and Latitude line to be plotted on the map. The default 
            is None.
        color_serie : str, optional
            Color of the line. The default is None.
        add_colorbar : bool, optional
            Adds the colorbar to the plot. The default is True.

        Returns
        -------
        ax_map : matplotlib.pyplot.axes

        '''
        if ax_map is None:
            fig = plt.figure(figsize=(15, 10))
            ax_map = fig.add_subplot(projection=ccrs.PlateCarree())
            
        if localbox_map is None:
            localbox_map = self.localbox
        norm = mcolors.Normalize(vmin=vminmax[0], vmax=vminmax[1])
        ax_map.set_title(f'Cycle {self.filename[-49:-46]}, track {self.filename[-45:-42]}')
        ax_map.coastlines()
        ax_map.set_extent(localbox_map)
        gls = ax_map.gridlines(draw_labels=True)
        # Adds the color bad if indicated
        if add_colorbar:
            mesh = self.ds[variable].plot.pcolormesh(
                ax=ax_map,
                x="longitude",
                y="latitude",
                norm=norm,
                cmap="Spectral_r",
                add_colorbar=add_colorbar, 
                cbar_kwargs={"shrink": 0.4})
        else:
            mesh = self.ds[variable].plot.pcolormesh(
                ax=ax_map,
                x="longitude",
                y="latitude",
                norm=norm,
                cmap="Spectral_r",
                add_colorbar=add_colorbar)
        if coord_serie is not None:
            color = 'red'
            if color_serie is not None:
                color = color_serie
            ax_map.plot(coord_serie[0], coord_serie[1], color=color)
        return ax_map
    
    def get_hycom_ssh_line(self, lon_swot, lat_swot, GOM_file=None):
        '''
        From a given line, interpolates the values at its points from the HYCOM 
        GOM values.

        Parameters
        ----------
        lon_swot : array
            longitude of the points of the line.
        lat_swot : array
            Latitude of the points of the line.
        GOM_file : str, optional
            Path to the HYCOM file. The default is None.

        Returns
        -------
        serie_gom : array
            ssh values on the line interpolated from HYCOM.

        '''
        if GOM_file is None:
            GOM_file = self.find_GOM_file()
        ds_gom = xr.open_dataset(GOM_file)
        ds_gom = ds_gom.isel(MT=0)
        
        lat_gom = ds_gom['Latitude'].values
        lon_gom = ds_gom['Longitude'].values
        ssh_gom = np.nan_to_num(ds_gom['ssh'].values, 1)
        spline = RectBivariateSpline(lon_gom, lat_gom, np.transpose(ssh_gom), kx=1, ky=1)
        serie_gom = spline.ev(lon_swot, lat_swot)
        
        return serie_gom

    # ======================== Computations ===================================
    
    def get_f_point(self, lat):
        '''
        Gets the Coriolis coeficient for a given latitude
        '''
        return 2*7.2921*10**(-5) * np.sin(lat * np.pi/180)
    
    def get_f_array(self):
        '''
        Returns an array of the Coriolis frequencies on the SWOT grid
        '''
        lat = self.ds['latitude'].values
        f = 2*7.2921*10**(-5) * np.sin(lat * np.pi/180)
        return f                
    
    def vel_gos_from_ssh(self):
        '''
        Computes the geostrophic velocities anomalies from the filtered ssha
        '''
        lat = self.ds['latitude'].values[:, 34]
        lon = self.ds['longitude'].values[:, 34]
        lon_range = (self.localbox[0], self.localbox[1])
        lat_range = (self.localbox[2], self.localbox[3])
        mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                (lon_range[0] < lon) & (lon < lon_range[1]))
        indices = np.where(mask)[0]
        
        ssh = self.ds['ssha_filtered'].values[indices, :] + self.ds['mdt'].values[indices, :]
        f = self.get_f_array()
        f = f[indices, :]
        u_gos = np.full(ssh.shape, np.nan)
        v_gos = np.full(ssh.shape, np.nan)
        
        eastern_lines = self.get_eastern_lines()
        western_lines = self.get_western_lines()
        
        for i in eastern_lines:
            ssh[:, i] = self.regularize_serie(ssh[:, i])
        for i in western_lines:
            ssh[:, i] = self.regularize_serie(ssh[:, i])
        
        if lat[0] < lat[-1]:
            u_gos[:-1, :] = 9.81/f[:-1, :] * (ssh[1:, :] - ssh[:-1, :])/2000
        else:
            u_gos[:-1, :] = -9.81/f[:-1, :] * (ssh[1:, :] - ssh[:-1, :])/2000
        
        lon = self.ds['longitude'].values[5000, :]
        if lon[0] < lon[1]:
            v_gos[:, :-1] = -9.81/f[:, :-1] * (ssh[:, :-1] - ssh[:, 1:])/2000
        else:
            v_gos[:, :-1] = 9.81/f[:, :-1] * (ssh[:, :-1] - ssh[:, 1:])/2000
        
        lon = self.ds['longitude'].values[indices, :]
        lat = self.ds['latitude'].values[indices, :]
        vel_gos_norm = np.sqrt(u_gos**2 + v_gos**2)
        return lon, lat, u_gos, v_gos, vel_gos_norm
    
    def get_vel_geos(self, n=34, dl=2000):
        '''
        Gets the geostrophic velocity, but oriented as the pixel grid from SWOT
        (is handier for derivation)
        '''
        indices = self.get_indices(n=n)
        lon = self.ds['longitude'].values[indices, :]
        lat = self.ds['latitude'].values[indices, :]
        Rt = 6371   # Earth radius
        lonA, lonB = lon[10, 34], lon[10, 35]
        latA = lat[10, 34]
        l = (lonB - lonA) * Rt * np.cos(latA)
        cos_t = l / dl
        sin_t = np.sqrt(1 - cos_t**2)
        ugos = copy(self.ds['ugos_filtered'].values[indices, :])
        vgos = copy(self.ds['vgos_filtered'].values[indices, :])
        for i in range (self.ds['ugos_filtered'].values.shape[1]):
            s = self.ds['ugos_filtered'].values[indices, i]
        #for i, s in enumerate(self.ds['ugos_filtered'].values[indices, :]):
            if i not in self.get_eastern_lines() and i not in self.get_western_lines():
                continue
            ugos[:, i] = self.regularize_serie(s)
            vgos[:, i] = self.regularize_serie(self.ds['vgos_filtered'].values[indices, i])
        vel_given = np.stack((ugos, vgos), 
                             axis=-1)
        M = np.array([[cos_t, -sin_t], 
                      [sin_t, cos_t]])
        return vel_given @ M.T

    def compute_vorticity(self, dl=2000, normalize_f=False):
        '''
        Computes the vorticity over the given track
        '''
        vel_geo = self.get_vel_geos(dl=dl)
        u_geo, v_geo = vel_geo[:, :, 0], vel_geo[:, :, 1]
        vorticity = np.full(u_geo.shape, np.nan)
        lat = self.ds['latitude'].values[:, 34]
        lon = self.ds['longitude'].values[5000, :]
        
        sign_lon = np.abs(lon[-1] - lon[0])/(lon[-1] - lon[0])
        sign_lat = np.abs(lat[-1] - lat[0])/(lat[-1] - lat[0])
        
        dudy = sign_lat * (u_geo[1:, :-1] - u_geo[:-1, :-1]) / 2000
        dvdx = sign_lon * (v_geo[:-1, 1:] - v_geo[:-1, :-1]) / 2000
        
        vorticity[:-1, :-1] = dudy + dvdx
        if normalize_f:
            indices = self.get_indices()
            f = self.get_f_array()
            f = f[indices, :]
            vorticity = vorticity/f
        return vorticity
    
    def compute_vorticity_DUACS(self, DUACS_path='/home2/previsao_operacional/AVISO_MAPS/',
                                localbox_duacs=None, normalize_f=False):
        '''
        Computes the vorticity field for the assiciated DUACS file, over the given local_box
        '''
        # Finds the DUACS file and limits it to the localbox
        ds_duacs = xr.open_dataset(self.find_DUACS_file(DUACS_path))
        ds_duacs = self.subset_ds(ds_duacs.isel(time=0, nv=0), localbox=localbox_duacs)
        # Gets the coordinates and velocities
        lon = ds_duacs['longitude']
        lat = ds_duacs['latitude']
        ugos = ds_duacs['ugos'].values
        vgos = ds_duacs['vgos'].values
        # Gets the grid spacing to prepare for derivatives
        dy = np.zeros((vgos.shape[0]-1, vgos.shape[1]-1))
        for i in range(dy.shape[1]):
            dy[:, i] = (ds_duacs['latitude'].values[1:] - ds_duacs['latitude'].values[:-1]) * 111189
        dx = np.ones(ugos.shape)
        dx = (ds_duacs['longitude'].values[1:] - ds_duacs['longitude'].values[:-1])
        dx = np.outer(np.cos(ds_duacs['latitude'].values[:-1]*np.pi/180) * 111189, dx)
        # Derivates the velocity to then compute the vorticity 
        dudy = (ugos[1:, :-1] - ugos[:-1, :-1])/dy
        dvdx = (vgos[:-1, 1:] - vgos[:-1, :-1])/dx
        vorticity = dudy + dvdx
        if normalize_f:
            # Normalizes the vorticity with the Coriolis parameter
            f = np.mean(self.get_f_point(lat=lat.values))            
            vorticity = vorticity/f
        return lon, lat, vorticity
    
    def compute_vorticity_HYCOM(self, GOM_path='/montaque/work/anacarinelara/GOM/GOMb0.01/2023/',
                                localbox_hycom=None, normalize_f=False):
        '''
        Exactly the same as compute_vorticity_DUACS, but with HYCOM files
        '''
        ds_hycom = xr.open_dataset(self.find_GOM_file(GOM_path, variable='velocity'))
        ds_hycom = self.subset_ds(ds_hycom.isel(MT=0, Depth=0), localbox=localbox_hycom, data_type='HYCOM')
        lon = ds_hycom['Longitude']
        lat = ds_hycom['Latitude']
        ugos = ds_hycom['u'].values
        vgos = ds_hycom['v'].values
        dy = np.zeros((vgos.shape[0]-1, vgos.shape[1]-1))
        for i in range(dy.shape[1]):
            dy[:, i] = (ds_hycom['Latitude'].values[1:] - ds_hycom['Latitude'].values[:-1]) * 111189
        dx = np.ones(ugos.shape)
        dx = (ds_hycom['Longitude'].values[1:] - ds_hycom['Longitude'].values[:-1])
        dx = np.outer(np.cos(ds_hycom['Latitude'].values[:-1]*np.pi/180) * 111189, dx)
        dudy = (ugos[1:, :-1] - ugos[:-1, :-1])/dy
        dvdx = (vgos[:-1, 1:] - vgos[:-1, :-1])/dx
        vorticity = dudy + dvdx
        if normalize_f:
            f = np.mean(self.get_f_point(lat=lat.values))            
            vorticity = vorticity/f
        return lon, lat, vorticity
    
    def butter_filter(self, x, serie, cutoff=1/10000, dl=1/2000, order=5, plot_series=False,
                      plot_specter=False):
        '''
        Applies a 2 ways butterworth filter to a serie, with the option to plot 
        the specter of the serie.

        Parameters
        ----------
        x : array
            DESCRIPTION.
        serie : array
            DESCRIPTION.
        cutoff : float, optional
            Cutoff frequency for the filter. The default is 1/10000.
        dl : float, optional
            frequency spacing between the serie points. The default is 1/2000.
        order : int, optional
            order of the filter. The default is 5.
        plot_series : bool, optional
            Plots or not the serie. The default is False.
        plot_specter : bool, optional
            Plots or not the specter of the serie. The default is False.

        Returns
        -------
        serie_f : array
            filtered serie.

        '''
        serie = self.regularize_serie(serie) # Remove the NaNs with linear interpolation
        nyquist = 0.5 * dl
        normal_cutoff = cutoff / nyquist
        # Applies the filter
        sos = butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        serie_f = sosfiltfilt(sos, serie)
        if plot_series:
            # Plots the serie before and after the filter
            plt.plot(x, serie, label='Before filter')
            plt.plot(x, serie_f, label='After filter')
            plt.grid()
            plt.legend()
            plt.show()
        if plot_specter:
            # Plots the specters of the filtered and unfiltered series
            spec0 = PSD(serie, len(serie), dt=1/dl, win=0.15, smo=5, ci=95)
            fff0, specter0, _ = spec0.specs()
            spec1 = PSD(serie_f, len(serie_f), dt=1/dl, win=0.15, smo=5, ci=95)
            fff1, specter1, _ = spec1.specs()
            
            fig = plt.figure(figsize=(10, 8))
            ax_spec = fig.add_subplot()
            ax_spec.loglog(fff0, specter0, label='Before filter')
            ax_spec.loglog(fff1, specter1, linestyle='--', label='After filter')
            ax_spec.legend()
            ax_spec.grid()
            plt.show()
            
        return serie_f
        
    
    def specter_of_line(self, serie=None, i=10, indices=None, variable='ssha_filtered', 
                        dt=2000, win=0, smo=1, ci=95):
        '''
        Gets the PSD of the i-th line, with its specter calculated

        Parameters
        ----------
        serie : array, optional
            Spatial serie, is gotten with get_line if None. The default is None.
        i : int, optional
            Column to get the line. The default is 10.
        indices : list or array, optional
            Indices latitude-wise where to retrieve the data. If None, will be 
            calculated with the localbox. The default is None.
        variable : str, optional
            The default is 'ssha_filtered'.
        dt : float, optional
            PSD parameter, is the measurment step in [m]. The default is 2000.
        win : int, optional
            PSD parameter for window (0, 1 or 2). The default is 0.
        smo : int, optional
            PSD parameter for smoothing (from 1 to 999). The default is 1.
        ci : float, optional
            PSD parameter for confidence interval (1 to 99). The default is 95.

        Returns
        -------
        spec : PSD
            Specter of the line.
        indices : array

        '''
        if serie is None:
            lon, lat, serie, indices = self.get_line(n=i, variable=variable, regularize=True, indices=indices)
        spec = PSD(serie, len(serie), dt, win, smo, ci)
        spec.specs()
        return spec, indices
    
    def specter_of_line_zonal(self, serie=None, i=10, indices=None, variable='ssha_filtered', 
                        dt=2000, win=0, smo=1, ci=95):
        if variable=='velocity':
            u_gos_e = self.regularize_serie(self.ds['ugos_filtered'].values[i, self.get_eastern_lines()])
            v_gos_e = self.regularize_serie(self.ds['vgos_filtered'].values[i, self.get_eastern_lines()])
            serie_east = np.sqrt(u_gos_e**2 + v_gos_e**2)
            u_gos_w = self.regularize_serie(self.ds['ugos_filtered'].values[i, self.get_western_lines()])
            v_gos_w = self.regularize_serie(self.ds['vgos_filtered'].values[i, self.get_western_lines()])
            serie_west = np.sqrt(u_gos_w**2 + v_gos_w**2)
        else:
            serie_east = self.regularize_serie(self.ds[variable].values[i, self.get_eastern_lines()])
            serie_west = self.regularize_serie(self.ds[variable].values[i, self.get_western_lines()])
        spec_east = PSD(serie_east, len(serie_east), dt, win, smo, ci)
        spec_west = PSD(serie_west, len(serie_west), dt, win, smo, ci)
        spec_east.specs()
        spec_west.specs()
        fff = spec_east.fff
        # print(spec_east.specs())
        hepya = (spec_east.hepya + spec_west.hepya)/2
        return fff, hepya
    
    def mean_specter(self, variable='ssha_filtered', dt=2000, win=0, smo=1, ci=95):
        '''
        Calculates the mean of the specters from each column of the track.

        Parameters
        ----------
        variable : str, optional
            The default is 'ssha_filtered'.
        dt : float, optional
            PSD parameter, is the measurment step in [m]. The default is 2000.
        win : int, optional
            PSD parameter for window (0, 1 or 2). The default is 0.
        smo : int, optional
            PSD parameter for smoothing (from 1 to 999). The default is 1.
        ci : float, optional
            PSD parameter for confidence interval (1 to 99). The default is 95.

        Returns
        -------
        mean : array
            Mean of the specters.
        specters_list : array
            Array of all the specters from all the lines of the track.
        fff : array
            Wavenumbers.

        '''
        specters_list = []
        indices = None
        for i in range(4, 64):
            if 30 <= i < 38:
                continue
            if indices is None:
                spec, indices = self.specter_of_line(i=i, variable=variable, 
                                                     dt=dt, win=win, smo=smo, ci=ci)
            else:
                spec, _ = self.specter_of_line(i=i, variable=variable, indices=indices, 
                                                     dt=dt, win=win, smo=smo, ci=ci)
            specters_list.append(spec.hepya)
        specters_list = np.array(specters_list)
        return np.mean(specters_list, axis=0), specters_list, spec.fff
    
    def mean_specter_zonal(self, variable='ssha_filtered', dt=2000, win=0, smo=1, ci=95):
        indices = self.get_indices(n=34)
        specters = [0]
        fff, specters[0] = self.specter_of_line_zonal(i=indices[0], variable='ssha_filtered', dt=dt, win=win, smo=smo, ci=ci)
        for i in indices[1:]:
            hepya = self.specter_of_line_zonal(i=i, variable='ssha_filtered', dt=dt, win=win, smo=smo, ci=ci)[1]
            specters.append(hepya)
        specters = np.array(specters)
        return np.mean(specters, axis=0), specters, fff
    
    def auto_correlation(self, lag, variable='ssha_filtered'):
        indices = self.get_indices(n=34)
        coeffs = []
        for i in self.get_eastern_lines():
            serie = pd.Series(self.get_line(i, variable=variable, indices=indices)[2])
            coeffs.append(serie.autocorr(lag=lag))
        for i in self.get_western_lines():
            serie = pd.Series(self.get_line(i, variable=variable, indices=indices)[2])
            coeffs.append(serie.autocorr(lag=lag))
        coeffs_mean = np.mean(coeffs)
        return coeffs_mean
    

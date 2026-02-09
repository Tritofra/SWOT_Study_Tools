#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 13:27:16 2025

@author: tristan
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import chi2
import scipy.signal


class PSD:
    '''
    Serie manipulation class, with the main idea of finding the power spectral 
    density through FFT. Some classes facilitate its use with spacial serie 
    from AVISO or SWOT files.
    '''
    def __init__(self, xxx, ppp, dt, win, smo, ci):
        '''
        Parameters
        ----------
        xxx : np.ndarray or None
            Serie. Can be spacial or temporal, but needs to be regular
        ppp : integer
            number of points of the serie for analysis.
        dt : integer
            sampling interval .
        win : integer
            type o spectral window
            0 = no window
            1 = Hanning
            2 = cossine tappered   
        smo : integer
            smooth spectrum.
            1 = no smoothing                                        
           >1 = # points for running average (odd)                  
          999 = variable length ruuning average     
        ci : integer
            confidence interval level.

        '''
        self.xxx = xxx
        self.ppp = ppp
        self.dt = dt
        self.win = win
        self.smo = smo
        self.ci = ci
        self.fff = None
        self.hepya = None
        self.conflim = None
        
    def _normalized_ds(self, ds, lon_min, lon_max):
        lon = ds.longitude.values
        lon[lon < lon_min] += 360
        lon[lon > lon_max] -= 360
        ds.longitude.values = lon
        return ds
    
    def regularize_serie(self):
        '''
        From a regular but incomplete serie, returns a completed one with 
        linearly interpolated values at the missing points
        '''
        values = self.xxx
        ok = ~np.isnan(values)
        xp = ok.ravel().nonzero()[0]
        fp = values[~np.isnan(values)]
        x  = np.isnan(values).ravel().nonzero()[0]
        values[np.isnan(values)] = np.interp(x, xp, fp)
        self.xxx = values
        return self.xxx
    
    def detrend(self):
        '''
        Detrends xxx
        '''
        self.xxx = scipy.signal.detrend(self.xxx)
        return self.xxx

    def set_xxx_from_SWOT(self, filename, variable, col, localbox=None, indices=None):
        '''
        Sets the spatial serie from a SWOT file. Sets up xxx as the serie.

        Parameters
        ----------
        filename : str
            
        variable : str
            
        col : int
            Column of the SWOT file to look at
        localbox : list, optional
            Longitude and latitude range (if None, the whole file is taken). 
            The default is None.
        indices : TYPE, optional
            DESCRIPTION. The default is None.

        Returns
        -------
        lon : TYPE
            DESCRIPTION.
        lat : TYPE
            DESCRIPTION.
        serie : TYPE
            DESCRIPTION.
        indices: array
            Indices from the SWOT column where the serie was used.

        '''
        assert (localbox is not None) or (indices is not None)
        
        ds = xr.open_dataset(filename)
        lon = ds.longitude.values
        lon[lon < -180] += 360
        lon[lon > 180] -= 360
        ds.longitude.values = lon
        
        serie = ds[variable].values[:, col]
        lat = ds['latitude'].values[:, col]
        lon = ds['longitude'].values[:, col]
        
        if indices is None:
            lon_range = (localbox[0], localbox[1])
            lat_range = (localbox[2], localbox[3])
            mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                    (lon_range[0] < lon) & (lon < lon_range[1]))
            indices = np.where(mask)[0]
        
        lat = lat[indices]
        lon = lon[indices]
        serie = serie[indices]
        self.xxx = serie
        self.ppp = len(self.xxx)
        return lon, lat, serie, indices
    
    def set_xxx_from_AVISO(self, filename, variable, localbox, correction=False, indices=None):
        '''
        Sets the spatial serie from an AVISO file. Sets up xxx as the serie.

        Parameters
        ----------
        filename : str
        
        variable : str
        
        localbox : list
            longitude and latitude range.
        correction : bool, optional
            Fills the Nan values from the serie. The default is False.

        Returns
        -------
        lon : array
            Longitude
        lat : array
            Latitude
        values : array
            Spacial serie.
        indices: array
            Indices in the SWON file where the serie was used.

        '''
        
        if variable=='ssha_filtered':
            variable = 'sla_filtered'
        ds = xr.open_dataset(filename)
        lon = ds.longitude.values
        lon[lon < -180] += 360
        lon[lon > 180] -= 360
        ds.longitude.values = lon
        
        lat = ds['latitude'].values
        lon = ds['longitude'].values
        if indices is None:
            lon_range = (localbox[0], localbox[1])
            lat_range = (localbox[2], localbox[3])
            mask = ((lat_range[0] < lat) & (lat < lat_range[1]) & 
                    (lon_range[0] < lon) & (lon < lon_range[1]))
            indices = np.where(mask)[0]
            
        lat = lat[indices]
        lon = lon[indices]
        serie = ds[variable].values[indices]
        self.xxx = serie
        self.ppp = len(self.xxx)
        if self.ppp == 0:
            return lon, lat, serie, indices
        if correction:
            serie = self.regularize_serie()
        return lon, lat, serie, indices
    
    def plot_window(self, win):
        '''
        Plots the shape of the window applied to the serie for the given parameter
        win :   0 No window
          0<win<1 Cosine window
                1 Hanning window
                2 Cosinw hardocre window
              
        '''
        winsize=10000
        if win == 0:
            # No window
            hwin = np.ones(winsize)
            title = 'No window'
        elif win == 1:
            # Hanning window
            hwin = np.hanning(winsize)
            title = 'Hanning window'
        elif win == 2:
            # cossine tapered   
            title = 'Cosine window'
            pi_val = np.pi
            wid = 0.1
            hwin = np.zeros(winsize)
            for i in range(winsize):
                if i <= wid * winsize:
                    hwin[i] = 0.5 * (1 - np.cos(5 * pi_val * i / winsize))
                elif i >= (winsize - wid * winsize + 1):
                    hwin[i] = 0.5 * (1 + np.cos(5 * pi_val * (i - 1) / winsize))
                else:
                    hwin[i] = 1
        else:
            # cossine but without the 5 wtf?
            title = 'Cosine window'
            wid = win
            pi_val = np.pi
            j = int(wid*winsize)
            k = int(winsize - wid * winsize + 1)
            hwin = np.zeros(winsize)
            for i in range(winsize):
                if i <= wid * winsize:
                    hwin[i] = 0.5 * (1 - np.cos(i*pi_val/(j)))
                elif i >= (winsize - wid * winsize + 1):
                    hwin[i] = 0.5 * (1 + np.cos((i-k)*pi_val/(j)))
                else:
                    hwin[i] = 1
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot()
        ax.plot(hwin)
        ax.grid()
        ax.set_title(title)
        ax.set_xlabel('Number of points')
        ax.set_ylabel('Intesity of the window')
        plt.show()
    
    def specs(self):
        """
        Gives the energy spectrum of a serie using fft, with the possibility to apply filter and window

        Returns
        -------
        fff : array
            cicles per dt unit .
        hepya : array
            Energy specter. 
            (xxx unit)**2 / (cicles per dt unit)  
        conflim : array
            chi  = upper confidence limit
            clo  = lower confidence limit
            chi1 = upper confidence interval
            clo1 = lower confidence interval
            med  = (chi1+clo1)/2
        """
        xxx, ppp, dt, win, smo, ci = self.xxx, self.ppp, self.dt, self.win, self.smo, self.ci
        hxxx = np.zeros(ppp)
        chi = []
        clo = []
        chi1= []
        clo1= []
        med = []

        # Create spectral window
        len_xxx = len(xxx)
        winsize = min(ppp, len_xxx)

        if win == 0:
            # No window
            hwin = np.ones(winsize)
        elif win == 1:
            # Hanning window
            hwin = np.hanning(winsize)
        elif win == 2:
            # cossine tapered    
            pi_val = np.pi
            wid = 0.1
            hwin = np.zeros(winsize)
            for i in range(winsize):
                if i <= wid * winsize:
                    hwin[i] = 0.5 * (1 - np.cos(5 * pi_val * i / winsize))
                elif i >= (winsize - wid * winsize + 1):
                    hwin[i] = 0.5 * (1 + np.cos(5 * pi_val * (i - 1) / winsize))
                else:
                    hwin[i] = 1
        else:
            # cossine but without the 5 wtf?
            wid = win
            pi_val = np.pi
            j = int(wid*winsize)
            k = int(winsize - wid * winsize + 1)
            hwin = np.zeros(winsize)
            for i in range(winsize):
                if i <= wid * winsize:
                    hwin[i] = 0.5 * (1 - np.cos(i*pi_val/(j)))
                elif i >= (winsize - wid * winsize + 1):
                    hwin[i] = 0.5 * (1 + np.cos((i-k)*pi_val/(j)))
                else:
                    hwin[i] = 1


        ########### CALCULATE SPECTRUM USING FFT ###########
        # Remove mean
        xxx = xxx - np.nanmean(xxx)

        # Apply window smoothing
        hxxx[:winsize] = hwin[:winsize].flatten() * xxx[:winsize].flatten()

        # Get number of harmonics
        nhar = (ppp + 1) // 2 if ppp % 2 != 0 else ppp // 2 + 1

        # Calculate Spectrum
        # Discrete Fourier Transform
        hyyy = np.fft.fft(hxxx)
        # Power Spectral Density
        hepy0 = np.abs(hyyy) ** 2 / len(hyyy) * dt

        hepy = hepy0[:nhar]
        hepy[1:nhar] = 2 * hepy[1:nhar]

        # Window correction
        if win == 1:
            hepy[1:nhar] = 2.6 * hepy[1:nhar]
        elif win == 2 or (0<win<1):
            hepy[1:nhar] = 1.14 * hepy[1:nhar]

        ########### SMOOTH SPECTRUM ###########
        # No smoothing
        if smo == 1:
            hepya = hepy
        # Variable smoothing weights
        elif smo == 999:
            # Variable smoothing weights
            smo1, int_val, inc = 5, 50, 5
            smo1a, ind, int1 = smo1, smo1, int_val
            
            i = smo1
            hepya=[]
            while i < nhar - smo1:
                aux1 = np.sum(hepy[i - smo1:i + smo1] * np.hamming(2 * smo1))
                aux2 = np.sum(np.hamming(2 * smo1 + 1))
                hepya.append(aux1 / aux2)
                flag = 0
                if i >= int1:
                    smo1 = smo1 + inc
                    int1 = int1 + int_val
                    flag = 1
                i = i + 1
            hepya=np.array(hepya)

            if flag == 1:
                smo1 = smo1 - inc
        # Constant smoothing weights
        else:
            hepya=[]
            smo1 = (smo-1)/2
            for i in range(nhar-smo):
                hepya.append(np.sum(hepy[i:i+smo] * np.hamming(smo)) / np.sum(np.hamming(smo)))
            hepya=np.array(hepya)

        ########### CALCULATE CONFIDENCE INTERVAL ###########
        # Get time window factor for degrees of freedom
        if win == 0:
            wtfac = 1
        elif win == 1:
            wtfac = 1
        elif win == 2:
            # wid = 0.1
            wtfac = 1 - 2 * wid
        else:
            wid = win
            wtfac = 1 - 2*wid

        # Width correction factor for Hamming frequency smoothing
        wffac = 0.63
        alpha = 1 - ci / 100

        if smo == 999:
            x1, x2, aux = 0, int_val - 1, smo1a
            while x1 < len(hepya):
                df = round(2 * (2 * aux + 1) * wtfac * wffac)
                chi[x1:x2+1] = df * hepya[x1:x2+1] / chi2.ppf(alpha / 2, df)
                clo[x1:x2+1] = df * hepya[x1:x2+1] / chi2.ppf(1 - alpha / 2, df)
                med[x1:x2+1] = np.arange(x1, x2+1) / (x2 - x1 + 1)
                x1 = x2 + 1
                x2 = x2 + int_val
                aux = aux + inc
                if x2 >= len(hepya):
                    x2 = len(hepya) - 1
            chi = np.array(chi)
            clo = np.array(clo)
            chi1 = np.array(chi1)
            chi1 = chi/hepya
            clo1 = clo/hepya
            med = np.array(med)
        else:
            df = round(2 * smo * wtfac * wffac)
            chi = df * hepya / chi2.ppf(alpha / 2, df)
            clo = df * hepya / chi2.ppf(1 - alpha / 2, df)
            chi1 = chi / hepya
            clo1 = clo / hepya
            med = np.arange(len(hepya)) / len(hepya)
        med = (chi1+clo1)/2
        confliml = [chi, clo, chi1, clo1]  # Plus med, I took it out because of shape problems with aviso files
        conflim = np.array(confliml)


        ########### CALCULATE FREQUENCY/WAVE NUMBER AXIS ###########
        # Frequency array
        lll = len(hepya)
        fn = 1/(2*dt)
        if smo==1:
            fff = fn * np.arange(lll)/(ppp/2)
        elif smo==999:
            fff = fn * np.arange(smo1a-1, lll+smo1a-1) / (ppp / 2)
        else:
            fff = fn * np.arange(smo1-1, lll+smo1-1) / (ppp / 2)

        # hepya = hepya.reshape(-1, 1)
        # fff = fff.reshape(-1, 1)
        
        self.fff = fff
        self.hepya = hepya
        self.conflim = conflim
        
        return fff, hepya, conflim
    
    def plot_specter(self, ax, label, alpha=1, confidence_interval=True, title=None, 
                     color='blue', linewidth=1, image_path=None, close=True):
        '''
        Plots the specter.

        Parameters
        ----------
        ax : matplotlib ax
            if None, creates one
        label : str
        
        alpha : float, optional
            The default is 1.
        confidence_interval : bool, optional
            DESCRIPTION. The default is True.
        title : str
            The default is None.
        color : str
            The default is 'blue'.
        linewidth : float
            The default is 1.
        image_path : str
            The default is None.
        close : bool, optional
            plt.close(), might be useful for avoiding figure accumulation. 
            The default is True.

        Returns
        -------
        ax
        '''
        if ax is None:
            fig=plt.figure(figsize=(20,10))
            ax = fig.add_subplot(111)
            ax.set_ylabel(r'Spectral density [$m^2/m$]')
            ax.set_xlabel(r'Wavenumber [$m^{-1}$]')
        ax.loglog(self.fff, self.hepya, label=label, linewidth=linewidth, alpha=alpha, color=color)
        if confidence_interval:
            ax.fill_between(self.fff, self.conflim[1], self.conflim[0], alpha=0.2, color=color)
        if title is not None:
            ax.set_title(title)
        if image_path is not None:
            plt.savefig(image_path)
        if close:
            plt.close()
        return ax


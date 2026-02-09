#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 12:30:36 2025

@author: Tristan Bagnis
"""


# ###################################################################################
# ##
# ##    This code is a personal rewrite of an orgiginal by:
# ##
# ##      Elisa Carli, Lia Siegelman, Patrice KLEIN, April 2025
# ##
# ##
# ###################################################################################


from scipy.interpolate import RegularGridInterpolator
import xarray as xr
from copy import copy
from scipy.ndimage import gaussian_filter
import numpy as np
from SWOT_utilities import SwotUtilities


class SshFieldComputations:
    def __init__(self, z, study=None, side='east', lon=None, lat=None, ssh=None, d_lon=2000, d_lat=2000, c=1.2,
                 N02=3.72e-6, f0=1.e-4, rho0=1028):
        self.ssh = ssh
        self.lon = lon
        self.lat = lat

        def rem_nan(arr):
            '''Removes the Nan values of a 2D array in both axis (horizontal first)'''
            for i in range(arr.shape[0]):
                serie = arr[i, :]
                values = copy(serie)
                ok = ~np.isnan(values)
                xp = ok.ravel().nonzero()[0]
                fp = values[~np.isnan(values)]
                x = np.isnan(values).ravel().nonzero()[0]
                values[np.isnan(values)] = np.interp(x, xp, fp)
                arr[i, :] = values
            for i in range(arr.shape[1]):
                serie = arr[:, i]
                values = copy(serie)
                ok = ~np.isnan(values)
                xp = ok.ravel().nonzero()[0]
                fp = values[~np.isnan(values)]
                x = np.isnan(values).ravel().nonzero()[0]
                values[np.isnan(values)] = np.interp(x, xp, fp)
                arr[:, i] = values
            return arr

        self.study = study
        if study is not None:
            ds = study.ds
            indices = study.get_indices()
            self.ssh = ds['ssha_filtered'].values[indices, :] + ds['mdt'].values[indices, :]
            mask = ~np.isnan(self.ssh)
            rows = np.where(mask.any(axis=1))[0]
            cols = np.where(mask.any(axis=0))[0]
            self.ssh = self.ssh[rows.min():rows.max()+1,
                                cols.min():cols.max()+1]
            if study.type == 'Expert':
                self.ssh[:, 29:32] = np.nan
            self.ssh = rem_nan(self.ssh)

            self.lon = ds['longitude'].values[indices, :]
            self.lon = self.lon[rows.min():rows.max()+1,
                                cols.min():cols.max()+1]
            self.lat = ds['latitude'].values[indices, :]
            self.lat = self.lat[rows.min():rows.max()+1,
                                cols.min():cols.max()+1]

        self.d_lon = d_lon
        self.d_lat = d_lat
        self.z = z
        self.c = c
        self.N02 = N02
        self.f0 = f0
        self.rho0 = rho0

    def rem_nan(self, arr):
        '''Removes the Nan values of a 2D array in both axis (horizontal first)'''
        for i in range(arr.shape[0]):
            serie = arr[i, :]
            values = copy(serie)
            ok = ~np.isnan(values)
            xp = ok.ravel().nonzero()[0]
            fp = values[~np.isnan(values)]
            x = np.isnan(values).ravel().nonzero()[0]
            values[np.isnan(values)] = np.interp(x, xp, fp)
            arr[i, :] = values
        for i in range(arr.shape[1]):
            serie = arr[:, i]
            values = copy(serie)
            ok = ~np.isnan(values)
            xp = ok.ravel().nonzero()[0]
            fp = values[~np.isnan(values)]
            x = np.isnan(values).ravel().nonzero()[0]
            values[np.isnan(values)] = np.interp(x, xp, fp)
            arr[:, i] = values
        return arr

    def compute_N02_argo(self, argo_file, depth_level=5):
        # A corriger, doit rendre une moyenne des points de calculs
        localbox = self.study.localbox
        lon_range = (localbox[0], localbox[1])
        lat_range = (localbox[2], localbox[3])

        ds = xr.open_dataset(argo_file)
        lat = ds['LONGITUDE'].values
        lon = ds['LATITUDE'].values

        mask = ((lat_range[0] < lat) & (lat < lat_range[1]) &
                (lon_range[0] < lon) & (lon < lon_range[1]))
        indices = np.where(mask)[0]

        def rho_func(T, S):
            T0 = 10
            S0 = 35
            alpha = 1.7e-4
            beta = 7.6e-4
            return self.rho0 * (1 - alpha*(T-T0) + beta*(S - S0))

        def z(p, P0=1.013e5):
            g = 9.81
            self.rho0 = 1028
            return (P0 - p)/(self.rho0 * g)

        p = ds['PRES_ADJUSTED'].values[indices] * 10**4
        T = ds['TEMP_ADJUSTED'].values[indices]
        S = ds['PSAL_ADJUSTED'].values[indices]
        rho = rho_func(T, S)

        g = 9.81
        self.N02 = g * g * (rho[depth_level] - rho[0]) / \
            (p[depth_level] - p[0])
        return self.N02

    def get_indices_WOA(self, WOA_file):
        '''
        Given the WOA file, gets the grade points matching with the SWOT study
        localbox
        '''
        ds = xr.open_dataset(WOA_file, decode_times=False)

        # Find the points in the zone of interest
        localbox = self.study.localbox
        lon_range = (localbox[0], localbox[1])
        lat_range = (localbox[2], localbox[3])
        lon = ds['lon'].values
        lat = ds['lat'].values
        # Find the indices of latitude and longitude
        mask = ((lat_range[0] < lat) & (lat < lat_range[1]))
        indices_lat = np.where(mask)[0]
        mask = ((lon_range[0] < lon) & (lon < lon_range[1]))
        indices_lon = np.where(mask)[0]
        return indices_lon, indices_lat

    def compute_N02_WOA(self, salinity_WOA_file, temperature_WOA_file,
                        indices_lon=None, indices_lat=None):
        '''
        Computes the N02 constant given WOA files
            salinity_WOA_file    : Name of the salinity file
            temperature_WOA_file : Name of the teçperature file
            lvl                  : depth level on which to compute the density vertical derivative
        '''
        sal_ds = xr.open_dataset(salinity_WOA_file, decode_times=False)
        t_ds = xr.open_dataset(temperature_WOA_file, decode_times=False)

        # Find the points in the zone of interest
        if indices_lon is None or indices_lat is None:
            indices_lon, indices_lat = self.get_indices_WOA(salinity_WOA_file)

        # Extract the salinity and temperature at the given points  [time, depth, lat, lon]
        S = sal_ds['s_an'].values[0, :, indices_lat[0]:indices_lat[-1], indices_lon[0]:indices_lon[-1]]
        T = t_ds['t_an'].values[0, :, indices_lat[0]:indices_lat[-1], indices_lon[0]:indices_lon[-1]]
        z = -t_ds['depth'].values

        # Densidade, linear state equation
        g = 9.81
        T0 = 10     # ºC
        S0 = 35     # psu
        alpha = 1.7e-4
        beta = 7.6e-4
        rho = self.rho0 * (1 - alpha*(T - T0) + beta*(S - S0))

        N02_field = -(g/self.rho0) * (rho[1:, :, :] - rho[:-1, :, :])
        for i in range(rho.shape[0]-1):
            N02_field[i, :, :] /= (z[i+1] - z[i])
        N02 = np.nanmean(N02_field, axis=(1, 2))
        return N02, rho

    def compute_c_WOA(self, salinity_WOA_file, temperature_WOA_file, N0,
                      indices_lon=None, indices_lat=None):
        '''
        Compute the value of c over the region of interest. Interpolates the buoyancy
        values on the SWOT coordinates.
            salinity_WOA_file    : Name of the salinity file
            temperature_WOA_file : Name of the teçperature file
        '''
        sal_ds = xr.open_dataset(salinity_WOA_file, decode_times=False)
        t_ds = xr.open_dataset(temperature_WOA_file, decode_times=False)

        # Find the points in the zone of interest
        if indices_lon is None or indices_lat is None:
            indices_lon, indices_lat = self.get_indices_WOA(salinity_WOA_file)

        # Extract the salinity and temperature at the given points  [time, depth, lat, lon]
        S = sal_ds['s_an'].values[0, 0, indices_lat[0]:indices_lat[-1], indices_lon[0]:indices_lon[-1]]
        T = t_ds['t_an'].values[0, 0, indices_lat[0]:indices_lat[-1], indices_lon[0]:indices_lon[-1]]

        # Density, linear state equation
        g = 9.81
        T0 = 10     # ºC
        S0 = 35     # psu
        alpha = 1.7e-4
        beta = 7.6e-4
        # /!\ Not multiplying by rho0 because it disappears computing b
        rho = 1 - alpha*(T - T0) + beta*(S - S0)
        b = -g * (rho - 1)

        # Calculating the Fourier transform of the bouyancy
        b = self.rem_nan(b)
        b = self.preprocess_ssh(field=b)
        L, M = b.shape
        # d=100000 for the latitude in the Gulf of Mexico
        kx_b = np.fft.fftfreq(L, d=100000) * 2*np.pi
        ky_b = np.fft.fftfreq(M, d=111000) * 2*np.pi
        #kx_b, ky_b, _, _, _ = self.get_wavelenghts(L, M, dx=100000, dy=111000)
        b_t = np.fft.fft2(b)

        # Calculating the Fourier transform of the mdt
        eta = self.study.ds['mdt'].values 
        indices = self.study.get_indices()
        # Taking out the border values because they are usually NaN
        eta = eta[indices, 5:-5]
        eta = self.rem_nan(eta)
        L, M = eta.shape
        # d=2000 might change for unsmothed SWOT data
        kx_e = np.fft.fftfreq(L, d=2000) * 2*np.pi
        ky_e = np.fft.fftfreq(M, d=2000) * 2*np.pi
        #kx_e, ky_e, _, _, _ = self.get_wavelenghts(L, M, dx=2000, dy=2000)
        eta_t = np.fft.fft2(eta)
        
        c = []
        # Iterate on the frequencies of transformed b
        for i, kx in enumerate(kx_b):
            for j, ky in enumerate(ky_b):
                k = np.sqrt(kx**2 + ky**2)
                b_ij = b_t[i, j]

                # Looking for the closest frequency from the transform of mdt
                i_e = np.argmin(np.abs(kx_e - kx))
                # Could have done linear interpolation, but did not have the time, sowwy :'(
                j_e = np.argmin(np.abs(ky_e - ky))
                eta_ij = eta_t[i_e, j_e]
                if b_ij == 0j:   # I wouldn't wanna try to divide by zero
                    continue
                c.append((g*N0*k/self.f0) * eta_ij/b_ij)
        c = np.array(c)
        
        # Take out extreme values
        c_mean = np.mean(c)
        c_std = np.std(c)
        res = []
        for c_e in c:
            if not c_mean - 2*c_std < c_e < c_mean + 2*c_std:
                continue
            if np.absolute(c_e) > 10**5:
                continue
            res.append(c_e)
        res = np.absolute(np.mean(res))
        return res, c_mean

    def mirror(self, field=None):
        '''
        Mimics a symetrical boundary condition by mirroring the field
        '''
        if field is None:
            field = copy(self.ssh)
        ssh_mirror = np.hstack((field, np.fliplr(field)))
        ssh_mirror = np.vstack((np.flipud(ssh_mirror), ssh_mirror))
        return ssh_mirror

    def detrend(self, field=None):
        '''
        Removes the trend from a 2D field in the 'vertical' axis
        '''
        if field is None:
            field = copy(self.ssh)
        M, L = field.shape
        delta = np.mean(field[-2, :]) - np.mean(field[1, :])
        a = np.cos(np.pi*np.arange(M)/(M-1))
        a = a[:, None]
        b = np.ones(L)
        b = b[:, None].T
        y = field - 0.5 * (1 - np.dot(a, b)) * delta
        return y

    def lowpass_2d_fft(self, field, dx=2000, dy=2000, cutoff=20000, width=2000):
        """
        field     : 2D numpy array
        dx        : grid spacing in m
        dy        : grid spacing in m
        cutoff    : cutoff wavelength in m
        """

        ny, nx = field.shape

        # Wavenumbers (cycles per km)
        kx = np.fft.fftfreq(nx, d=dx)
        ky = np.fft.fftfreq(ny, d=dy)
        KX, KY = np.meshgrid(kx, ky)
        K = np.sqrt(KX**2 + KY**2)

        fc = 1.0 / cutoff   # cutoff frequency
        fw = 1.0 / width

        # Sharp low-pass (can be replaced with smooth taper)
        mask = 0.5 * (1 - np.tanh((K - fc) / fw))

        F = np.fft.fft2(field)
        F_filtered = F * mask

        return np.real(np.fft.ifft2(F_filtered))

    def gaussian_filter_func(self, feild, dx=2000, cutoff=20000):
        sigma = cutoff / 2.355          # convert cutoff to std dev
        sigma_grid = sigma / dx      # km → grid points
        return gaussian_filter(feild, sigma=sigma_grid)

    def preprocess_ssh(self, field=None, filtering=None, cutoff=20000, width=5000):
        '''
        Mirrors the field to avoid symetry interferences in the spectrum, and 
        detrends it twice.
        '''
        if field is None:
            field = copy(self.ssh)
        ssh_pre = field

        # Detrend 2 times the field
        ssh_pre = self.detrend(ssh_pre)
        ssh_pre = ssh_pre - np.mean(ssh_pre)
        ssh_pre = self.detrend(ssh_pre)
        # Mirror the field for limit interferences on the fft
        ssh_pre = self.mirror(ssh_pre)

        if filtering == 'fft':
            ssh_pre = self.lowpass_2d_fft(ssh_pre, dx=self.d_lon, dy=self.d_lat,
                                          cutoff=cutoff, width=width)
        elif filtering in ['gaussian', 'Gaussian']:
            ssh_pre = self.gaussian_filter_func(
                ssh_pre, dx=self.d_lat, cutoff=cutoff)

        return ssh_pre

    def get_wavelenghts(self, L, M, dx=None, dy=None):
        '''
        Gets the wavelengths from a given size sample and resolution

        Parameters
        ----------
        L, M : ints, 
            lengths of the sampe
        dx, dy : floats,
            x and y resolutions

        Returns
        -------
        kx, ky : arrays
            Wavelenghts in x and y.
        kkx, kky : arrays
            Same but from np.meshgrid(kx, ky)
        kk : 2D array
            Norm of the wave vector.

        '''
        if dx is None:
            dx = self.d_lon
        if dy is None:
            dy = self.d_lat
        Lx = L*dx
        Ly = M*dy
        coefx = Lx / (2*np.pi)
        coefy = Ly / (2*np.pi)

        kx = np.hstack((np.arange(L/2), 0, np.arange(-L/2+1, 0)))/coefx
        ky = np.hstack((np.arange(M/2), 0, np.arange(-M/2+1, 0)))/coefy

        kkx, kky = np.meshgrid(kx, ky)
        kk = np.sqrt(kkx**2 + kky**2)

        return kx, ky, kkx, kky, kk

    def compute_w(self, filtering=None, cutoff=20000):
        '''
        Computes the vertical velocities, according the the code from Carli et al.
        (see v2 for revised version)

        Parameters
        ----------
        filtering : str, optional
            Type of filter to be applied. The default is None.
        cutoff : float, optional
            Cutoff period of the filter in meters. The default is 20000.

        Returns
        -------
        w_sqg_matr : 3D Array
            Vertical velocity [z, longitude, latitude].

        '''
        # Mirror and detrend the ssh field
        ssh_pre = self.preprocess_ssh(filtering=filtering, cutoff=cutoff)
        M, L = ssh_pre.shape
        g = 9.81
        c0 = g / self.f0
        c1 = np.sqrt(self.N02) / np.abs(self.f0)
        c3 = g / self.N02 / self.rho0    # v1
        # c3 = -self.c**2 / self.N02    # v2
        # Get the wavelenghts
        kx, ky, kkx, kky, kk = self.get_wavelenghts(L, M)
        # Multiply z by the right constants to use in exponential
        z_for_exp = c1 * np.array(self.z)
        N = len(z_for_exp)

        # Surface Jacobian transform J(PSIs, bs) ------------------------------
        # Computes the specter of the derivatives of the stream function (which
        # gives the velocity) and of the buoyancy (that is kept with rho for now)
        spec_u_ssh = -1j*c0 * kky * np.fft.fft2(ssh_pre)
        spec_v_ssh = 1j*c0 * kkx * np.fft.fft2(ssh_pre)
        spec_rho_ssh = -(kk * np.fft.fft2(ssh_pre)) * self.rho0

        # Inverse fft to get back to the values
        u_ssh = np.fft.ifft2(spec_u_ssh).real
        v_ssh = np.fft.ifft2(spec_v_ssh).real
        rho_ssh = np.fft.ifft2(spec_rho_ssh).real

        # Multiplicates then FFT to get the specter o the jacobian
        jac1s = u_ssh*rho_ssh
        jac2s = v_ssh*rho_ssh

        spec_jac1 = 1j*kkx * np.fft.fft2(jac1s)
        spec_jac2 = 1j*kky * np.fft.fft2(jac2s)
        spec_jacs = spec_jac1 + spec_jac2

        # Compute w for all depth levels --------------------------------------
        for i, zi in enumerate(z_for_exp):
            if i == 0:
                w_sqg_matr = np.zeros(
                    [len(np.arange(0, N)), int(M/2-6), int(L/2-6)])

            func_exp = np.zeros((M, L))
            func_exp = np.exp(kk * zi)

            # Computes the Jacobians J(PSI, b)
            # Computes the derivatives of stream function (velocity) and buoyancy
            v_z = np.fft.ifft2(spec_v_ssh * func_exp).real
            u_z = np.fft.ifft2(spec_u_ssh * func_exp).real
            rho_z = np.fft.ifft2(spec_rho_ssh * func_exp).real

            # Multiplicates then FFT to get the specter of the Jacobian
            jac1z = u_z * rho_z
            jac2z = v_z * rho_z
            spec_jac1 = 1j * kkx*np.fft.fft2(jac1z)
            spec_jac2 = 1j * kky*np.fft.fft2(jac2z)
            spec_jacz = spec_jac1 + spec_jac2
            jacz = np.fft.ifft2(spec_jacz).real     # J(PSI, b)

            spec_jacsz = spec_jacs*func_exp
            jacs = np.fft.ifft2(spec_jacsz).real    # J(PSIs, bs) * exp(c1*k*z)

            w_sqg = -jacs + jacz
            w_sqg = c3 * self.c * w_sqg   # v1
            # w_sqg = c3 * w_sqg    # v2
            w_sqg = 86400 * \
                np.flipud(w_sqg[3:int(np.ceil((M/2)-3)),
                          3:int(np.ceil((L/2)-3))])
            w_sqg_matr[i, :, :] = w_sqg

        return w_sqg_matr
    
    def compute_w_v2(self, filtering=None, cutoff=20000):
        '''
        Same as compute_w but with some corrections
        '''
        # Mirror and detrend the ssh field
        ssh_pre = self.preprocess_ssh(filtering=filtering, cutoff=cutoff)
        M, L = ssh_pre.shape
        g = 9.81
        c0 = g / self.f0
        c1 = np.sqrt(self.N02) / np.abs(self.f0)
        c2 = np.sqrt(self.N02) / self.c
        c3 = -self.c**2 / self.N02
        # Get the wavelenghts
        kx, ky, kkx, kky, kk = self.get_wavelenghts(L, M)
        # Multiply z by the right constants to use in exponential
        z_for_exp = c1 * np.array(self.z)
        N = len(z_for_exp)

        # Surface Jacobian transform J(PSIs, bs) ------------------------------
        # Computes the specter of the derivatives of the stream function (which
        # gives the velocity) and of the buoyancy (that is kept with rho for now)
        spec_u_ssh = -1j*c0 * kky * np.fft.fft2(ssh_pre)
        spec_v_ssh = 1j*c0 * kkx * np.fft.fft2(ssh_pre)
        spec_rho_ssh = c2 * (kk * c0 * np.fft.fft2(ssh_pre))
        spec_dxrho_ssh = 1j * kkx * spec_rho_ssh
        spec_dyrho_ssh = 1j * kky * spec_rho_ssh

        # Inverse fft to get back to the values
        u_ssh = np.fft.ifft2(spec_u_ssh).real
        v_ssh = np.fft.ifft2(spec_v_ssh).real
        dxrho_ssh = np.fft.ifft2(spec_dxrho_ssh).real
        dyrho_ssh = np.fft.ifft2(spec_dyrho_ssh).real

        # Multiplicates then FFT to get the specter o the jacobian
        jac1s = v_ssh * dyrho_ssh
        jac2s = u_ssh * dxrho_ssh

        spec_jac1 = np.fft.fft2(jac1s)
        spec_jac2 = np.fft.fft2(jac2s)
        spec_jacs = spec_jac1 + spec_jac2

        # Compute w for all depth levels --------------------------------------
        for i, zi in enumerate(z_for_exp):
            if i == 0:
                w_sqg_matr = np.zeros(
                    [len(np.arange(0, N)), int(M/2-6), int(L/2-6)])

            func_exp = np.zeros((M, L))
            func_exp = np.exp(kk * zi)

            # Computes the Jacobians J(PSI, b)
            # Computes the derivatives of stream function (velocity) and buoyancy
            v_z = np.fft.ifft2(spec_v_ssh * func_exp).real
            u_z = np.fft.ifft2(spec_u_ssh * func_exp).real
            spec_rho = spec_rho_ssh * func_exp
            spec_dxrho = 1j * kkx * spec_rho
            spec_dyrho = 1j * kky * spec_rho
            dxrho = np.fft.ifft2(spec_dxrho).real
            dyrho = np.fft.ifft2(spec_dyrho).real

            # Multiplicates then FFT to get the specter of the Jacobian
            jac1z = v_z * dyrho
            jac2z = u_z * dxrho
            
            spec_jac1 = np.fft.fft2(jac1z)
            spec_jac2 = np.fft.fft2(jac2z)
            spec_jacz = spec_jac1 + spec_jac2
            jacz = np.fft.ifft2(spec_jacz).real     # J(PSI, b)

            spec_jacsz = spec_jacs * func_exp
            jacs = np.fft.ifft2(spec_jacsz).real    # J(PSIs, bs) * exp(c1*k*z)

            w_sqg = -jacs + jacz
            w_sqg = c3 * w_sqg
            w_sqg = 86400 * \
                np.flipud(w_sqg[3:int(np.ceil((M/2)-3)),
                          3:int(np.ceil((L/2)-3))])
            w_sqg_matr[i, :, :] = w_sqg

        return w_sqg_matr

    def compute_vorticity_surface(self):
        # Mirror and detrend the ssh field
        ssh_pre = self.preprocess_ssh()
        M, L = ssh_pre.shape
        g = 9.81
        c0 = g / self.f0
        # Get the wavelenghts
        kx, ky, kkx, kky, kk = self.get_wavelenghts(L, M)

        spec_vortssh = - c0 * (kk**2)*np.fft.fft2(ssh_pre)
        vort = np.flipud(np.fft.ifft2(spec_vortssh).real[3:int(
            np.ceil((M/2)-3)), 3:int(np.ceil((L/2)-3))])
        return vort

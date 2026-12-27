## SWOT Study Tools

This repository contains python scripts designed as tools for the study of SWOT files. The 3 files 'SWOT\_utilities.py', 'esqg\_rewrite.py' and 'PSD.py' are classes. The files in the subdirectories 'Spectral\_analysis' and 'Vertical\_velocity' are examples of application of the tools.  
\
\
'PSD,py' contains the PSD class. It is designed to compute Power Spectral Densities from spacial or temporal series. The energy from the signal's transform is calculated :  

<p align="center">
    $$\hat{E}(k) \sim dl \cdot \hat{s}(k)^2$$  
</p>

With k the wavenumber, dl the signal s period, and the hat indicates the Fourier transform.  
\
\
'SWOT\_utilities.py' contains the SwotUtilities class. It contains different methods of data extraction from SWOT .nc files, and also methods to link them with existing DUACS and HYCOM files if given the right path. While focusing on a given region, it facilitates the access to the data and metadada and allows some computations and data treatment. It is for example possible to display a map of a specific region, compute vorticity or even extract a spacial serie and compute its energy specter with the PSD class.  
\
\
'esqg\_rewrite.py' is a re-written version of an original implementation of effective Surface Quasi Geostrophy theory by *Elisa Carli, Lia Siegelman, Patrice KLEIN, April 2025*. It contains the class SshFielComputations, that gives various tools to calibrate the model, and apply it with SWOT files.  
\
\
From the terminal, it is possible to have a description of the different methods and attributes of the classes with the lines :  
> `python -m pydoc SWOT_utilities.SwotUtilities`  
> `python -m pydoc esqg\_rewrite.SshFielComputations`  
> `python -m pydoc PSD.PSD`  

\
\
The python libraries used in the scripts are :  
- sys
- matplotlib.pyplot
- matplotlib.gridspec 
- numpy 
- xarray 
- cartopy.crs as ccrs
- matplotlib.colors as mcolors
- glob
- from datetime import datetime, date, timedelta
- from copy import copy
- from scipy.interpolate, RectBivariateSpline
- from scipy.signal, butter, sosfiltfilt
- from scipy.ndimage, gaussian_filter
- from scipy.stats, chi2
- pandas


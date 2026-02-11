**SWOT Study Tools**

This repository contains python scripts designed as tools for the study of SWOT files. The 3 files 'SWOT\_utilities.py', 'esqg\_rewrite.py' and 'PSD.py' are classes. The files in the subdirectories 'Spectral\_analysis' and 'Vertical\_velocity' are examples of application of the tools.

\\

\\

'PSD,py' contains the PSD class. It is designed to compute Power Spectral Densities from spacial or temporal series. The energy from the signal's transform is calculated :
$$\hat{E}(k) \sim dl \cdot \hat{s}(k)^2$$
With k the wavenumber, dl the signal s period, and the hat indicates the Fourier transform.
\\
\\
'SWOT\_utilities.py' contains the SwotUtilities class. It has lots of different methods to extract data from the .nc files, link them with existing DUACS and HYCOM files if given the right path. While focusing on a given region, it facilitates the access to the metadata, the different variables and has some methods to do computations with thoses. It is for example possible to display a map of a specific region, compute vorticity or even extract a spacial serie and compute its energy specter with the PSD class.
\\
\\
'esqg\_rewrite.py' is a re-written version of an original implementation of effective Surface Quasi Geostrophy theory by Elisa Carli, Lia Siegelman, Patrice KLEIN, April 2025. It contains the class SshFielComputations, that gives various tools to calibrate the model, and apply it with SWOT files.
\\
\\
From the terminal, it is possible to have a description of the different methods and attributes of the classes with the lines :
\indent python -m pydoc SWOT_utilities.SwotUtilities
\indent python -m pydoc esqg\_rewrite.SshFielComputations
\indent python -m pydoc PSD.PSD

\\
\\
\\
\\
The python libraries used in the scripts are :
\begin{itemize}
\item sys
\item matplotlib.pyplot
\item matplotlib.gridspec 
\item numpy 
\item xarray 
\item cartopy.crs as ccrs
\item matplotlib.colors as mcolors
\item glob
\item from datetime import datetime, date, timedelta
\item from copy import copy
\item from scipy.interpolate, RectBivariateSpline
\item from scipy.signal, butter, sosfiltfilt
\item from scipy.ndimage, gaussian_filter
\item from scipy.stats, chi2
\item pandas
\end{itemize}

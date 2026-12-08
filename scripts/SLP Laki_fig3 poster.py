# ============================================================
# SLP response to Laki 1783 - Poster figure 3
# ============================================================
#%%
import os
os.chdir(r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Climatology III\02_Project")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ------------------------------------------------------------
# Color palette
# ------------------------------------------------------------
# ETH Zurich palette (matching the poster template)
ETH_BLUE  = '#215CAF'
ETH_RED   = '#B7352D'
ETH_GREY  = '#6F6F6F'

plt.rcParams.update({
    'font.family'     : 'sans-serif',
    'font.sans-serif' : ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size'       : 11,
    'axes.titlesize'  : 12,
    'axes.labelsize'  : 11,
    'xtick.labelsize' : 10,
    'ytick.labelsize' : 10,
    'legend.fontsize' : 10,
    'axes.edgecolor'  : ETH_GREY,
    'axes.linewidth'  : 0.8,
})


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------
#%%
events_csv  = os.path.join('data', 'icelandic_eruptions.csv')
modera_file = os.path.join('data','ModE-RA_ensmean_slp_abs_1420-2009.nc')

slp_var  = 'slp'
time_dim = 'time'
lat_dim  = 'latitude'
lon_dim  = 'longitude'

clim_window_years = 30
min_window_months = 120
window_start = 1
window_end   = 6

zoom_lat_s, zoom_lat_n =  20.0, 85.0
zoom_lon_w, zoom_lon_e = -80.0, 60.0

reykjavik_lon, reykjavik_lat =  -22.0, 65.0
azores_lon,    azores_lat    =  -28.0, 38.0

out_dir = os.path.join('outputs', 'poster')
os.makedirs(out_dir, exist_ok=True)


# ------------------------------------------------------------
# 2. Eruption Catalogue -- Laki 1783
# ------------------------------------------------------------
#%%
events = pd.read_csv(events_csv)
events['start_year']  = events['start_year'].astype(int)
events['start_month'] = events['start_month'].astype(int)
events['end_year']    = events['end_year'].astype(int)

laki = events[events['start_year'] == 1783]
assert len(laki) == 1
ev = laki.iloc[0]

eruption_years_arr = np.array(sorted(
    set(events['start_year']).union(events['end_year'])))


# ------------------------------------------------------------
# 3. Load SLP, Pa -> hPa
# ------------------------------------------------------------
#%%
ds  = xr.open_dataset(modera_file, decode_times=False)
slp = ds[slp_var]
if ds[slp_var].attrs.get('units', '').lower() == 'pa':
    slp = slp / 100.0

units_str = ds[time_dim].attrs['units']
ref_part  = units_str.split('since')[1].strip()
ref_year  = int(ref_part.split('-')[0])
ref_month = int(ref_part.split('-')[1])
raw    = ds[time_dim].values.astype(int)
total  = (ref_month - 1) + raw
years  = (ref_year + total // 12).astype(int)
months = (total % 12 + 1).astype(int)

slp = slp.assign_coords({'year':  (time_dim, years),
                         'month': (time_dim, months)})
if float(slp[lon_dim].max()) > 180.0:
    slp = slp.assign_coords({lon_dim: (((slp[lon_dim] + 180) % 360) - 180)})
    slp = slp.sortby(lon_dim)
if float(slp[lat_dim][0]) > float(slp[lat_dim][-1]):
    slp = slp.sortby(lat_dim)

slp_years  = slp['year'].values
slp_months = slp['month'].values


# ------------------------------------------------------------
# 4. Laki local climatology + +1..+6 month composite
# ------------------------------------------------------------
#%%
ykey = int(ev['start_year'])
in_window = ((slp_years >= ykey - clim_window_years) &
             (slp_years <= ykey - 1) &
             (~np.isin(slp_years, eruption_years_arr)))
local_clim = (slp.isel({time_dim: in_window})
                 .groupby('month').mean(time_dim))

lag_maps = []
for lag in range(window_start, window_end + 1):
    total = (int(ev['start_month']) - 1) + lag
    yy = ykey + total // 12
    mm = total % 12 + 1
    target  = (slp_years == yy) & (slp_months == mm)
    raw_map = (slp.isel({time_dim: target})
                  .isel({time_dim: 0})
                  .drop_vars([time_dim, 'year', 'month'],
                             errors='ignore'))
    clim_map = local_clim.sel(month=mm).drop_vars('month', errors='ignore')
    lag_maps.append(raw_map - clim_map)

composite = xr.concat(lag_maps, dim='lag').mean('lag').sortby(lat_dim)

def box_mean(da, lat_s, lat_n, lon_w, lon_e):
    lat_w = np.cos(np.deg2rad(da[lat_dim]))
    sub   = da.sel({lat_dim: slice(lat_s, lat_n),
                    lon_dim: slice(lon_w, lon_e)})
    w     = lat_w.sel({lat_dim: slice(lat_s, lat_n)})
    return float(sub.weighted(w).mean().values)

azores_val   = box_mean(composite, 35, 40, -30, -20)
iceland_val  = box_mean(composite, 60, 70, -25, -15)
nao_index    = azores_val - iceland_val
print(f'Iceland: {iceland_val:+.2f} hPa   Azores: {azores_val:+.2f} hPa   '
      f'NAO = {nao_index:+.2f} hPa')


# ------------------------------------------------------------
# 5. Figure 3 for poster
# ------------------------------------------------------------
#%%
vmax = float(np.ceil(np.nanpercentile(np.abs(composite.values), 98)))
if vmax < 2.0:
    vmax = 2.0
levels = np.linspace(-vmax, vmax, 21)
norm   = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=+vmax)

PROJ = ccrs.PlateCarree()
fig  = plt.figure(figsize=(10, 6.0))
ax   = fig.add_subplot(1, 1, 1, projection=PROJ)

cf = ax.contourf(composite[lon_dim], composite[lat_dim], composite.values,
                 levels=levels, cmap='PRGn_r', norm=norm,
                 extend='both', transform=PROJ)

ax.coastlines(linewidth=0.6, color='#222222')
ax.add_feature(cfeature.BORDERS, linewidth=0.3, alpha=0.4,
               edgecolor=ETH_GREY)
ax.set_extent([zoom_lon_w, zoom_lon_e, zoom_lat_s, zoom_lat_n],
              crs=PROJ)

gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                  color=ETH_GREY, alpha=0.4, linestyle=':')
gl.top_labels   = False
gl.right_labels = False
gl.xlabel_style = {'size': 9, 'color': ETH_GREY}
gl.ylabel_style = {'size': 9, 'color': ETH_GREY}


cb = fig.colorbar(cf, ax=ax, orientation='horizontal',
                  pad=0.07, shrink=0.65,
                  ticks=np.arange(-vmax, vmax + 0.1, 1.0))
cb.set_label('Sea-level pressure anomaly (hPa)', fontsize=11)
cb.ax.tick_params(labelsize=10)
cb.outline.set_linewidth(0.6)

out_png = os.path.join(out_dir, 'fig3_laki_slp_dipole.png')
plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Saved: {out_png}')

# %%

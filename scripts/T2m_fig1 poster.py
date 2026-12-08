# ============================================================
# T2m response to explosive Icelandic eruptions - Poster figure 1 
# ============================================================
#%%
import os
os.chdir(r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Climatology III\02_Project")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ------------------------------------------------------------
# Color palette
# ------------------------------------------------------------
ETH_BLUE      = '#215CAF'
ETH_BLUE_MID  = '#4D7DBF'
ETH_BLUE_LT   = '#A6BEDF'
ETH_BLUE_XLT  = '#D3DEEF'
ETH_RED       = '#B7352D'
ETH_GREY      = '#6F6F6F'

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
modera_file = os.path.join('data', 'ModE-RA_ensmean_temp2_abs_1420-2009.nc')

t2m_var  = 'temp2'
time_dim = 'time'
lat_dim  = 'latitude'
lon_dim  = 'longitude'

clim_window_years = 30
min_window_months = 120
window_start = 1
window_end   = 6

europe_lat_s, europe_lat_n =  35.0, 70.0
europe_lon_w, europe_lon_e = -10.0, 40.0

zoom_lat_s, zoom_lat_n =  20.0, 85.0
zoom_lon_w, zoom_lon_e = -80.0, 60.0

n_iter       = 2000
buffer_years = 5
rng_seed     = 42

out_dir = os.path.join('outputs', 'poster')
os.makedirs(out_dir, exist_ok=True)


# ------------------------------------------------------------
# 2. Eruption catalogue and eruption type groups
# ------------------------------------------------------------
#%%
events = pd.read_csv(events_csv)
events['start_year']  = events['start_year'].astype(int)
events['start_month'] = events['start_month'].astype(int)
events['end_year']    = events['end_year'].astype(int)

groups = {
    'explosive_vei_ge3': events[(events['eruption_type'] == 'Explosive') &
                                (events['vei_min'] >= 3)],
    'explosive_vei_ge4': events[(events['eruption_type'] == 'Explosive') &
                                (events['vei_min'] >= 4)],
}
group_titles = {
    'explosive_vei_ge3': 'Explosive, VEI $\\geq$ 3',
    'explosive_vei_ge4': 'Explosive, VEI $\\geq$ 4',
}
eruption_years_arr = np.array(sorted(
    set(events['start_year']).union(events['end_year'])))


# ------------------------------------------------------------
# 3. Load T2m + year / month coords
# ------------------------------------------------------------
#%%
ds  = xr.open_dataset(modera_file, decode_times=False)
t2m = ds[t2m_var]

units_str = ds[time_dim].attrs['units']
ref_part  = units_str.split('since')[1].strip()
ref_year  = int(ref_part.split('-')[0])
ref_month = int(ref_part.split('-')[1])
raw    = ds[time_dim].values.astype(int)
total  = (ref_month - 1) + raw
years  = (ref_year + total // 12).astype(int)
months = (total % 12 + 1).astype(int)
t2m = t2m.assign_coords({'year':  (time_dim, years),
                         'month': (time_dim, months)})
if float(t2m[lon_dim].max()) > 180.0:
    t2m = t2m.assign_coords({lon_dim: (((t2m[lon_dim] + 180) % 360) - 180)})
    t2m = t2m.sortby(lon_dim)
if float(t2m[lat_dim][0]) > float(t2m[lat_dim][-1]):
    t2m = t2m.sortby(lat_dim)

t2m_years  = t2m['year'].values
t2m_months = t2m['month'].values


# ------------------------------------------------------------
# 4. Composite maps (for top row)
# ------------------------------------------------------------
#%%
lags          = list(range(window_start, window_end + 1))
composites    = {}
europe_means  = {}
n_events_used = {}

for group_name, sub in groups.items():
    per_event_maps = []
    for _, ev in sub.iterrows():
        ykey = int(ev['start_year'])
        win_start = ykey - clim_window_years
        win_end   = ykey - 1
        in_window = ((t2m_years >= win_start) &
                     (t2m_years <= win_end) &
                     (~np.isin(t2m_years, eruption_years_arr)))
        if int(in_window.sum()) < min_window_months:
            continue
        local_clim = (t2m.isel({time_dim: in_window})
                         .groupby('month').mean(time_dim))

        lag_maps   = []
        incomplete = False
        for lag in lags:
            total = (int(ev['start_month']) - 1) + lag
            yy = ykey + total // 12
            mm = total % 12 + 1
            target = (t2m_years == yy) & (t2m_months == mm)
            if target.sum() == 0:
                incomplete = True
                break
            raw_map = (t2m.isel({time_dim: target})
                          .isel({time_dim: 0})
                          .drop_vars([time_dim, 'year', 'month'],
                                     errors='ignore'))
            clim_map = local_clim.sel(month=mm).drop_vars('month',
                                                          errors='ignore')
            lag_maps.append(raw_map - clim_map)
        if incomplete:
            continue
        per_event_maps.append(xr.concat(lag_maps, dim='lag').mean('lag'))

    composite = xr.concat(per_event_maps, dim='event').mean('event')
    composite = composite.sortby(lat_dim)
    composites[group_name]    = composite
    n_events_used[group_name] = len(per_event_maps)

    lat_w = np.cos(np.deg2rad(composite[lat_dim]))
    euro  = composite.sel({lat_dim: slice(europe_lat_s, europe_lat_n),
                           lon_dim: slice(europe_lon_w, europe_lon_e)})
    euro_w = lat_w.sel({lat_dim: slice(europe_lat_s, europe_lat_n)})
    europe_means[group_name] = float(euro.weighted(euro_w).mean().values)
    print(f'{group_name}: N={n_events_used[group_name]}, '
          f'Europe mean = {europe_means[group_name]:+.3f} K')


# ------------------------------------------------------------
# 5. Europe-box 1D time series + per-year climatologies (for Monte Carlo)
# ------------------------------------------------------------
#%%
lat_w = np.cos(np.deg2rad(t2m[lat_dim]))
europe_box = t2m.sel({lat_dim: slice(europe_lat_s, europe_lat_n),
                      lon_dim: slice(europe_lon_w, europe_lon_e)})
europe_w   = lat_w.sel({lat_dim: slice(europe_lat_s, europe_lat_n)})
europe_series = europe_box.weighted(europe_w).mean([lat_dim, lon_dim])
europe_vals = europe_series.values.astype(float)

ym_index = {(int(t2m_years[i]), int(t2m_months[i])): i
            for i in range(len(europe_vals))}

earliest = int(t2m_years.min()) + clim_window_years + 1
latest   = int(t2m_years.max()) - 2
exclude_buffer = set()
for y in eruption_years_arr:
    for dy in range(-buffer_years, buffer_years + 1):
        exclude_buffer.add(int(y) + dy)
eligible_years = np.array([y for y in range(earliest, latest + 1)
                           if y not in exclude_buffer])

year_clim = {}
years_to_do = np.unique(np.concatenate([eruption_years_arr, eligible_years,
                                        events['start_year'].values.astype(int)]))
for Y in years_to_do:
    Y = int(Y)
    win_mask = ((t2m_years >= Y - clim_window_years) &
                (t2m_years <= Y - 1) &
                (~np.isin(t2m_years, eruption_years_arr)))
    if win_mask.sum() < min_window_months:
        continue
    cv = europe_vals[win_mask]
    cm = t2m_months[win_mask]
    clim = np.zeros(12)
    for m in range(1, 13):
        sel = cv[cm == m]
        clim[m-1] = sel.mean() if len(sel) else np.nan
    year_clim[Y] = clim


# ------------------------------------------------------------
# 6. Monte Carlo analysis on Europe-box mean
# ------------------------------------------------------------
#%%
rng = np.random.default_rng(rng_seed)

observed_vals = {}
null_dists    = {}
p_two_sided   = {}
n_contrib     = {}

for group_name, sub in groups.items():
    event_years_real  = sub['start_year'].values.astype(int)
    event_months_real = sub['start_month'].values.astype(int)
    N = len(sub)

    obs_anoms = []
    for i in range(N):
        Y = int(event_years_real[i])
        M = int(event_months_real[i])
        if Y not in year_clim:
            continue
        clim = year_clim[Y]
        lag_anoms = []
        complete  = True
        for lag in range(window_start, window_end + 1):
            total = (M - 1) + lag
            yy = Y + total // 12
            mm = total % 12 + 1
            key = (yy, mm)
            if key not in ym_index:
                complete = False
                break
            lag_anoms.append(europe_vals[ym_index[key]] - clim[mm - 1])
        if complete:
            obs_anoms.append(np.mean(lag_anoms))
    observed_vals[group_name] = float(np.mean(obs_anoms))
    n_contrib[group_name]     = len(obs_anoms)

    null_values = np.full(n_iter, np.nan)
    for it in range(n_iter):
        pseudo_years = rng.choice(eligible_years, size=N, replace=False)
        pseudo_anoms = []
        for i in range(N):
            Y = int(pseudo_years[i])
            M = int(event_months_real[i])
            if Y not in year_clim:
                continue
            clim = year_clim[Y]
            lag_anoms = []
            complete  = True
            for lag in range(window_start, window_end + 1):
                total = (M - 1) + lag
                yy = Y + total // 12
                mm = total % 12 + 1
                key = (yy, mm)
                if key not in ym_index:
                    complete = False
                    break
                lag_anoms.append(europe_vals[ym_index[key]] - clim[mm - 1])
            if complete:
                pseudo_anoms.append(np.mean(lag_anoms))
        if len(pseudo_anoms) >= 0.75 * N:
            null_values[it] = np.mean(pseudo_anoms)

    null_valid = null_values[~np.isnan(null_values)]
    null_dists[group_name]  = null_valid
    p_two_sided[group_name] = float(
        np.mean(np.abs(null_valid - null_valid.mean())
                >= abs(observed_vals[group_name] - null_valid.mean())))
    print(f'{group_name}: N={n_contrib[group_name]}  '
          f'obs = {observed_vals[group_name]:+.3f} K  '
          f'p_two = {p_two_sided[group_name]:.4f}')


# ------------------------------------------------------------
# 7. Figure1 for Poster
# ------------------------------------------------------------
#%%
all_vals = np.concatenate([composites[g].values.ravel() for g in groups])
all_vals = all_vals[~np.isnan(all_vals)]
vmax = float(np.ceil(np.nanpercentile(np.abs(all_vals), 98) * 2) / 2)
if vmax < 0.5:
    vmax = 0.5
levels = np.linspace(-vmax, vmax, 21)
norm   = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=+vmax)

PROJ = ccrs.PlateCarree()
fig  = plt.figure(figsize=(12, 11))



gs_top = gridspec.GridSpec(1, 2,
                           left=0.07, right=0.97,
                           top=0.95, bottom=0.60,
                           wspace=0.09)

cax = fig.add_axes([0.30, 0.565, 0.40, 0.013])

gs_bot = gridspec.GridSpec(1, 2,
                           left=0.07, right=0.97,
                           top=0.47, bottom=0.08,
                           wspace=0.09)

cf = None
for i, g in enumerate(['explosive_vei_ge3', 'explosive_vei_ge4']):
    ax = fig.add_subplot(gs_top[0, i], projection=PROJ)
    da = composites[g]

    cf = ax.contourf(da[lon_dim], da[lat_dim], da.values,
                     levels=levels, cmap='RdBu_r', norm=norm,
                     extend='both', transform=PROJ)
    ax.coastlines(linewidth=0.6, color='#222222')
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, alpha=0.4,
                   edgecolor=ETH_GREY)
    ax.set_extent([zoom_lon_w, zoom_lon_e, zoom_lat_s, zoom_lat_n],
                  crs=PROJ)

    ax.plot([europe_lon_w, europe_lon_e, europe_lon_e,
             europe_lon_w, europe_lon_w],
            [europe_lat_s, europe_lat_s, europe_lat_n,
             europe_lat_n, europe_lat_s],
            color='black', linewidth=0.9, linestyle='--',
            transform=PROJ, zorder=5)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                      color=ETH_GREY, alpha=0.4, linestyle=':')
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 9, 'color': ETH_GREY}
    gl.ylabel_style = {'size': 9, 'color': ETH_GREY}

    ax.set_title(f'({chr(97 + i)}) {group_titles[g]}',
                 fontsize=12, pad=8)

cb = fig.colorbar(cf, cax=cax, orientation='horizontal',
                  ticks=np.arange(-vmax, vmax + 0.01, 0.5))
cb.set_label('2 m temperature anomaly (K)', fontsize=11)
cb.ax.tick_params(labelsize=10)
cb.outline.set_linewidth(0.6)

all_null = np.concatenate([null_dists[g] for g in groups])
all_obs  = np.array([observed_vals[g] for g in groups])
xmin = float(min(np.percentile(all_null, 0.5), all_obs.min()) - 0.05)
xmax = float(max(np.percentile(all_null, 99.5), all_obs.max()) + 0.08)

hist_axes = []
for i, g in enumerate(['explosive_vei_ge3', 'explosive_vei_ge4']):
    if i == 0:
        ax = fig.add_subplot(gs_bot[0, i])
    else:
        ax = fig.add_subplot(gs_bot[0, i], sharey=hist_axes[0])
    hist_axes.append(ax)
    null = null_dists[g]
    obs  = observed_vals[g]
    p    = p_two_sided[g]
    N    = n_contrib[g]

    ax.hist(null, bins=35, range=(xmin, xmax),
            color=ETH_BLUE_XLT, edgecolor=ETH_BLUE_MID,
            linewidth=0.5, alpha=0.95,
            label='Null distribution')

    p05 = float(np.percentile(null, 5))
    p95 = float(np.percentile(null, 95))
    ax.axvline(p05, color=ETH_GREY, linestyle='--', linewidth=1.0,
               label='Null 5th / 95th percentile')
    ax.axvline(p95, color=ETH_GREY, linestyle='--', linewidth=1.0)

    ax.axvline(obs, color=ETH_RED, linewidth=2.5, zorder=6,
               label='Observed composite')


    ax.set_xlim(xmin, xmax)
    ax.set_xlabel('Europe-box T2m anomaly, +1 to +6 month mean (K)',
                  fontsize=10.5)
    if i == 0:
        ax.set_ylabel(f'Count (out of {n_iter} iterations)', fontsize=10.5)
    ax.set_title(f'({chr(99 + i)}) {group_titles[g]}', fontsize=12, pad=8)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.25, linestyle=':')
    ax.legend(loc='upper center', bbox_to_anchor=(0.6, 1.0),fontsize=9.5, framealpha=0.95,
              edgecolor=ETH_GREY)


out_png = os.path.join(out_dir, 'fig1_explosive_response.png')
plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Saved: {out_png}')

# %%

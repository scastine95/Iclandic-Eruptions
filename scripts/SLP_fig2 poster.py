# ============================================================
# NAO index response following explosive VEI >= 4 eruptions - Poster figure 2
# ============================================================
#%%
import os
os.chdir(r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Climatology III\02_Project")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Color palette
# ------------------------------------------------------------
# ETH Zurich palette (matching the poster template)
ETH_BLUE      = '#215CAF'
ETH_BLUE_MID  = '#4D7DBF'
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

C_NULL_FILL = ETH_BLUE_XLT
C_NULL_EDGE = ETH_BLUE_MID
C_OBS       = ETH_RED
C_MEAN      = ETH_BLUE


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

azores_lat_s,  azores_lat_n  =  35.0, 40.0
azores_lon_w,  azores_lon_e  = -30.0, -20.0
iceland_lat_s, iceland_lat_n =  60.0, 70.0
iceland_lon_w, iceland_lon_e = -25.0, -15.0

clim_window_years = 30
min_window_months = 120
window_start = 1
window_end   = 6
lag_specs = [('plus1m',         [1]),
             ('plus3m',         [3]),
             ('plus6m',         [6]),
             ('plus1to6m_mean', list(range(window_start, window_end + 1)))]

n_iter       = 2000
buffer_years = 5
rng_seed     = 42

out_dir = os.path.join('outputs', 'poster')
os.makedirs(out_dir, exist_ok=True)


# ------------------------------------------------------------
# 2. Eruption catalogue: VEI >= 4 only
# ------------------------------------------------------------
#%%
events = pd.read_csv(events_csv)
events['start_year']  = events['start_year'].astype(int)
events['start_month'] = events['start_month'].astype(int)
events['end_year']    = events['end_year'].astype(int)

sub = events[(events['eruption_type'] == 'Explosive') &
             (events['vei_min'] >= 4)]
N   = len(sub)
print(f'Explosive VEI >= 4 : N = {N}')

eruption_years_arr = np.array(sorted(
    set(events['start_year']).union(events['end_year'])))


# ------------------------------------------------------------
# 3. Load SLP (Pa -> hPa) + year / month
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


# ------------------------------------------------------------
# 4. NAO index time series
# ------------------------------------------------------------
#%%
lat_w = np.cos(np.deg2rad(slp[lat_dim]))

azores_box = slp.sel({lat_dim: slice(azores_lat_s, azores_lat_n),
                      lon_dim: slice(azores_lon_w, azores_lon_e)})
azores_w   = lat_w.sel({lat_dim: slice(azores_lat_s, azores_lat_n)})
azores_series = azores_box.weighted(azores_w).mean([lat_dim, lon_dim])

iceland_box = slp.sel({lat_dim: slice(iceland_lat_s, iceland_lat_n),
                       lon_dim: slice(iceland_lon_w, iceland_lon_e)})
iceland_w   = lat_w.sel({lat_dim: slice(iceland_lat_s, iceland_lat_n)})
iceland_series = iceland_box.weighted(iceland_w).mean([lat_dim, lon_dim])

nao_series = azores_series - iceland_series
nao_vals   = nao_series.values.astype(float)
slp_years  = nao_series['year'].values.astype(int)
slp_months = nao_series['month'].values.astype(int)


# ------------------------------------------------------------
# 5. Indexing + pool + per-year climatology
# ------------------------------------------------------------
#%%
ym_index = {(int(slp_years[i]), int(slp_months[i])): i
            for i in range(len(nao_vals))}

earliest = int(slp_years.min()) + clim_window_years + 1
latest   = int(slp_years.max()) - 2
exclude_buffer = set()
for y in eruption_years_arr:
    for dy in range(-buffer_years, buffer_years + 1):
        exclude_buffer.add(int(y) + dy)
eligible_years = np.array([y for y in range(earliest, latest + 1)
                           if y not in exclude_buffer])

year_clim = {}
years_to_do = np.unique(
    np.concatenate([eruption_years_arr, eligible_years,
                    sub['start_year'].values.astype(int)]))
for Y in years_to_do:
    Y = int(Y)
    win_mask = ((slp_years >= Y - clim_window_years) &
                (slp_years <= Y - 1) &
                (~np.isin(slp_years, eruption_years_arr)))
    if win_mask.sum() < min_window_months:
        continue
    cv = nao_vals[win_mask]
    cm = slp_months[win_mask]
    clim = np.zeros(12)
    for m in range(1, 13):
        sel = cv[cm == m]
        clim[m-1] = sel.mean() if len(sel) else np.nan
    year_clim[Y] = clim


# ------------------------------------------------------------
# 6. Monte Carlo analysis per lag
# ------------------------------------------------------------
#%%
rng = np.random.default_rng(rng_seed)

event_years_real  = sub['start_year'].values.astype(int)
event_months_real = sub['start_month'].values.astype(int)

observed   = {}
null_p05   = {}
null_p95   = {}
p_two      = {}
p_naoplus  = {}

for label, lags in lag_specs:
    obs_anoms = []
    for i in range(N):
        Y = int(event_years_real[i])
        M = int(event_months_real[i])
        if Y not in year_clim:
            continue
        clim = year_clim[Y]
        lag_anoms = []
        complete  = True
        for lag in lags:
            total = (M - 1) + lag
            yy = Y + total // 12
            mm = total % 12 + 1
            key = (yy, mm)
            if key not in ym_index:
                complete = False
                break
            lag_anoms.append(nao_vals[ym_index[key]] - clim[mm - 1])
        if complete:
            obs_anoms.append(np.mean(lag_anoms))
    observed[label] = float(np.mean(obs_anoms))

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
            for lag in lags:
                total = (M - 1) + lag
                yy = Y + total // 12
                mm = total % 12 + 1
                key = (yy, mm)
                if key not in ym_index:
                    complete = False
                    break
                lag_anoms.append(nao_vals[ym_index[key]] - clim[mm - 1])
            if complete:
                pseudo_anoms.append(np.mean(lag_anoms))
        if len(pseudo_anoms) >= 0.75 * N:
            null_values[it] = np.mean(pseudo_anoms)

    null_valid = null_values[~np.isnan(null_values)]
    null_p05[label] = float(np.percentile(null_valid, 5))
    null_p95[label] = float(np.percentile(null_valid, 95))
    p_two[label]     = float(np.mean(np.abs(null_valid - null_valid.mean())
                                     >= abs(observed[label]
                                            - null_valid.mean())))
    p_naoplus[label] = float(np.mean(null_valid >= observed[label]))
    print(f'{label:18s} obs = {observed[label]:+.3f} hPa   '
          f'p_one(NAO+) = {p_naoplus[label]:.3f}')


# ------------------------------------------------------------
# 7. Figure 2 for Poster
# ------------------------------------------------------------
#%%
fig, ax = plt.subplots(figsize=(9, 6.3))

single_lags = [1, 3, 6]
labels_s    = ['plus1m', 'plus3m', 'plus6m']
ys_obs = np.array([observed[l]  for l in labels_s])
ys_p05 = np.array([null_p05[l]  for l in labels_s])
ys_p95 = np.array([null_p95[l]  for l in labels_s])

ax.fill_between(single_lags, ys_p05, ys_p95,
                color=C_NULL_FILL, alpha=0.9, zorder=1,
                label='5$-$95% null range')
ax.plot(single_lags, ys_p05, color=C_NULL_EDGE, lw=0.6, zorder=2)
ax.plot(single_lags, ys_p95, color=C_NULL_EDGE, lw=0.6, zorder=2)

ax.axhline(0, color=ETH_GREY, linewidth=0.7, zorder=2)

ax.plot(single_lags, ys_obs, color=C_OBS, linewidth=1.8,
        zorder=4)
ax.scatter(single_lags, ys_obs, s=70, color=C_OBS, zorder=5,
           edgecolor='white', linewidth=1.2,
           label='Observed, single-lag means')

mean_val = observed['plus1to6m_mean']
ax.hlines(mean_val, 1, 6, colors=C_MEAN, linestyles='--',
          linewidth=2.2, zorder=4,
          label='Observed, +1 to +6 month mean')


ax.set_xticks(single_lags)
ax.set_xticklabels(['+1 month', '+3 months', '+6 months'])
ax.set_xlim(0.4, 6.6)
ax.set_xlabel('Lag after eruption start', fontsize=11)
ax.set_ylabel('NAO index anomaly (hPa)', fontsize=11)
ax.tick_params(labelsize=10)
ax.grid(alpha=0.25, linestyle=':')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11),
          ncol=3, fontsize=9.5, framealpha=0.95,
          edgecolor=ETH_GREY, columnspacing=1.8, handlelength=2.3)

plt.tight_layout(rect=[0, 0.03, 1, 1])

out_png = os.path.join(out_dir, 'fig2_nao_response_vei_ge4.png')
plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Saved: {out_png}')

# %%

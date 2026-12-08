# ============================================================
# SUPPLEMENTARY ANALYSIS -- T2m
# Outputs of this script are available on the GitHub repository and are NOT shown on the poster
# ============================================================
#%%
import os
# EDIT this path to point to your project root (where the CSV
# and the ModE-RA NetCDF live, and where outputs/ is written).
os.chdir(r"C:\Users\sebca\OneDrive\Documents\UniBE\MSc Climate Science\Semester 1\Climatology III\02_Project")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. Configuration + output paths
# ------------------------------------------------------------
#%%
events_csv  = os.path.join('data', 'icelandic_eruptions.csv')
modera_file = os.path.join('data', 'ModE-RA_ensmean_temp2_abs_1420-2009.nc')

t2m_var  = 'temp2'
time_dim = 'time'
lat_dim  = 'latitude'
lon_dim  = 'longitude'

# Europe box used throughout the project
europe_lat_s, europe_lat_n =  35.0, 70.0
europe_lon_w, europe_lon_e = -10.0, 40.0

# Local pre-event climatology
clim_window_years = 30
min_window_months = 120

# Lags (months after eruption start month)
window_start = 1
window_end   = 6
lag_specs = [('plus1m',         [1]),
             ('plus3m',         [3]),
             ('plus6m',         [6]),
             ('plus1to6m_mean', list(range(window_start, window_end + 1)))]

# Monte Carlo
n_iter       = 2000
buffer_years = 5
rng_seed     = 42

# Output directories -- all supplementary (GitHub only, not on poster)
OUT_BASE       = os.path.join('outputs', 'supplementary')
out_composites = os.path.join(OUT_BASE, 'composites_t2m')
out_mc         = os.path.join(OUT_BASE, 'mc_europe')
os.makedirs(out_composites, exist_ok=True)
os.makedirs(out_mc,         exist_ok=True)


# ------------------------------------------------------------
# 2. Eruption catalogue -- 4 analysis groups
#
# `mixed` eruptions are kept in the raw CSV but excluded from analysis. 
# Explosive VEI>=3 is the full explosive sample on the poster; VEI>=4 is the dose-response subset. 
# `effusive`is the full effusive sample 
# `laki_only` is the Laki 1783 case study.
# ------------------------------------------------------------
#%%
events = pd.read_csv(events_csv)
events['start_year']  = events['start_year'].astype(int)
events['start_month'] = events['start_month'].astype(int)
events['end_year']    = events['end_year'].astype(int)
print(f'Loaded {len(events)} eruption events (all types kept in CSV).')

groups = {
    'explosive_vei_ge3': events[(events['eruption_type'] == 'Explosive') &
                                (events['vei_min'] >= 3)],
    'explosive_vei_ge4': events[(events['eruption_type'] == 'Explosive') &
                                (events['vei_min'] >= 4)],
    'effusive':          events[events['eruption_type'] == 'Effusive'],
    'laki_only':         events[events['start_year'] == 1783],
}
for g, df in groups.items():
    print(f'  {g:20s} N = {len(df):2d}')

# Eruption years excluded from every local climatology window
eruption_years_arr = np.array(sorted(
    set(events['start_year']).union(events['end_year'])))


# ------------------------------------------------------------
# 3. Load ModE-RA T2m + attach integer year/month coords
#    (loaded once, used by every section below)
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
print(f'ModE-RA T2m loaded: {int(t2m["year"].min())}-{int(t2m["year"].max())}, '
      f'dims = {dict(t2m.sizes)}')


# ------------------------------------------------------------
# 4. T2m composites per (group x lag) 
# ------------------------------------------------------------
#%%
summary_rows_comp = []
clim_cache = {}   

for group_name, sub in groups.items():
    print(f'\n--- Composite: {group_name} (N = {len(sub)}) ---')

    for label, lags in lag_specs:
        per_event_maps = []
        for _, ev in sub.iterrows():
            ykey = int(ev['start_year'])
            if ykey in clim_cache:
                local_clim = clim_cache[ykey]
            else:
                win_start = ykey - clim_window_years
                win_end   = ykey - 1
                in_window = ((t2m_years >= win_start) &
                             (t2m_years <= win_end) &
                             (~np.isin(t2m_years, eruption_years_arr)))
                if int(in_window.sum()) < min_window_months:
                    clim_cache[ykey] = None
                    continue
                local_clim = (t2m.isel({time_dim: in_window})
                                 .groupby('month').mean(time_dim))
                clim_cache[ykey] = local_clim

            if local_clim is None:
                continue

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

            if len(lag_maps) == 1:
                per_event_maps.append(lag_maps[0])
            else:
                per_event_maps.append(xr.concat(lag_maps, dim='lag').mean('lag'))

        if not per_event_maps:
            print(f'  {label:20s} skipped (no events with complete data)')
            continue

        composite = (xr.concat(per_event_maps, dim='event')
                       .mean('event')
                       .sortby(lat_dim))
        n_events  = len(per_event_maps)

        lat_w = np.cos(np.deg2rad(composite[lat_dim]))
        euro  = composite.sel({lat_dim: slice(europe_lat_s, europe_lat_n),
                               lon_dim: slice(europe_lon_w, europe_lon_e)})
        euro_w = lat_w.sel({lat_dim: slice(europe_lat_s, europe_lat_n)})
        europe_mean = float(euro.weighted(euro_w).mean().values)

        gmean = float(composite.mean().values)
        gmin  = float(composite.min().values)
        gmax  = float(composite.max().values)
        print(f'  {label:20s} N={n_events:2d}  '
              f'global mean = {gmean:+.3f} K   '
              f'Europe-box = {europe_mean:+.3f} K')

        summary_rows_comp.append({
            'group'          : group_name,
            'lag_spec'       : label,
            'n_events'       : n_events,
            'global_mean_K'  : gmean,
            'global_min_K'   : gmin,
            'global_max_K'   : gmax,
            'europe_mean_K'  : europe_mean,
        })

summary_comp = pd.DataFrame(summary_rows_comp)
summary_comp.to_csv(os.path.join(out_composites,
                                 'composites_t2m_summary.csv'),
                    index=False)
print(f'\nSaved composite summary CSV to {out_composites}')


# ------------------------------------------------------------
# 5. Europe-box Monte Carlo significance test (per group)
# ------------------------------------------------------------
#%%
lat_w = np.cos(np.deg2rad(t2m[lat_dim]))
europe_box = t2m.sel({lat_dim: slice(europe_lat_s, europe_lat_n),
                      lon_dim: slice(europe_lon_w, europe_lon_e)})
europe_w   = lat_w.sel({lat_dim: slice(europe_lat_s, europe_lat_n)})
europe_series = europe_box.weighted(europe_w).mean([lat_dim, lon_dim])
europe_vals   = europe_series.values.astype(float)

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
print(f'Eligible pseudo-event years: {len(eligible_years)}')

year_clim = {}
years_to_do = np.unique(np.concatenate(
    [eruption_years_arr, eligible_years,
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

rng = np.random.default_rng(rng_seed)
summary_rows_mc = []
null_dists      = {}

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
    observed  = float(np.mean(obs_anoms))
    n_contrib = len(obs_anoms)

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
    null_dists[group_name] = null_valid

    p_two  = float(np.mean(np.abs(null_valid - null_valid.mean())
                           >= abs(observed - null_valid.mean())))
    p_warm = float(np.mean(null_valid >= observed))
    p_cool = float(np.mean(null_valid <= observed))

    summary_rows_mc.append({
        'group'        : group_name,
        'variable'     : 'T2m',
        'n_events'     : n_contrib,
        'observed_K'   : observed,
        'null_mean_K'  : float(null_valid.mean()),
        'null_std_K'   : float(null_valid.std()),
        'null_p05_K'   : float(np.percentile(null_valid, 5)),
        'null_p95_K'   : float(np.percentile(null_valid, 95)),
        'p_two_sided'  : p_two,
        'p_one_warm'   : p_warm,
        'p_one_cool'   : p_cool,
        'n_iter_valid' : int(len(null_valid)),
    })
    print(f'{group_name:20s} N={n_contrib:2d}  obs = {observed:+.3f} K   '
          f'p_two = {p_two:.3f}')

summary_mc = pd.DataFrame(summary_rows_mc)
summary_mc.to_csv(os.path.join(out_mc, 'mc_europe_t2m_summary.csv'),
                  index=False)

fig, axes = plt.subplots(len(groups), 1, figsize=(8, 2.4 * len(groups)),
                         sharex=True)
if len(groups) == 1:
    axes = [axes]
for ax, (g, row) in zip(axes, zip(groups.keys(), summary_rows_mc)):
    null = null_dists[g]
    ax.hist(null, bins=40, color='lightsteelblue', edgecolor='k',
            linewidth=0.3)
    ax.axvline(row['observed_K'], color='crimson', linewidth=2,
               label=f'observed = {row["observed_K"]:+.3f} K')
    ax.axvline(np.percentile(null, 5),  color='gray', linestyle='--',
               linewidth=0.8)
    ax.axvline(np.percentile(null, 95), color='gray', linestyle='--',
               linewidth=0.8, label='5th / 95th pctile')
    ax.set_title(f'{g}  (N = {row["n_events"]}, '
                 f'p = {row["p_two_sided"]:.3f})',
                 fontsize=10, loc='left')
    ax.set_ylabel('count')
    ax.legend(loc='upper right', fontsize=8)
axes[-1].set_xlabel('Europe-box +1..+6m T2m anomaly (K)')
fig.suptitle('Monte Carlo null vs observed - Europe-box T2m\n'
             '(same months, random years)', fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(out_mc, 'mc_europe_t2m_histograms.png'),
            dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'Saved MC summary + histograms to {out_mc}')


# ------------------------------------------------------------
# 6. Laki 1783 Europe-box monthly lag evolution
# ------------------------------------------------------------
#%%
lag_min = -6
lag_max = 30

laki = events[events['start_year'] == 1783]
if len(laki) != 1:
    raise RuntimeError('Expected exactly one Laki event in the catalogue')
ev_laki          = laki.iloc[0]
start_year_laki  = int(ev_laki['start_year'])
start_month_laki = int(ev_laki['start_month'])

win_mask = ((t2m_years >= start_year_laki - clim_window_years) &
            (t2m_years <= start_year_laki - 1) &
            (~np.isin(t2m_years, eruption_years_arr)))
clim_laki = np.zeros(12)
for m in range(1, 13):
    sel = europe_vals[win_mask & (t2m_months == m)]
    clim_laki[m-1] = sel.mean()

lags_arr  = np.arange(lag_min, lag_max + 1)
anoms_arr = np.full(len(lags_arr), np.nan)
for k, lag in enumerate(lags_arr):
    total = (start_month_laki - 1) + lag
    yy = start_year_laki + total // 12
    mm = total % 12 + 1
    target = (t2m_years == yy) & (t2m_months == mm)
    if target.sum() == 0:
        continue
    anoms_arr[k] = float(europe_vals[target][0] - clim_laki[mm - 1])

anoms_smooth = pd.Series(anoms_arr).rolling(3, center=True,
                                            min_periods=1).mean().values
window_mean_laki = float(np.nanmean(
    anoms_arr[(lags_arr >= 1) & (lags_arr <= 6)]))
print(f'\nLaki Europe-box T2m +1..+6m mean: {window_mean_laki:+.3f} K')

pd.DataFrame({'lag_months'       : lags_arr,
              'europe_t2m_anom_K': anoms_arr,
              'running_mean_3m_K': anoms_smooth}).to_csv(
    os.path.join(OUT_BASE, 'laki_t2m_lag.csv'), index=False)

# Figure
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.axvspan(0.5, 6.5, color='lightgray', alpha=0.4, zorder=0,
           label='+1 to +6 month analysis window')
ax.axhline(0, color='gray', linewidth=0.7, zorder=1)
ax.axvline(0, color='gray', linewidth=0.8, linestyle='--', zorder=1)
ax.text(-0.4, 1.05, 'Eruption\nstart', fontsize=9, ha='right', va='center',
        color='gray', transform=ax.get_xaxis_transform())

colors = ['crimson' if a >= 0 else 'steelblue' for a in anoms_arr]
ax.bar(lags_arr, anoms_arr, width=0.85, color=colors, alpha=0.75,
       edgecolor='none', zorder=2, label='Monthly anomaly')
ax.plot(lags_arr, anoms_smooth, color='black', linewidth=2.0,
        label='3-month running mean', zorder=5)

ax.set_xlim(lag_min - 0.6, lag_max + 0.6)
ax.set_xticks(np.arange(lag_min, lag_max + 1, 3))
ax.set_xlabel('Lag relative to Laki eruption start (months)')
ax.set_ylabel('Europe-box T2m anomaly (K)')
ax.set_title('Laki 1783 - Europe-box T2m lag evolution')
ax.grid(alpha=0.25, linestyle=':', axis='y')
ax.text(0.985, 0.95,
        f'+1 to +6 month mean: {window_mean_laki:+.2f} K',
        transform=ax.transAxes, va='top', ha='right',
        fontsize=11, fontweight='bold',
        bbox=dict(facecolor='white', edgecolor='navy',
                  boxstyle='round,pad=0.4', linewidth=1.0))
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
          ncol=3, fontsize=9.5, framealpha=0.95)
plt.tight_layout(rect=[0, 0.06, 1, 1])

fig.savefig(os.path.join(OUT_BASE, 'laki_t2m_lag.png'),
            dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'Saved Laki lag figure + CSV to {OUT_BASE}')


print('\n==============================================')
print('All T2m supplementary analyses complete.')
print(f'Outputs under: {OUT_BASE}')
print('==============================================')

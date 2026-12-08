# ============================================================
# Supplementary analysis -- T2m
# Outputs of this script are not shown on the poster (but available on GitHub)
# ============================================================
#%%
import os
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
modera_file = os.path.join('data','ModE-RA_ensmean_slp_abs_1420-2009.nc')

slp_var  = 'slp'
time_dim = 'time'
lat_dim  = 'latitude'
lon_dim  = 'longitude'

europe_lat_s, europe_lat_n =  35.0, 70.0
europe_lon_w, europe_lon_e = -10.0, 40.0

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

OUT_BASE          = os.path.join('outputs', 'supplementary')
out_composites    = os.path.join(OUT_BASE, 'composites_slp')
out_nao           = os.path.join(OUT_BASE, 'nao_composite')
os.makedirs(out_composites, exist_ok=True)
os.makedirs(out_nao,        exist_ok=True)


# ------------------------------------------------------------
# 2. Eruption catalogue -- 4 analysis groups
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

eruption_years_arr = np.array(sorted(
    set(events['start_year']).union(events['end_year'])))


# ------------------------------------------------------------
# 3. Load ModE-RA SLP (once), convert Pa -> hPa, attach coords
# ------------------------------------------------------------
#%%
ds  = xr.open_dataset(modera_file, decode_times=False)
slp = ds[slp_var]
if ds[slp_var].attrs.get('units', '').lower() == 'pa':
    slp = slp / 100.0
    slp.attrs['units'] = 'hPa'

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
print(f'ModE-RA SLP loaded: {int(slp["year"].min())}-{int(slp["year"].max())}, '
      f'dims = {dict(slp.sizes)}')


# ------------------------------------------------------------
# 4. SLP composites per (group x lag) -- SUMMARY STATISTICS ONLY
# ------------------------------------------------------------
#%%
summary_rows_comp = []
clim_cache = {}

for group_name, sub in groups.items():
    print(f'\n--- SLP composite: {group_name} (N = {len(sub)}) ---')

    for label, lags in lag_specs:
        per_event_maps = []
        for _, ev in sub.iterrows():
            ykey = int(ev['start_year'])
            if ykey in clim_cache:
                local_clim = clim_cache[ykey]
            else:
                win_start = ykey - clim_window_years
                win_end   = ykey - 1
                in_window = ((slp_years >= win_start) &
                             (slp_years <= win_end) &
                             (~np.isin(slp_years, eruption_years_arr)))
                if int(in_window.sum()) < min_window_months:
                    clim_cache[ykey] = None
                    continue
                local_clim = (slp.isel({time_dim: in_window})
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
                target = (slp_years == yy) & (slp_months == mm)
                if target.sum() == 0:
                    incomplete = True
                    break
                raw_map = (slp.isel({time_dim: target})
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
            print(f'  {label:20s} skipped')
            continue

        composite = (xr.concat(per_event_maps, dim='event')
                       .mean('event')
                       .sortby(lat_dim))
        n_events = len(per_event_maps)

        # Europe-box area-weighted mean
        lat_w = np.cos(np.deg2rad(composite[lat_dim]))
        euro  = composite.sel({lat_dim: slice(europe_lat_s, europe_lat_n),
                               lon_dim: slice(europe_lon_w, europe_lon_e)})
        euro_w = lat_w.sel({lat_dim: slice(europe_lat_s, europe_lat_n)})
        europe_mean = float(euro.weighted(euro_w).mean().values)

        gmean = float(composite.mean().values)
        gmin  = float(composite.min().values)
        gmax  = float(composite.max().values)
        print(f'  {label:20s} N={n_events:2d}  '
              f'global mean = {gmean:+.3f} hPa   '
              f'Europe-box = {europe_mean:+.3f} hPa')

        summary_rows_comp.append({
            'group'           : group_name,
            'lag_spec'        : label,
            'n_events'        : n_events,
            'global_mean_hPa' : gmean,
            'global_min_hPa'  : gmin,
            'global_max_hPa'  : gmax,
            'europe_mean_hPa' : europe_mean,
        })

summary_comp = pd.DataFrame(summary_rows_comp)
summary_comp.to_csv(os.path.join(out_composites,
                                 'composites_slp_summary.csv'),
                    index=False)
print(f'\nSaved SLP composite summary CSV to {out_composites}')


# ------------------------------------------------------------
# 5. NAO index time series
# ------------------------------------------------------------
#%%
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
print(f'NAO series: {len(nao_vals)} months, '
      f'mean = {nao_vals.mean():+.3f} hPa, std = {nao_vals.std():.3f} hPa')


# ------------------------------------------------------------
# 6. NAO composite + Monte Carlo per (group x lag)
# ------------------------------------------------------------
#%%
ym_index_nao = {(int(slp_years[i]), int(slp_months[i])): i
                for i in range(len(nao_vals))}

earliest = int(slp_years.min()) + clim_window_years + 1
latest   = int(slp_years.max()) - 2
exclude_buffer = set()
for y in eruption_years_arr:
    for dy in range(-buffer_years, buffer_years + 1):
        exclude_buffer.add(int(y) + dy)
eligible_years = np.array([y for y in range(earliest, latest + 1)
                           if y not in exclude_buffer])
print(f'Eligible pseudo-event years: {len(eligible_years)}')

year_clim_nao = {}
years_to_do = np.unique(np.concatenate(
    [eruption_years_arr, eligible_years,
     events['start_year'].values.astype(int)]))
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
    year_clim_nao[Y] = clim

rng = np.random.default_rng(rng_seed)
summary_rows_nao = []
null_dists_nao   = {}

for group_name, sub in groups.items():
    event_years_real  = sub['start_year'].values.astype(int)
    event_months_real = sub['start_month'].values.astype(int)
    N = len(sub)
    print(f'\n--- NAO MC: {group_name} (N = {N}) ---')

    for label, lags in lag_specs:
        # Observed
        obs_anoms = []
        for i in range(N):
            Y = int(event_years_real[i])
            M = int(event_months_real[i])
            if Y not in year_clim_nao:
                continue
            clim = year_clim_nao[Y]
            lag_anoms = []
            complete  = True
            for lag in lags:
                total = (M - 1) + lag
                yy = Y + total // 12
                mm = total % 12 + 1
                key = (yy, mm)
                if key not in ym_index_nao:
                    complete = False
                    break
                lag_anoms.append(nao_vals[ym_index_nao[key]] - clim[mm - 1])
            if complete:
                obs_anoms.append(np.mean(lag_anoms))
        if not obs_anoms:
            print(f'  {label:18s} skipped')
            continue
        observed  = float(np.mean(obs_anoms))
        n_contrib = len(obs_anoms)

        null_values = np.full(n_iter, np.nan)
        for it in range(n_iter):
            pseudo_years = rng.choice(eligible_years, size=N, replace=False)
            pseudo_anoms = []
            for i in range(N):
                Y = int(pseudo_years[i])
                M = int(event_months_real[i])
                if Y not in year_clim_nao:
                    continue
                clim = year_clim_nao[Y]
                lag_anoms = []
                complete  = True
                for lag in lags:
                    total = (M - 1) + lag
                    yy = Y + total // 12
                    mm = total % 12 + 1
                    key = (yy, mm)
                    if key not in ym_index_nao:
                        complete = False
                        break
                    lag_anoms.append(nao_vals[ym_index_nao[key]] - clim[mm - 1])
                if complete:
                    pseudo_anoms.append(np.mean(lag_anoms))
            if len(pseudo_anoms) >= 0.75 * N:
                null_values[it] = np.mean(pseudo_anoms)

        null_valid = null_values[~np.isnan(null_values)]
        null_dists_nao[(group_name, label)] = null_valid

        p_two      = float(np.mean(np.abs(null_valid - null_valid.mean())
                                   >= abs(observed - null_valid.mean())))
        p_naoplus  = float(np.mean(null_valid >= observed))
        p_naominus = float(np.mean(null_valid <= observed))

        summary_rows_nao.append({
            'group'          : group_name,
            'lag_spec'       : label,
            'n_events'       : n_contrib,
            'observed_hPa'   : observed,
            'null_mean_hPa'  : float(null_valid.mean()),
            'null_std_hPa'   : float(null_valid.std()),
            'null_p05_hPa'   : float(np.percentile(null_valid, 5)),
            'null_p95_hPa'   : float(np.percentile(null_valid, 95)),
            'p_two_sided'    : p_two,
            'p_one_naoplus'  : p_naoplus,
            'p_one_naominus' : p_naominus,
            'n_iter_valid'   : int(len(null_valid)),
        })
        print(f'  {label:18s} obs = {observed:+.3f} hPa   '
              f'p_two = {p_two:.3f}   '
              f'p_NAO+ = {p_naoplus:.3f}   p_NAO- = {p_naominus:.3f}')

summary_nao = pd.DataFrame(summary_rows_nao)
summary_nao.to_csv(os.path.join(out_nao, 'nao_mc_summary.csv'), index=False)

group_order = ['explosive_vei_ge3', 'explosive_vei_ge4',
               'effusive', 'laki_only']
lag_x_pos = {'plus1m': 1, 'plus3m': 3, 'plus6m': 6, 'plus1to6m_mean': 3.5}
n_cols_sum = 2
n_rows_sum = int(np.ceil(len(group_order) / n_cols_sum))
fig, axes = plt.subplots(n_rows_sum, n_cols_sum,
                         figsize=(10, 2.6 * n_rows_sum),
                         sharex=True)
axes = axes.flatten()
for k, g in enumerate(group_order):
    ax = axes[k]
    xs, ys_obs, ys_p05, ys_p95 = [], [], [], []
    for lag in ['plus1m', 'plus3m', 'plus6m']:
        key = (g, lag)
        if key not in null_dists_nao:
            continue
        row = next(r for r in summary_rows_nao
                   if r['group'] == g and r['lag_spec'] == lag)
        xs.append(lag_x_pos[lag])
        ys_obs.append(row['observed_hPa'])
        ys_p05.append(row['null_p05_hPa'])
        ys_p95.append(row['null_p95_hPa'])
    if xs:
        ax.fill_between(xs, ys_p05, ys_p95, color='lightsteelblue',
                        alpha=0.6, label='null 5-95%')
        ax.plot(xs, ys_obs, 'o-', color='crimson', linewidth=1.6,
                markersize=5, label='observed')

    key_w = (g, 'plus1to6m_mean')
    if key_w in null_dists_nao:
        row_w = next(r for r in summary_rows_nao
                     if r['group'] == g and r['lag_spec'] == 'plus1to6m_mean')
        ax.plot(lag_x_pos['plus1to6m_mean'], row_w['observed_hPa'],
                marker='*', color='black', markersize=11,
                label=f'+1..+6m mean (p={row_w["p_two_sided"]:.2f})')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_title(g, fontsize=10)
    ax.set_ylabel('NAO anom (hPa)', fontsize=9)
    ax.legend(fontsize=7, loc='best')
    ax.tick_params(labelsize=8)
for k in range(len(group_order), len(axes)):
    axes[k].set_visible(False)
for ax in axes[-n_cols_sum:]:
    ax.set_xlabel('lag (months after eruption start)', fontsize=9)
fig.suptitle('NAO index response by group and lag\n'
             '(positive = NAO+, negative = NAO-)',
             fontsize=11, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(out_nao, 'nao_response_summary.png'),
            dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'Saved NAO histograms + summary figure + CSV to {out_nao}')


# ------------------------------------------------------------
# 7. CONSOLIDATED SUMMARY
# ------------------------------------------------------------
#%%
summary_sources = [
    (os.path.join(OUT_BASE, 'composites_t2m',
                  'composites_t2m_summary.csv'), 'composite_T2m'),
    (os.path.join(OUT_BASE, 'composites_slp',
                  'composites_slp_summary.csv'), 'composite_SLP'),
    (os.path.join(OUT_BASE, 'mc_europe',
                  'mc_europe_t2m_summary.csv'),  'mc_europe_T2m'),
    (os.path.join(OUT_BASE, 'nao_composite',
                  'nao_mc_summary.csv'),         'mc_nao_index'),
]

frames = []
for path, kind in summary_sources:
    if not os.path.exists(path):
        print(f'  MISSING: {path} '
              f'(run the corresponding analysis section first)')
        continue
    df = pd.read_csv(path)
    df['analysis_kind'] = kind
    frames.append(df)

if frames:
    consolidated = pd.concat(frames, ignore_index=True, sort=False)
    # Put the identifying columns first for readability
    front_cols = [c for c in ['analysis_kind', 'group', 'lag_spec',
                              'variable', 'n_events']
                  if c in consolidated.columns]
    other_cols = [c for c in consolidated.columns if c not in front_cols]
    consolidated = consolidated[front_cols + other_cols]

    out_path = os.path.join(OUT_BASE, 'summary_all_groups.csv')
    consolidated.to_csv(out_path, index=False)
    print(f'\nConsolidated summary written: {out_path}')
    print(f'  {len(consolidated)} rows, '
          f'{consolidated["analysis_kind"].nunique()} analysis kinds, '
          f'{consolidated["group"].nunique()} groups')
else:
    print('No per-analysis CSVs found; run all sections first.')


print('\n==============================================')
print('All SLP / NAO supplementary analyses complete.')
print(f'Outputs under: {OUT_BASE}')
print('==============================================')

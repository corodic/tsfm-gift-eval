# GiftEvalPretrain: data description

This report describes [theforecastingcompany/GiftEvalPretrain](https://huggingface.co/datasets/theforecastingcompany/GiftEvalPretrain)
(revision `a48e0a0`). The full tables are in [data_tables.md](data_tables.md) and
[tables/family_stats.csv](tables/family_stats.csv).

**Two sources of numbers.**

- **Population** numbers (series count, observation count, size) are exact. They come from the Parquet
  footers, without a download of the data (`preprocess/catalog.py`, 385 footers, 30 s).
- **All other** numbers come from a seeded random sample: up to 200 series per family, 11,462 series and
  30,064 variate-series in total, 1.2 GB on disk (`preprocess/sample.py`, 32 s). Section 9 gives the
  sampling method and its limits.

## 1. Format

Each row is one series:

| column | type | content |
|---|---|---|
| `dataset_name` | string | the subset (152 subsets) |
| `item_id` | string | the series id in the subset |
| `start` | timestamp[s] | the time of the first step |
| `freq` | string | a pandas frequency alias, for example `H`, `5T`, `W-SUN` |
| `target` | list<list<float32>> | d variates x T steps |
| `past_feat_dynamic_real` | list<list<float32>> | optional past covariates, same layout |

The time axis is implicit: step i is at `start + i * freq`. We group the yearly splits
(`era5_1989` ... `era5_2018`, `cmip6_*`, `largest_*`) into one **family** each. This gives 87 families.

## 2. Size: n, d and T

| | value |
|---|---|
| subsets / families | 152 / 87 |
| series (n) | 3,490,516 |
| observations (variates x steps) | 226.1 B |
| Parquet size | 878 GB |
| series length (T) | 20 steps (`monash_m3_yearly`) to 7,397,222 steps (`solar_power`, 4 s) |
| variates (d) | 1 in 70 families; 2 to 53 in 17 families |
| past covariates | in 13 families (for example `borg_cluster_data`: 5, `azure_vm_traces`: 2) |

**The data is very unbalanced.** Two gridded climate families hold 89 % of the observations: `cmip6`
(46 %, 53 variates, 6-hourly) and `era5` (43 %, 45 variates, hourly). One simulated family,
`buildings_900k`, holds 51 % of the series. The 34 daily, weekly, monthly, quarterly and yearly families
hold 0.3 % of the observations.

![composition](figures/data_composition.png)

| frequency group | families | series % | observations % |
|---|---:|---:|---:|
| hourly | 28 | 66.4 | 96.0 |
| sub-hourly | 25 | 15.2 | 3.7 |
| daily | 14 | 9.8 | 0.3 |
| weekly | 6 | 8.4 | 0.02 |
| monthly, quarterly, yearly | 14 | 0.2 | < 0.01 |

| domain (LOTSA taxonomy, our mapping) | families | series % | observations % |
|---|---:|---:|---:|
| Nature | 9 | 14.9 | 89.0 |
| Energy | 29 | 51.8 | 7.6 |
| Web/CloudOps | 6 | 20.0 | 1.1 |
| Transport | 20 | 8.8 | 2.2 |
| Sales | 3 | 4.1 | 0.1 |
| Econ/Fin | 17 | 0.3 | < 0.01 |
| Healthcare | 3 | 0.04 | < 0.01 |

Series length depends on the frequency. A yearly series has tens of steps. A sub-hourly series has
10^4 to 10^6 steps.

![lengths](figures/data_lengths.png)

**Consequence for training.** If we sample windows in proportion to the observations, the model sees
climate data 9 times in 10. The training mixture must be balanced at the family level (Section 8).

## 3. Time axis

- **Sampling frequency.** There are 15 frequency strings: `4S`, `T`, `5T`, `10T`, `15T`, `30T`, `H`,
  `6H`, `D`, `W`, `W-SUN`, `M`, `MS`, `Q-DEC`, `A-DEC`. All of them parse. Each family uses one frequency.
  Pandas 3 rejects the legacy aliases (`H`, `T`, `A`), so `preprocess/frequency.py` parses them itself.
- **Regularity.** The sampling is regular by construction: the data has no timestamp column. Thus a
  duplicate timestamp cannot occur, and a missing timestamp shows as a NaN in `target` (Section 4).
- **Calendar.** Some start dates are placeholders. `weather` starts on 1970-01-01 (the Unix epoch) and
  ends in 2130. `m1_yearly` ends in 2033. Calendar features (day of week, month) are therefore not
  reliable for all families.
- **Alignment.** In 49 of 87 families, all sampled series start at the same time (panel data on one grid).
  In the other families, the starts differ (for example M1, M3, `project_tycho`).
- **Duplicates.** The sample has no duplicate `item_id`. It has **exact duplicate series** in 15
  families. The largest counts: `rideshare_with_missing` 26 of 200 (mostly constant series), `PEMS07` 24
  of 200 and `PEMS08` 21 of 170 (identical non-constant sensor series), `project_tycho` 6 of 200
  (constant series), `monash_m3_quarterly` 4 of 200 (non-constant). Duplicates give a series too much weight, and a duplicate pair that
  crosses a train/validation split leaks the target.

## 4. Missing values

17.8 % of the variate-series have at least one NaN. The mean missing rate is 2.8 %.

We classify the NaNs of a series with a runs test. With independent missingness at rate p, a series of
n steps has about n·p·(1−p) runs of NaNs. If the observed number of runs is less than half of that, the
NaNs are in **blocks**. Otherwise they are **scattered**. NaNs only before the first or after the last
observed value are **edges**.

| pattern (variate-series with NaNs) | share |
|---|---:|
| blocks | 64.8 % |
| scattered | 33.4 % |
| all values missing | 1.1 % (57 variates: 49 in `cdc_fluview_ilinet`, 8 in `china_air_quality`) |
| edges only | 0.7 % |

The NaNs are in a few families. `rideshare_with_missing` has 49 % NaNs, `BEIJING_SUBWAY_30MIN` 43 %,
the metro sets and `favorita_sales` about 23 %. In most of these families the NaNs are in blocks
(outages, closed hours); in `favorita_sales` and `nn5_daily_with_missing` they are mostly scattered.

Per variable, in the multivariate families: the two variates of each metro set have the same missing
rate, so the gaps are on the time axis, not on one sensor. In `cdc_fluview_ilinet`, variate 0 is 73 %
missing and the other four variates 2.5 %. In `china_air_quality`, each variate is 16 % to 22 % missing.
The full table is in `data_tables.md`.

![missing](figures/data_missing.png)

**Consequence for training.** The model input needs an observed mask, and the loss must skip NaN
targets. The baselines fill interior NaNs by linear interpolation.

## 5. Values: types, units and ranges

- **Type.** All values are float32. The data has **no unit** metadata. The domain gives the unit only
  by inference (flows, loads in kW, prices, counts).
- **Counts.** 47 % of the series are integer-valued (traffic, metro, web, sales, taxi, epidemiology).
  95 % of the series are never negative.
- **Constant series.** 117 variate-series (0.4 %) are constant. 159 (0.5 %) are near-constant (one value
  covers at least 95 % of the steps). 4.7 % of the series are intermittent (at least 50 % zeros), for
  example `m5`, `alibaba_cluster_trace`, `uber_tlc_hourly`, `residential_pv_power`.
- **Scale.** The standard deviation of a series goes from 10^-1.5 to 10^4.7 (1 % and 99 % quantiles):
  six orders of magnitude. The model must scale each series (or each window) itself.
- **Shape.** The median skewness is 0.93, and 29 % of the series have |skewness| > 2. The median
  excess kurtosis is 1.3. Many series have heavy right tails (spikes, demand peaks).

Per family, `data_tables.md` gives the median over series of the mean, median, standard deviation,
5 % and 95 % quantiles, skewness and kurtosis, with the 1 % quantile of the series minima and the 99 %
quantile of the series maxima. Means and ranges of different families have different units, so we
compare families only on scale-free statistics:

| over all variate-series | 5 % | 25 % | median | 75 % | 95 % |
|---|---:|---:|---:|---:|---:|
| coefficient of variation | 0.00 | 0.10 | 0.55 | 1.05 | 7.38 |
| skewness | −1.03 | −0.18 | 0.24 | 1.36 | 4.32 |
| excess kurtosis | −1.22 | −0.35 | 0.42 | 2.93 | 33.5 |
| share of zeros | 0 | 0 | 0 | 0 | 0.10 |
| missing rate | 0 | 0 | 0 | 0 | 0.23 |

(The medians above count each variate of `era5` and `cmip6` as one series. The medians in the bullet
list count one row per series.)

![scales](figures/data_scales.png)

## 6. Dynamics: autocorrelation, trend, seasonality and periodicity

We compute these on the last 20,000 steps of each variate-series, with interior NaNs interpolated.
The seasonal period is the daily cycle for sub-daily data, 7 for daily, 52 for weekly, 12 for monthly
and 4 for quarterly data. Trend and seasonal strength come from an STL decomposition (Wang, Smith and
Hyndman, 2006): F = max(0, 1 − Var(remainder) / Var(component + remainder)).

| frequency group (median) | ACF lag 1 | ACF seasonal lag | trend strength | seasonal strength | spectral entropy |
|---|---:|---:|---:|---:|---:|
| sub-hourly | 0.95 | 0.55 | 0.32 | 0.76 | 0.53 |
| hourly | 0.91 | 0.69 | 0.79 | 0.69 | 0.51 |
| daily | 0.62 | 0.55 | 0.76 | 0.39 | 0.71 |
| weekly | 0.53 | 0.03 | 0.71 | 0.95 (see note) | 0.84 |
| monthly, quarterly, yearly | 0.85 | 0.66 | 0.97 | 0.63 | 0.61 |

- High-frequency series are smooth (lag-1 ACF above 0.9) and strongly seasonal.
- Daily and weekly series are noisier (lag-1 ACF near 0.5 to 0.6, spectral entropy 0.7 to 0.8).
- Low-frequency series are mostly trend.
- **Note.** The weekly seasonal strength is not reliable. Most weekly series have only 2 to 3 yearly
  cycles, and STL then puts noise into the seasonal component. The ACF at lag 52 (0.03) shows that
  the yearly cycle is weak.

![trend and season](figures/data_trend_season.png)

![autocorrelation](figures/data_autocorrelation.png)

**Periodicity.** The dominant period of the periodogram (after linear detrending) confirms the daily
cycle for most sub-daily data. It also shows cycles that are longer than a usual model context:

| frequency | most frequent dominant periods, in steps (share of variate-series) |
|---|---|
| 5 min | 288 = 1 day (40 %), 290 (24 %), 144 (5 %) |
| 15 min | 96 = 1 day (69 %), 95 (20 %), 48 (6 %) |
| 30 min | 48 = 1 day (70 %), 24 (8 %) |
| 1 min | 1,429 ≈ 1 day (72 %), 714 (9 %) |
| hourly | 8,736 = 1 year (40 %, `era5`), 24 = 1 day (15 %), 12 (5 %) |
| 6-hourly | 1,460 = 1 year (78 %, `cmip6`) |
| daily | 366 or 365 = 1 year (34 %), 7 = 1 week (20 %) |
| 10 min | 1,111 ≈ 7.7 days (100 %, `kdd2022` wind power: no daily cycle) |
| monthly / yearly | long periods (41, 27 steps): the trend, not a cycle |

Example series, one per family:

![examples](figures/data_examples.png)

## 7. Correlation between series (n) and between variates (d)

**Between series.** For up to 30 series per family, we correlate each pair on their common time steps
(at least 30). This gives 28,161 pairs in 75 families.

| | median \|r\| | pairs with \|r\| > 0.5 |
|---|---:|---:|
| levels | 0.37 | 40 % |
| first differences | 0.07 | 9 % |

Most of the correlation of the levels comes from a shared trend or a shared calendar cycle, not from
shared shocks. A few families move together also in differences: `gfc17_load` (0.95), `gfc12_load`
(0.78), `australian_electricity_demand` (0.69), `nn5_daily_with_missing` (0.63),
`vehicle_trips_with_missing` (0.60), `cmip6` (0.45). Smart meters, web traffic, `weather` and wind farms
have no co-movement in differences (about 0.01).

![cross-series correlation](figures/data_cross_series.png)

**Between variates.** In the 17 multivariate families, the median of the mean |r| between the variates
of a series is 0.53 on levels and 0.29 on differences. The heatmaps show block structure: groups of
`era5` variables move together, and the pollutants of `beijing_air_quality` correlate together and
against some of the weather variables.

![variate correlation](figures/data_variate_correlation.png)

**Consequence for training.** Most of the signal is in each channel itself. A univariate
(channel-independent) model is a sound first prototype. Cross-channel attention (Moirai any-variate
attention, Chronos-2 group attention) can help later on `era5`, `cmip6`, the load sets and `nn5`.

## 8. Consequences for the training pipeline

1. **Balance the mixture.** Sample families with a capped or temperature-scaled weight, not in
   proportion to the observations. Otherwise 89 % of the windows are `era5` and `cmip6`.
2. **Remove the exact duplicates** before the train/validation split.
3. **Scale each window** (mean absolute scaling or robust standardisation): the scales span six orders
   of magnitude and many series are skewed or intermittent.
4. **Mask the NaNs**: an observed-mask input channel and a loss that skips NaN targets. Drop the
   all-NaN and constant variate-series.
5. **Treat each variate as a univariate channel** first.
6. **Choose the context from the frequency.** Sub-hourly data needs several daily cycles (288 steps per
   day at 5 min). Yearly cycles of hourly data (8,736 steps) are out of reach of a small model.
7. **Do not trust absolute calendar features** for all families (placeholder start dates).
8. **Exclude the validation windows from training** (`data/eval/eval_set.parquet` lists them).

## 9. Method and limits

- **Sampling unit.** Parquet reads a row group (about 100 MB) at the minimum. For each family, the
  sampler reads random row groups until it has 200 series from at least 3 row groups, within 250 MB.
  Then it keeps a uniform random subset of 200 series. Series in one row group are adjacent in storage,
  so a family sample can be clustered (for example neighbouring `era5` grid cells). The 38 families with
  fewer than 200 series are read in full. The budget limits 4 families to fewer than 200 series: `era5`
  (148), `cmip6` (149), `residential_load_power` (53) and `residential_pv_power` (87).
- **Population totals.** The catalog reads all footers of a subset when it has at most 4 Parquet files,
  and 4 random footers otherwise. The series counts are exact for all subsets (Hugging Face dataset-server
  info, or the footers). The observation counts are exact for 80 of 152 subsets and extrapolated for
  the others.
- **Dynamics window.** Autocorrelation, STL and the periodogram use the last 20,000 steps. STL is
  skipped for periods above 5,000 steps (4-second data). Below two full seasons, the trend comes from a
  centred moving average and the seasonal strength is not defined.
- **Domains.** The domain of each family is our mapping to the LOTSA / GIFT-Eval taxonomy.

Reproduce: `uv run python -m preprocess.catalog`, then `preprocess.sample`, `preprocess.stats`,
`preprocess.report`.

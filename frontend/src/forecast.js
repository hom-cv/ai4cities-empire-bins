export const HORIZONS = Object.freeze([1, 2, 3]);
export const METRICS = Object.freeze({
  complaints: Object.freeze({ label: 'Core complaint probability', family: 'sr_core_probability', task: 'complaint',
    lotLabel: 'Chance of a core complaint', tractLabel: 'Average complaint probability', legendLabel: 'Complaint probability · tracts & lots',
    hoverLot: 'complaint probability', hoverTract: 'mean complaint probability', upperBound: 1 }),
  rats: Object.freeze({ label: 'Rat activity probability', family: 'rat_active_probability', task: 'rodent',
    lotLabel: 'Predicted rat activity', tractLabel: 'Average rat probability', legendLabel: 'Rat probability · tracts & lots',
    hoverLot: 'rat probability', hoverTract: 'mean rat probability', upperBound: 1 }),
  tonnage: Object.freeze({ label: 'District tonnage forecast', family: 'district_total_tons', task: 'tonnage', unit: 'tons',
    lotLabel: 'District total tonnage', tractLabel: 'District total tonnage', legendLabel: 'District tonnage (tons / month)',
    hoverLot: 'district tons', hoverTract: 'district tons', upperBound: Infinity, optional: true }),
});

export function valueFor(properties, metric, horizon) {
  return properties?.[forecastColumn(metric, horizon)] ?? null;
}

export function formatCount(value) {
  return Number.isFinite(value) ? value.toLocaleString() : 'Unavailable';
}

export function formatValue(value, metric) {
  if (value === null || !Number.isFinite(value)) return 'Unavailable';
  if (METRICS[metric]?.unit === 'tons') return `${Math.round(value).toLocaleString()} tons`;
  return `${(value * 100).toFixed(1)}%`;
}

export function targetMonth(origin, horizon) {
  if (!/^\d{4}-\d{2}-01$/.test(origin ?? '')) return 'Awaiting model run';
  const [year, month] = origin.split('-').map(Number);
  return new Date(Date.UTC(year, month - 1 + Number(horizon), 1))
    .toLocaleDateString('en-US', { month: 'long', year: 'numeric', timeZone: 'UTC' });
}

export function forecastColumn(metric, horizon) {
  return `pred_${METRICS[metric].family}_next_${horizon}m`;
}

export function lotProperties(data, row) {
  return Object.fromEntries(data.columns.map((name, i) => [name, row[i]]));
}

export function validateForecast(data) {
  if (data?.schema !== 1 || !Array.isArray(data.rows) || !data.rows.length || !Array.isArray(data.columns) || !data.meta?.run_label) {
    throw new Error('Forecast file is missing rows or run provenance.');
  }
  if (data.meta.mock !== false) throw new Error('Synthetic predictions cannot be loaded as model results.');
  if (!/^\d{4}-(0[1-9]|1[0-2])-01$/.test(data.meta.predict_month)) throw new Error('Missing prediction month.');
  const columns = Object.fromEntries(data.columns.map((name, index) => [name, index]));
  const requiredFields = Object.entries(METRICS).filter(([, cfg]) => !cfg.optional).flatMap(([metric, cfg]) =>
    HORIZONS.map((h) => ({ name: forecastColumn(metric, h), upperBound: cfg.upperBound })));
  const optionalFields = Object.entries(METRICS).filter(([, cfg]) => cfg.optional).flatMap(([metric, cfg]) =>
    HORIZONS.map((h) => ({ name: forecastColumn(metric, h), upperBound: cfg.upperBound })))
    .filter(({ name }) => columns[name] !== undefined);
  const predictionFields = [...requiredFields, ...optionalFields];
  if (new Set(data.columns).size !== data.columns.length ||
      ['bbl', 'tract_id', 'latitude', 'longitude', ...requiredFields.map(({ name }) => name)].some((name) => columns[name] === undefined)) {
    throw new Error('Missing or duplicate forecast columns.');
  }
  const ids = new Set();
  for (const row of data.rows) {
    if (!Array.isArray(row) || row.length !== data.columns.length) throw new Error('Malformed forecast row.');
    const bbl = row[columns.bbl];
    if (typeof bbl !== 'string' || !/^\d{10}$/.test(bbl) || ids.has(bbl)) throw new Error('Missing or duplicate BBL.');
    ids.add(bbl);
    const tract = row[columns.tract_id];
    if (tract !== null && (typeof tract !== 'string' || !/^36\d{9}$/.test(tract))) {
      throw new Error('Invalid Census tract ID.');
    }
    const latitude = row[columns.latitude], longitude = row[columns.longitude];
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude) ||
        longitude < -74.3 || longitude > -73.65 || latitude < 40.45 || latitude > 40.95) {
      throw new Error('Invalid NYC lot coordinates.');
    }
    for (const { name, upperBound } of predictionFields) {
      const value = row[columns[name]];
      if (value !== null && (!Number.isFinite(value) || value < 0 || value > upperBound)) {
        throw new Error('Invalid model prediction.');
      }
    }
  }
  data.columnIndex = columns;
  return data;
}

export function indexTracts(data) {
  const result = new Map();
  for (const row of data.rows) {
    const id = row[data.columnIndex.tract_id];
    if (!id) continue;
    if (!result.has(id)) result.set(id, []);
    result.get(id).push(row);
  }
  return result;
}

// Tract membership follows PLUTO's geographic ID, not the map viewport.
export function rowsForView({ forecast, tractIndex, focusedTract }) {
  if (!forecast) return [];
  return focusedTract ? (tractIndex.get(focusedTract.properties.area_id) ?? []) : [];
}

// Missing predictions do not contribute; sums of complaint probabilities estimate complaint-positive lots.
export function aggregateTracts(data, tractIndex, horizon) {
  const result = new Map();
  const columns = Object.fromEntries(Object.keys(METRICS).map((metric) =>
    [metric, data.columnIndex[forecastColumn(metric, horizon)]]));
  for (const [id, rows] of tractIndex) {
    const summary = { lots: rows.length };
    for (const metric of Object.keys(METRICS)) {
      let sum = 0, count = 0;
      const column = columns[metric];
      if (column === undefined) continue;
      for (const row of rows) {
        const value = row[column];
        if (value === null) continue;
        sum += value;
        count++;
      }
      summary[metric] = { value: count ? (metric === 'complaints' ? sum : sum / count) : null, count };
    }
    result.set(id, summary);
  }
  return result;
}

export const TRACT_COLORS = Object.freeze(['#f1e6b2', '#b8ce8c', '#72ad83', '#337c67', '#104c43']);

// Fixed probability display ranges for the three monthly horizons.
// These are not validated risk thresholds; keep stable across months and layers.
export const FORECAST_BREAKS = Object.freeze({
  complaints: Object.freeze([0.01, 0.02, 0.05, 0.1]),
  rats: Object.freeze([0.1, 0.2, 0.3, 0.5]),
  tonnage: Object.freeze([3500, 5000, 6500, 8000]),
});

export function tractColor(value, breaks) {
  if (value === null || !Number.isFinite(value)) return '#b1b8b5';
  const bucket = breaks.filter((cutoff) => value > cutoff).length;
  return TRACT_COLORS[breaks.length ? Math.round(bucket * (TRACT_COLORS.length - 1) / breaks.length) : 0];
}

// Map units match lot predictions; expected complaint-positive lot counts remain available in details.
export function tractMapValue(summary, metric) {
  const aggregate = summary?.[metric];
  if (!aggregate?.count || aggregate.value === null) return null;
  return metric === 'complaints' ? aggregate.value / aggregate.count : aggregate.value;
}

export function forecastBands(metric) {
  const cuts = [...FORECAST_BREAKS[metric], METRICS[metric].upperBound];
  const number = (value) => value.toLocaleString(undefined, { maximumSignificantDigits: 4 });
  const format = (value) => METRICS[metric]?.unit === 'tons' ? `${number(value)} t` : `${number(value * 100)}%`;
  return cuts.map((upper, index) => ({
    color: TRACT_COLORS[index],
    label: !Number.isFinite(upper) ? `> ${format(cuts[index - 1])}`
      : index ? `> ${format(cuts[index - 1])} – ${format(upper)}` : `0 – ${format(upper)}`,
  }));
}

export function rankedLots(forecast, rows, metric, horizon, limit = 10) {
  const column = forecast.columnIndex[forecastColumn(metric, horizon)];
  if (column === undefined) return [];
  return rows.filter((row) => row[column] !== null)
    .sort((a, b) => b[column] - a[column] || String(a[forecast.columnIndex.bbl]).localeCompare(String(b[forecast.columnIndex.bbl])))
    .slice(0, limit).map((row) => lotProperties(forecast, row));
}

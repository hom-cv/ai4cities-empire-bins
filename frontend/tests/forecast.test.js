import test from 'node:test';
import assert from 'node:assert/strict';
import { valueFor, formatValue, targetMonth, validateForecast, indexTracts, lotProperties, aggregateTracts } from '../src/forecast.js';

function fixture() {
  return {
    schema: 1,
    meta: { mock: false, run_label: 'Validation fixture', predict_month: '2026-09-01' },
    columns: ['bbl', 'tract_id', 'latitude', 'longitude',
      ...['sr_core_probability', 'rat_active_probability'].flatMap((family) => [1, 2, 3].map((h) => `pred_${family}_next_${h}m`))],
    rows: [['1000010001', '36061000100', 40.75, -73.98, 0, null, 1, 0.2, null, 0.4]],
  };
}

test('keeps missing forecasts distinct from zero', () => {
  const data = validateForecast(fixture());
  const properties = lotProperties(data, data.rows[0]);
  assert.equal(valueFor(properties, 'complaints', 1), 0);
  assert.equal(valueFor(properties, 'complaints', 2), null);
  assert.equal(formatValue(null, 'rats'), 'Unavailable');
  assert.equal(formatValue(0, 'rats'), '0.0%');
});

test('horizons are separate calendar months including year rollover', () => {
  assert.equal(targetMonth('2026-11-01', 2), 'January 2027');
  assert.equal(targetMonth('2026-09-01', 3), 'December 2026');
});

test('rejects synthetic results, duplicate BBLs and invalid probabilities', () => {
  const data = fixture();
  assert.equal(validateForecast(data), data);
  data.meta.mock = true;
  assert.throws(() => validateForecast(data), /Synthetic/);
  data.meta.mock = false;
  data.rows.push([...data.rows[0]]);
  assert.throws(() => validateForecast(data), /duplicate/);
  data.rows.pop();
  data.rows[0][7] = 1.1;
  assert.throws(() => validateForecast(data), /Invalid model prediction/);
});

test('rejects malformed row schemas and out-of-area coordinates', () => {
  const data = fixture();
  data.rows[0][2] = 20;
  assert.throws(() => validateForecast(data), /coordinates/);
  data.rows[0].pop();
  assert.throws(() => validateForecast(data), /Malformed/);
});

test('tract membership preserves rows without aggregating scores', () => {
  const data = validateForecast(fixture());
  const result = indexTracts(data);
  assert.deepEqual(result.get('36061000100'), data.rows);
  assert.equal(result.has('missing'), false);
  assert.equal(lotProperties(data, data.rows[0]).need, undefined);
});

test('tract drill-down excludes neighboring lots and preserves the full dataset', async () => {
  const { rowsForView } = await import('../src/forecast.js');
  const forecast = validateForecast(fixture());
  const other = [...forecast.rows[0]];
  other[0] = '1000020001';
  other[1] = '36061000200';
  forecast.rows.push(other);
  const state = { forecast, tractIndex: indexTracts(forecast), focusedTract: { properties: { area_id: '36061000100' } } };
  assert.deepEqual(rowsForView(state), [forecast.rows[0]]);
  state.focusedTract.properties.area_id = 'missing';
  assert.deepEqual(rowsForView(state), []);
  state.focusedTract = null;
  assert.deepEqual(rowsForView(state), []);
  assert.equal(forecast.rows.length, 2);
});

 test('tract aggregates estimate complaint-positive lots and average rat probabilities with independent coverage', () => {
  const data = fixture();
  data.rows.push(['1000010002', '36061000100', 40.75, -73.98, 0.4, null, 0.2, 0.8, null, null]);
  data.rows.push(['1000010003', '36061000100', 40.75, -73.98, null, null, 0.3, 0, null, null]);
  data.rows.push(['1000020001', '36061000200', 40.75, -73.98, 1, null, 0.5, 1, null, null]);
  data.rows.push(['1000030001', null, 40.75, -73.98, 1, null, 0.5, 1, null, null]);
  validateForecast(data);
  const before = JSON.stringify(data.rows);
  const index = indexTracts(data);
  const first = aggregateTracts(data, index, 1);
  assert.deepEqual(first.get('36061000100'), { lots: 3, complaints: { value: 0.4, count: 2 }, rats: { value: 1 / 3, count: 3 } });
  assert.equal(first.size, 2);
  assert.equal(first.get('36061000200').complaints.value, 1);
  assert.deepEqual(aggregateTracts(data, index, 2).get('36061000100'), { lots: 3, complaints: { value: null, count: 0 }, rats: { value: null, count: 0 } });
  assert.deepEqual(aggregateTracts(data, index, 3).get('36061000100'), { lots: 3, complaints: { value: 1.5, count: 3 }, rats: { value: 0.4, count: 1 } });
  assert.equal(JSON.stringify(data.rows), before);
});

test('fixed forecast ranges preserve boundaries, missing values, and outliers', async () => {
  const { FORECAST_BREAKS, tractColor, TRACT_COLORS } = await import('../src/forecast.js');
  assert.deepEqual(FORECAST_BREAKS.complaints, [0.01, 0.02, 0.05, 0.1]);
  assert.deepEqual(FORECAST_BREAKS.rats, [0.1, 0.2, 0.3, 0.5]);
  for (const cuts of Object.values(FORECAST_BREAKS)) {
    assert.ok(Object.isFrozen(cuts));
    assert.equal(tractColor(0, cuts), TRACT_COLORS[0]);
    cuts.forEach((cut, i) => {
      assert.equal(tractColor(cut, cuts), TRACT_COLORS[i]);
      assert.equal(tractColor(cut + 0.000001, cuts), TRACT_COLORS[i + 1]);
    });
    assert.equal(tractColor(10000, cuts), TRACT_COLORS[4]);
    assert.notEqual(tractColor(null, cuts), tractColor(0, cuts));
  }
});

test('tract map values use lot units while preserving expected complaint-positive lot counts', async () => {
  const { tractMapValue } = await import('../src/forecast.js');
  const summary = { complaints: { value: 10, count: 20 }, rats: { value: 0.3, count: 10 } };
  assert.equal(tractMapValue(summary, 'complaints'), 0.5);
  assert.equal(summary.complaints.value, 10);
  assert.equal(tractMapValue(summary, 'rats'), 0.3);
  assert.equal(tractMapValue({ complaints: { value: 0, count: 2 } }, 'complaints'), 0);
  assert.equal(tractMapValue(undefined, 'complaints'), null);
  assert.equal(tractMapValue({ complaints: { value: null, count: 0 } }, 'complaints'), null);
});

 test('complaint classification uses percentages and rejects counts above one', async () => {
  const { forecastBands } = await import('../src/forecast.js');
  assert.equal(formatValue(0.25, 'complaints'), '25.0%');
  assert.equal(forecastBands('complaints').at(-1).label, '> 10% – 100%');
  const data = fixture();
  data.rows[0][4] = 2;
  assert.throws(() => validateForecast(data), /Invalid model prediction/);
  data.rows[0][4] = 0.2;
  data.columns[4] = 'pred_sr_core_count_next_1m';
  assert.throws(() => validateForecast(data), /Missing or duplicate forecast columns/);
});

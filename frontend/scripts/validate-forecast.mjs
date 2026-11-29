import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { validateForecast } from '../src/forecast.js';

const path = new URL('../public/data/forecast.json.gz', import.meta.url);
try {
  const forecast = validateForecast(JSON.parse(gunzipSync(readFileSync(path)).toString('utf8')));
  console.log(`Validated ${forecast.rows.length.toLocaleString()} forecast lots; origin ${forecast.meta.predict_month}.`);
} catch (error) {
  console.error(`Cannot build without a valid public/data/forecast.json.gz: ${error.message}`);
  process.exitCode = 1;
}

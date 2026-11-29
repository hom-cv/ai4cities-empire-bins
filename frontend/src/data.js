import { validateForecast } from './forecast.js';

async function fetchData(path, signal) {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${path}`, { cache: 'no-store', signal });
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error(`${path === 'areas.geojson' ? 'Tract boundaries' : 'Model forecasts'} could not be loaded.`);
  }
  return response;
}

export async function loadForecast(signal) {
  const response = await fetchData('forecast.json.gz', signal);
  // Browsers decode Content-Encoding; static hosts may instead send raw gzip.
  const body = response.headers.get('content-encoding')?.includes('gzip')
    ? response : new Response(response.body.pipeThrough(new DecompressionStream('gzip')));
  return validateForecast(await body.json());
}

export async function loadBoundaries(signal) {
  const data = await (await fetchData('areas.geojson', signal)).json();
  if (data?.type !== 'FeatureCollection' || !Array.isArray(data.features) || !data.features.length) throw new Error('No tract boundaries supplied.');
  const ids = new Set();
  for (const feature of data.features) {
    const id = feature?.properties?.area_id;
    if (typeof id !== 'string' || !/^36\d{9}$/.test(id) || ids.has(id) || !['Polygon', 'MultiPolygon'].includes(feature.geometry?.type)) {
      throw new Error('Tract boundaries contain invalid or duplicate geographic IDs or geometry.');
    }
    ids.add(id);
  }
  return data;
}

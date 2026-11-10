import 'leaflet/dist/leaflet.css';
import './style.css';
import { initMap } from './map/initMap.js';
import { initSidebar } from './ui/sidebar.js';
import { renderLegend } from './ui/legend.js';
import { createForecastLayers } from './layers/index.js';
import { validateForecast, indexTracts, aggregateTracts, FORECAST_BREAKS } from './forecast.js';

const { map } = initMap('map');
const state = {
  metric: 'complaints', horizon: 1, forecast: null,
  tractIndex: new Map(), selected: null, focusedTract: null, tractBreaks: FORECAST_BREAKS.complaints, aggregates: new Map(),
};
const errors = [];
let overview = { center: map.getCenter(), zoom: map.getZoom() };
const layers = createForecastLayers(map, (selected) => {
  if (selected.kind === 'tract') {
    inspectTract(selected);
    return;
  }
  state.selected = selected;
  render();
  sidebar.revealSelection();
});
const sidebar = initSidebar(document.getElementById('sidebar'), {
  onChange(change) {
    Object.assign(state, change);
    render();
  },
  onBackToTracts() {
    if (state.selected?.kind === 'lot' && state.focusedTract) {
      inspectTract(state.focusedTract);
      return;
    }
    state.focusedTract = null;
    state.selected = null;
    map.setView(overview.center, overview.zoom);
    render();
  },
  onSelectLot(feature) {
    state.selected = { kind: 'lot', properties: feature.properties };
    map.setView([feature.properties.latitude, feature.properties.longitude], 16);
    render();
    sidebar.revealSelection();
  },
});

function inspectTract(tract) {
  if (!state.focusedTract) overview = { center: map.getCenter(), zoom: map.getZoom() };
  state.focusedTract = tract;
  state.selected = tract;
  map.fitBounds(tract.layer.getBounds(), {
    paddingTopLeft: window.innerWidth < 720 ? [20, 20] : [370, 35],
    paddingBottomRight: window.innerWidth < 720 ? [20, window.innerHeight * 0.5] : [35, 35],
    maxZoom: 16,
  });
  render();
  sidebar.revealSelection();
}

let aggregateHorizon = null;
function render() {
  state.zoom = map.getZoom();
  if (state.forecast && aggregateHorizon !== state.horizon) {
    state.aggregates = aggregateTracts(state.forecast, state.tractIndex, state.horizon);
    aggregateHorizon = state.horizon;
  }
  state.tractBreaks = FORECAST_BREAKS[state.metric];
  let status = 'No model predictions available.';
  if (state.forecast) {
    const scope = state.focusedTract
      ? `${(state.tractIndex.get(state.focusedTract.properties.area_id) ?? []).length.toLocaleString()} lots in this tract.`
      : 'Select a tract to explore its lots.';
    status = scope;
  }
  state.status = [...errors, status].join(' ');
  layers.render(state);
  sidebar.render(state);
  renderLegend(document.getElementById('legend'), state);
}

async function loadForecast() {
  const response = await fetch(`${import.meta.env.BASE_URL}data/forecast.json.gz`, { cache: 'no-store' });
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error('No model forecast export has been loaded.');
  }
  // Vite sets Content-Encoding; static hosts may serve the .gz file as raw bytes.
  const body = response.headers.get('content-encoding')?.includes('gzip')
    ? response : new Response(response.body.pipeThrough(new DecompressionStream('gzip')));
  state.forecast = validateForecast(await body.json());
  state.tractIndex = indexTracts(state.forecast);
  sidebar.setProvenance(state.forecast.meta);
}

map.on('zoomend', render);

await Promise.all([
  layers.loadBoundaries().catch((error) => errors.push(error.message)),
  loadForecast().catch((error) => {
    errors.push(error.message);
    state.forecast = null;
  }),
]);
render();

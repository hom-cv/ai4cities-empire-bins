import 'leaflet/dist/leaflet.css';
import './style.css';
import { initMap } from './map/initMap.js';
import { createMapNavigation } from './map/navigation.js';
import { initUI } from './renderUI.jsx';
import { createForecastLayers } from './layers/scoreLayer.js';
import { createAppState, reduceApp, createViewSelector } from './state.js';
import { loadForecast, loadBoundaries } from './data.js';

let state = createAppState();
let disposed = false;
const selectView = createViewSelector();
const requests = new Map();
const { map } = initMap('map', (basemap) => dispatch({ type: 'SET_BASEMAP', basemap }));
const layers = createForecastLayers(map, (selected) => dispatch(selected.kind === 'tract'
  ? { type: 'SELECT_TRACT', id: selected.id } : { type: 'SELECT_LOT', bbl: selected.bbl }));
const navigate = createMapNavigation(map, layers, document.querySelector('.map-sidebar'));
const ui = initUI(document.querySelector('.map-sidebar'), {
  onChange(change) {
    if (change.metric) dispatch({ type: 'SET_METRIC', metric: change.metric });
    if (change.horizon) dispatch({ type: 'SET_HORIZON', horizon: change.horizon });
  },
  onBack: () => dispatch({ type: 'BACK' }),
  onSelectLot: (bbl) => dispatch({ type: 'SELECT_LOT', bbl }),
  onRetry: () => {
    for (const [name, asset] of Object.entries(state.assets)) if (asset.status === 'error') loadAsset(name);
  },
});

function render() {
  const view = selectView(state);
  document.body.classList.toggle('basemap-dark', state.basemap === 'dark');
  map.getContainer().setAttribute('aria-busy', String(view.isLoading));
  layers.render(view);
  ui.render(view);
}
function dispatch(event) {
  if (disposed) return;
  const previous = state;
  const next = reduceApp(state, event);
  if (next === state) return;
  if (event.type === 'LOAD_SUCCEEDED' && event.asset === 'boundaries') layers.setBoundaries(next.assets.boundaries.data);
  state = next;
  render();
  navigate(previous.navigation, state.navigation);
  if (previous.navigation !== state.navigation && state.navigation.kind !== 'overview') ui.revealSelection();
}
async function loadAsset(name) {
  requests.get(name)?.abort();
  const controller = new AbortController();
  requests.set(name, controller);
  const request = state.assets[name].request + 1;
  dispatch({ type: 'LOAD_STARTED', asset: name, request });
  try {
    const data = await (name === 'forecast' ? loadForecast : loadBoundaries)(controller.signal);
    dispatch({ type: 'LOAD_SUCCEEDED', asset: name, request, data });
  } catch (error) {
    if (!controller.signal.aborted) dispatch({ type: 'LOAD_FAILED', asset: name, request, error: error.message });
  }
}

if (import.meta.hot) import.meta.hot.dispose(() => {
  disposed = true;
  for (const controller of requests.values()) controller.abort();
  ui.dispose();
  layers.dispose();
  map.remove();
});

render();
await Promise.all([loadAsset('boundaries'), loadAsset('forecast')]);

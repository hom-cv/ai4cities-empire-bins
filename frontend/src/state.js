import { METRICS, HORIZONS, FORECAST_BREAKS, formatCount, aggregateTracts, indexTracts, lotProperties } from './forecast.js';

const loadingAsset = () => ({ status: 'idle', request: 0, data: null, error: null });
export function createAppState() {
  return {
    metric: 'complaints', horizon: 1, basemap: 'light', navigation: { kind: 'overview' },
    assets: { forecast: loadingAsset(), boundaries: loadingAsset() },
  };
}

// Only this reducer changes app state. Navigation is one tagged value, so a lot
// cannot exist without its parent tract and Back cannot skip a level.
export function reduceApp(state, event) {
  switch (event.type) {
    case 'LOAD_STARTED': {
      const asset = state.assets[event.asset];
      if (!asset || event.request <= asset.request) return state;
      return { ...state, navigation: { kind: 'overview' }, assets: {
        ...state.assets, [event.asset]: { status: 'loading', request: event.request, data: null, error: null },
      } };
    }
    case 'LOAD_SUCCEEDED':
    case 'LOAD_FAILED': {
      const asset = state.assets[event.asset];
      if (!asset || asset.status !== 'loading' || asset.request !== event.request) return state;
      const next = event.type === 'LOAD_SUCCEEDED'
        ? { status: 'ready', request: event.request, data: event.data, error: null }
        : { status: 'error', request: event.request, data: null, error: event.error };
      if (event.type === 'LOAD_SUCCEEDED' && event.asset === 'forecast') next.tractIndex = indexTracts(event.data);
      return { ...state, assets: { ...state.assets, [event.asset]: next } };
    }
    case 'SET_METRIC':
      return Object.hasOwn(METRICS, event.metric) && event.metric !== state.metric ? { ...state, metric: event.metric } : state;
    case 'SET_HORIZON':
      return HORIZONS.includes(event.horizon) && event.horizon !== state.horizon ? { ...state, horizon: event.horizon } : state;
    case 'SET_BASEMAP':
      return ['light', 'dark', 'streets'].includes(event.basemap) && state.basemap !== event.basemap ? { ...state, basemap: event.basemap } : state;
    case 'SELECT_TRACT': {
      if (state.assets.boundaries.status !== 'ready') return state;
      const tract = state.assets.boundaries.data.features.find((feature) => feature.properties.area_id === event.id)?.properties;
      if (!tract || (state.navigation.kind === 'tract' && state.navigation.tract.area_id === event.id)) return state;
      return { ...state, navigation: { kind: 'tract', tract } };
    }
    case 'SELECT_LOT': {
      if (state.navigation.kind === 'overview' || state.assets.forecast.status !== 'ready') return state;
      const asset = state.assets.forecast;
      const row = asset.tractIndex.get(state.navigation.tract.area_id)?.find((r) => r[asset.data.columnIndex.bbl] === event.bbl);
      if (!row || (state.navigation.kind === 'lot' && state.navigation.lot.bbl === event.bbl)) return state;
      return { ...state, navigation: { kind: 'lot', tract: state.navigation.tract, lot: lotProperties(asset.data, row) } };
    }
    case 'BACK':
      if (state.navigation.kind === 'lot') return { ...state, navigation: { kind: 'tract', tract: state.navigation.tract } };
      return state.navigation.kind === 'tract' ? { ...state, navigation: { kind: 'overview' } } : state;
    default: return state;
  }
}

export function canHover(navigation, kind) {
  return kind === 'tract' ? navigation.kind === 'overview' : kind === 'lot' && navigation.kind === 'tract';
}

// Derived compatibility props are never stored or mutated by consumers.
// Cache belongs to this app instance and is invalidated by forecast identity.
export function createViewSelector() {
  let forecastCache = null;
  let aggregates = new Map();
  const empty = new Map();
  return (state) => {
    const asset = state.assets.forecast;
    const forecast = asset.status === 'ready' ? asset.data : null;
    if (forecastCache !== forecast) { forecastCache = forecast; aggregates = new Map(); }
    if (forecast && !aggregates.has(state.horizon)) {
      aggregates.set(state.horizon, aggregateTracts(forecast, asset.tractIndex, state.horizon));
    }
    const navigation = state.navigation;
    const focusedTract = navigation.kind === 'overview' ? null : { kind: 'tract', properties: navigation.tract };
    const selected = navigation.kind === 'lot' ? { kind: 'lot', properties: navigation.lot } : focusedTract;
    const errors = Object.values(state.assets).filter((a) => a.status === 'error').map((a) => a.error);
    const pending = Object.values(state.assets).some((a) => ['idle', 'loading'].includes(a.status));
    const status = pending ? 'Loading map data…' : !forecast ? 'No model forecasts available.'
      : focusedTract ? `${formatCount((asset.tractIndex.get(navigation.tract.area_id) ?? []).length)} lots in this tract.`
        : state.assets.boundaries.status === 'ready' ? 'Select a tract to explore its lots.' : 'Tract boundaries unavailable.';
    return {
      ...state, forecast, focusedTract, selected, tractIndex: asset.tractIndex ?? empty,
      aggregates: aggregates.get(state.horizon) ?? empty, tractBreaks: FORECAST_BREAKS[state.metric],
      isLoading: pending, status: [...errors, status].join(' '), canRetry: errors.length > 0 && !pending,
      backLabel: navigation.kind === 'lot' ? '← Back to tract' : '← Back to full view',
    };
  };
}

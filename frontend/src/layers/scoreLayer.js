import L from 'leaflet';
import { forecastColumn, lotProperties, formatValue, rowsForView, tractColor, tractMapValue } from '../forecast.js';

export function createForecastLayers(map, onSelect) {
  const renderer = L.canvas({ padding: 0.3 });
  let tracts = null;
  let points = L.layerGroup();
  let state = null;

  function drawPoints() {
    map.removeLayer(points);
    points = L.layerGroup();
    if (!state?.forecast || !state.focusedTract) return;
    const bounds = map.getBounds().pad(0.1);
    const columns = state.forecast.columnIndex;
    const valueColumn = columns[forecastColumn(state.metric, state.horizon)];
    for (const row of rowsForView(state)) {
      const latitude = row[columns.latitude], longitude = row[columns.longitude];
      if (latitude < bounds.getSouth() || latitude > bounds.getNorth() ||
          longitude < bounds.getWest() || longitude > bounds.getEast()) continue;
      const properties = lotProperties(state.forecast, row);
      const position = L.latLng(latitude, longitude);
      const value = row[valueColumn];
      const marker = L.circleMarker(position, {
        renderer, radius: map.getZoom() >= 15 ? 5 : 3,
        weight: state.selected?.properties.bbl === properties.bbl ? 2.5 : 0.6,
        color: state.selected?.properties.bbl === properties.bbl ? '#13261f' : '#fff',
        fillColor: tractColor(value, state.tractBreaks), fillOpacity: 0.85,
      });
      const tooltip = document.createElement('span');
      tooltip.textContent = `${properties.address || properties.bbl} · ${formatValue(value, state.metric)}`;
      marker.bindTooltip(tooltip).on('click', () => onSelect({ kind: 'lot', properties }));
      points.addLayer(marker);
    }
    points.addTo(map);
  }
  map.on('moveend', drawPoints);

  return {
    async loadBoundaries() {
      const response = await fetch(`${import.meta.env.BASE_URL}data/areas.geojson`);
      if (!response.ok) throw new Error('Tract boundaries could not be loaded.');
      const data = await response.json();
      // Boundaries contain official labels only; model outputs live in the separate forecast file.
      const features = data.features.map((feature) => ({
        type: 'Feature', geometry: feature.geometry,
        properties: feature.properties,
      }));
      if (!features.every((feature) => /^36\d{9}$/.test(feature.properties.area_id))) {
        throw new Error('Tract file contains invalid geographic IDs.');
      }
      tracts = L.geoJSON({ type: 'FeatureCollection', features }, {
        renderer,
        style: { color: '#46685c', fillColor: '#8a9f96', fillOpacity: 0.12, weight: 1 },
        onEachFeature(feature, layer) {
          const tooltip = document.createElement('span');
          tooltip.textContent = `${feature.properties.name} · click to explore tax lots`;
          layer.bindTooltip(() => {
            const count = state?.tractIndex.get(feature.properties.area_id)?.length;
            const value = tractMapValue(state?.aggregates.get(feature.properties.area_id), state?.metric);
            tooltip.textContent = `${feature.properties.name} · ${formatValue(value, state?.metric ?? 'complaints')} ${state?.metric === 'rats' ? 'mean rat probability' : 'predicted complaints per lot'} · ${count === undefined ? 'No forecast data' : `${count.toLocaleString()} mapped lots`} · click to explore`;
            return tooltip;
          }).on('click', () => onSelect({ kind: 'tract', properties: feature.properties, layer }));
        },
      }).addTo(map);
    },
    render(nextState) {
      state = nextState;
      tracts?.setStyle((feature) => ({
        fillColor: tractColor(tractMapValue(state.aggregates.get(feature.properties.area_id), state.metric), state.tractBreaks),
        fillOpacity: state.focusedTract?.properties.area_id === feature.properties.area_id ? 0.3 : 0.75,
        weight: state.focusedTract?.properties.area_id === feature.properties.area_id
          ? 2.5 : 1,
      }));
      drawPoints();
    },
  };
}

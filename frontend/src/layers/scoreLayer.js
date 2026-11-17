import L from 'leaflet';
import { createHover } from '../map/hover.js';
import { forecastColumn, lotProperties, METRICS, rowsForView, tractColor, tractMapValue } from '../forecast.js';

export function createForecastLayers(map, onSelect) {
  const renderer = L.canvas({ padding: 0.3 });
  let tracts = null;
  let points = L.layerGroup();
  let state = null;

  const hover = createHover(map, () => state);
  const tractLayers = new Map();

  function drawPoints() {
    hover.clear();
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
      hover.bind(marker, 'lot', () => ({
        type: `Tax lot · BBL ${properties.bbl}`, name: properties.address || 'Address unavailable',
        value, label: METRICS[state.metric].hoverLot,
      }));
      marker.on('click', () => onSelect({ kind: 'lot', bbl: properties.bbl }));
      points.addLayer(marker);
    }
    points.addTo(map);
  }
  map.on('moveend', drawPoints);

  return {
    tractBounds(id) { return tractLayers.get(id)?.getBounds(); },
    setBoundaries(data) {
      hover.clear();
      const nextLayers = new Map();
      const nextTracts = L.geoJSON(data, {
        renderer,
        style: { color: '#46685c', fillColor: '#8a9f96', fillOpacity: 0.12, weight: 1 },
        onEachFeature(feature, layer) {
          nextLayers.set(feature.properties.area_id, layer);
          hover.bind(layer, 'tract', () => ({
            type: 'Census tract', name: feature.properties.name,
            value: tractMapValue(state.aggregates.get(feature.properties.area_id), state.metric),
            label: METRICS[state.metric].hoverTract,
          }));
          layer.on('click', () => onSelect({ kind: 'tract', id: feature.properties.area_id }));
        },
      });
      if (tracts) map.removeLayer(tracts);
      tractLayers.clear();
      for (const [id, layer] of nextLayers) tractLayers.set(id, layer);
      tracts = nextTracts.addTo(map);
    },
    dispose() {
      hover.dispose();
      map.off('moveend', drawPoints);
      map.removeLayer(points);
      if (tracts) map.removeLayer(tracts);
      tractLayers.clear();
    },
    render(nextState) {
      hover.clear();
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

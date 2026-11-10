import L from 'leaflet';
import { forecastColumn, lotProperties, formatValue, rowsForView, tractColor, tractMapValue } from '../forecast.js';

export function createForecastLayers(map, onSelect) {
  const renderer = L.canvas({ padding: 0.3 });
  let tracts = null;
  let points = L.layerGroup();
  let state = null;

  const tooltip = L.tooltip({ className: 'map-hover', direction: 'top', offset: [0, -8], opacity: 1 });
  let hoveredLayer = null;
  let hoverStyle = null;

  function clearHover() {
    if (hoveredLayer && hoverStyle) hoveredLayer.setStyle(hoverStyle);
    hoverStyle = null;
    hoveredLayer = null;
    tooltip.remove();
  }

  function hoverCard(type, name, value, metricLabel) {
    const card = document.createElement('div');
    for (const [className, text] of [
      ['map-hover-type', type], ['map-hover-name', name],
      ['map-hover-value', `${formatValue(value, state.metric)} · ${metricLabel}`],
    ]) {
      const line = document.createElement('div');
      line.className = className;
      line.textContent = text;
      card.append(line);
    }
    return card;
  }

  function addHover(layer, enabled, content) {
    layer.on('mouseover', (event) => {
      clearHover();
      if (!enabled() || event.originalEvent?.pointerType === 'touch') return;
      hoveredLayer = layer;
      hoverStyle = { color: layer.options.color, weight: layer.options.weight };
      if (layer.getRadius) hoverStyle.radius = layer.getRadius();
      layer.setStyle({
        color: document.body.classList.contains('basemap-dark') ? '#b4e6d6' : '#194e43',
        weight: 2.5,
        ...(layer.getRadius ? { radius: layer.getRadius() + 2 } : {}),
      });
      tooltip.setLatLng(event.latlng).setContent(content()).addTo(map);
    });
    layer.on('mouseout', () => { if (hoveredLayer === layer) clearHover(); });
    layer.on('click remove', clearHover);
  }
  map.on('movestart zoomstart', clearHover);

  function drawPoints() {
    clearHover();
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
      addHover(marker, () => !!state?.focusedTract && state.selected?.kind !== 'lot',
        () => hoverCard(`Tax lot · BBL ${properties.bbl}`, properties.address || 'Address unavailable', value,
          state.metric === 'rats' ? 'rat probability' : 'predicted complaints'));
      marker.on('click', () => onSelect({ kind: 'lot', properties }));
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
          addHover(layer, () => !!state && !state.focusedTract, () => {
            const value = tractMapValue(state.aggregates.get(feature.properties.area_id), state.metric);
            return hoverCard('Census tract', feature.properties.name, value,
              state.metric === 'rats' ? 'mean rat probability' : 'complaints per lot');
          });
          layer.on('click', () => onSelect({ kind: 'tract', properties: feature.properties, layer }));
        },
      }).addTo(map);
    },
    render(nextState) {
      clearHover();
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

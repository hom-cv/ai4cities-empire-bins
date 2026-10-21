import L from 'leaflet';

// Template layer: copy this file to start a new layer.
export default {
  id: 'example-points',
  name: 'Example points',
  visible: true,
  async create() {
    const res = await fetch(`${import.meta.env.BASE_URL}data/example.geojson`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    return L.geoJSON(data, {
      pointToLayer: (_feature, latlng) =>
        L.circleMarker(latlng, {
          radius: 8,
          color: '#ffffff',
          weight: 2.5,
          fillColor: '#194e43',
          fillOpacity: 1,
          className: 'point-marker',
        }),
      onEachFeature: (feature, layer) =>
        layer.bindPopup(
          `<div class="popup-eyebrow">Example site</div>
           <div class="popup-title">${feature.properties.name}</div>`,
          { maxWidth: 260 }
        ),
    });
  },
};
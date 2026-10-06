import L from 'leaflet';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';

// Vite breaks Leaflet's default marker image paths; point them at the bundled files.
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({ iconUrl: markerIcon, iconRetinaUrl: markerIcon2x, shadowUrl: markerShadow });

// NYC map center and bounds
const NYC_CENTER = [40.7128, -73.95];
const NYC_BOUNDS = L.latLngBounds([40.45, -74.3], [40.95, -73.65]);

// Initialize the Leaflet map and return the map and layer control objects
export function initMap(containerId) {
  const map = L.map(containerId, {
    center: NYC_CENTER,
    zoom: 11,
    minZoom: 10,
    maxBounds: NYC_BOUNDS.pad(0.2),
  });

  // Basemap (OpenStreetMap needs no API key; fine for development)
  const streets = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19,
  }).addTo(map);

  // Add a scale control to the map, showing only imperial units
  L.control.scale({ imperial: true, metric: false }).addTo(map);

  // Add a layer control to the map, allowing users to switch between the light and streets basemaps
  const layerControl = L.control
    .layers({ Streets: streets }, {}, { collapsed: false })
    .addTo(map);

  // Return the map and layer control objects for use in other parts of the application
  return { map, layerControl };
}
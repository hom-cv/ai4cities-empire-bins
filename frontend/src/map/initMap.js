import './map.css';
import L from 'leaflet';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';

// Vite breaks Leaflet's default marker image paths; point them at the bundled files.
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({ iconUrl: markerIcon, iconRetinaUrl: markerIcon2x, shadowUrl: markerShadow });

const NYC_CENTER = [40.7128, -73.95];
const NYC_BOUNDS = L.latLngBounds([40.45, -74.3], [40.95, -73.65]);

// Request native detail at close zooms; Retina uses the next tile level.
function streetBasemap(className) {
  return L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxNativeZoom: 19,
    maxZoom: 19,
    detectRetina: true,
    className,
  });
}

export function initMap(containerId, onBasemapChange = () => {}) {
  const map = L.map(containerId, {
    center: NYC_CENTER,
    zoom: 11,
    minZoom: 10,
    maxZoom: 18,
    maxBounds: NYC_BOUNDS.pad(0.2),
    zoomControl: false,
    zoomSnap: 0.5,
    wheelDebounceTime: 16,
  });

  const light = streetBasemap('basemap-light-tiles').addTo(map);
  const dark = streetBasemap('basemap-dark-tiles');
  const streets = streetBasemap('basemap-street-tiles');

  // Add zoom and scale controls to the bottom right, so they don't overlap the sidebar.
  L.control.zoom({ position: 'bottomright' }).addTo(map);
  L.control.scale({ imperial: true, metric: false, position: 'bottomright' }).addTo(map);

  // Add the layer control to switch between basemaps.
  const layerControl = L.control
    .layers({ Light: light, Dark: dark, Streets: streets }, {}, { collapsed: window.innerWidth < 720, position: 'topright' })
    .addTo(map);

  // Tag the page so CSS can switch the glass panels to dark mode.
  map.on('baselayerchange', (e) => onBasemapChange(e.layer === dark ? 'dark' : e.layer === streets ? 'streets' : 'light'));

  return { map, layerControl };
}
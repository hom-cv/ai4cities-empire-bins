import L from 'leaflet';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';

// Vite breaks Leaflet's default marker image paths; point them at the bundled files.
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({ iconUrl: markerIcon, iconRetinaUrl: markerIcon2x, shadowUrl: markerShadow });

const NYC_CENTER = [40.7128, -73.95];
const NYC_BOUNDS = L.latLngBounds([40.45, -74.3], [40.95, -73.65]);

// ESRI basemaps are free to use for non-commercial purposes, but they don't allow attribution-free tiles like OSM does. So we use them only for the muted basemap + labels, and use OSM for the "Streets" option.
const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services';
const ESRI_ATTR = 'Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors';

// Muted basemap + labels on top, so our data layers sit between them and stay readable.
function canvasBasemap(base, labels) {
  return L.layerGroup([
    L.tileLayer(`${ESRI}/Canvas/${base}/MapServer/tile/{z}/{y}/{x}`, { attribution: ESRI_ATTR, maxZoom: 16 }),
    L.tileLayer(`${ESRI}/Canvas/${labels}/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 16, pane: 'labels' }),
  ]);
}

export function initMap(containerId) {
  const map = L.map(containerId, {
    center: NYC_CENTER,
    zoom: 11,
    minZoom: 10,
    maxZoom: 18,
    maxBounds: NYC_BOUNDS.pad(0.2),
    zoomControl: false,
    zoomSnap: 0.5,
  });

  // Labels pane above data layers (overlayPane is 400) but below popups.
  map.createPane('labels');
  map.getPane('labels').style.zIndex = 450;
  map.getPane('labels').style.pointerEvents = 'none';

  const light = canvasBasemap('World_Light_Gray_Base', 'World_Light_Gray_Reference').addTo(map);
  const dark = canvasBasemap('World_Dark_Gray_Base', 'World_Dark_Gray_Reference');
  const streets = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap contributors',
    maxZoom: 19,
  });

  // Add zoom and scale controls to the bottom right, so they don't overlap the sidebar.
  L.control.zoom({ position: 'bottomright' }).addTo(map);
  L.control.scale({ imperial: true, metric: false, position: 'bottomright' }).addTo(map);

  // Add the layer control to switch between basemaps.
  const layerControl = L.control
    .layers({ Light: light, Dark: dark, Streets: streets }, {}, { collapsed: window.innerWidth < 720, position: 'topright' })
    .addTo(map);

  // Tag the page so CSS can switch the glass panels to dark mode.
  map.on('baselayerchange', (e) => document.body.classList.toggle('basemap-dark', e.layer === dark));

  return { map, layerControl };
}
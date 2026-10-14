import 'leaflet/dist/leaflet.css';
import './style.css';
import { initMap } from './map/initMap.js';
import { initSidebar } from './ui/sidebar.js';
import layers from './layers/index.js';


//Leaflet map
const { map, layerControl } = initMap('map');
initSidebar(document.getElementById('sidebar'));

// Load every registered layer so one failing layer doesn't break the others
for (const def of layers) {
  try {
    const layer = await def.create(map);
    layerControl.addOverlay(layer, def.name);
    if (def.visible) layer.addTo(map);
  } catch (err) {
    console.error(`Layer "${def.id}" failed to load:`, err);
  }
}
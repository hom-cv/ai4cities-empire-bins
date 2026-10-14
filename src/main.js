import 'leaflet/dist/leaflet.css';
import './style.css';
import { initMap } from './map/initMap.js';
import { initSidebar } from './ui/sidebar.js';
import { initLegend } from './ui/legend.js';
import layers from './layers/index.js';

const { map, layerControl } = initMap('map');
initSidebar(document.getElementById('sidebar'));
initLegend(document.getElementById('legend'));

// Load every registered layer. One failing layer doesn't break the others.
for (const def of layers) {
  try {
    const layer = await def.create(map);
    layerControl.addOverlay(layer, def.name);
    if (def.visible) layer.addTo(map);
  } catch (err) {
    console.error(`Layer "${def.id}" failed to load:`, err);
  }
}
import './hover.css';
import L from 'leaflet';
import { canHover } from '../state.js';
import { formatValue } from '../forecast.js';

// Local interaction lifecycle: idle -> hovered -> idle, or moving -> idle.
// One active record owns both the tooltip and the style it must restore.
export function createHover(map, getView) {
  const tooltip = L.tooltip({ className: 'map-hover', direction: 'top', offset: [0, -8], opacity: 1 });
  let interaction = { kind: 'idle' };
  let disposed = false;

  function clear() {
    if (interaction.kind === 'hovered') interaction.layer.setStyle(interaction.style);
    interaction = { kind: interaction.kind === 'moving' ? 'moving' : 'idle' };
    tooltip.remove();
  }
  function startMove() { clear(); interaction = { kind: 'moving' }; }
  function endMove() { interaction = { kind: 'idle' }; }
  map.on('movestart zoomstart', startMove);
  map.on('moveend', endMove);

  return {
    clear,
    bind(layer, kind, describe) {
      layer.on('mouseover', (event) => {
        clear();
        const view = getView();
        if (disposed || interaction.kind === 'moving' || !view || !canHover(view.navigation, kind) || event.originalEvent?.pointerType === 'touch') return;
        const style = { color: layer.options.color, weight: layer.options.weight };
        if (layer.getRadius) style.radius = layer.getRadius();
        interaction = { kind: 'hovered', layer, style };
        layer.setStyle({ color: view.basemap === 'dark' ? '#b4e6d6' : '#194e43', weight: 2.5,
          ...(layer.getRadius ? { radius: style.radius + 2 } : {}) });
        const { type, name, value, label } = describe();
        const card = document.createElement('div');
        for (const [className, text] of [
          ['map-hover-type', type], ['map-hover-name', name],
          ['map-hover-value', `${formatValue(value, view.metric)} · ${label}`],
        ]) {
          const line = document.createElement('div');
          line.className = className;
          line.textContent = text;
          card.append(line);
        }
        tooltip.setLatLng(event.latlng).setContent(card).addTo(map);
      });
      layer.on('mouseout remove', () => { if (interaction.kind === 'hovered' && interaction.layer === layer) clear(); });
      layer.on('click', clear);
    },
    dispose() {
      clear(); disposed = true;
      map.off('movestart zoomstart', startMove);
      map.off('moveend', endMove);
    },
  };
}

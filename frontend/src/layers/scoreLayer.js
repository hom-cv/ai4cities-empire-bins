import L from 'leaflet';
import { getWeights, onWeightsChange } from '../state.js';
import { setLegendNote } from '../ui/legend.js';

// Reads public/data/areas.geojson (format: docs/frontend-data.md) and colors each area
// by its weighted priority score. Recolors whenever the sliders move.

// Same colors and stops as the legend ramp in style.css.
const STOPS = [
  [0, [243, 236, 210]],
  [0.4, [224, 169, 46]],
  [0.7, [63, 143, 122]],
  [1, [25, 78, 67]],
];

function colorFor(t) {
  for (let i = 1; i < STOPS.length; i++) {
    const [t1, c1] = STOPS[i];
    const [t0, c0] = STOPS[i - 1];
    if (t <= t1) {
      const k = (t - t0) / (t1 - t0);
      const rgb = c0.map((v, j) => Math.round(v + (c1[j] - v) * k));
      return `rgb(${rgb.join(',')})`;
    }
  }
  return 'rgb(25,78,67)';
}

// Weighted average of the three 0-1 components. Weights are 0-100 from the sliders.
export function score(p, w) {
  const total = w.need + w.pressure + w.feasibility;
  if (!total) return 0;
  return (w.need * p.need + w.pressure * p.pressure + w.feasibility * p.feasibility) / total;
}

// Color by rank, not raw score: averages bunch up near the middle, ranks use the whole ramp.
function rescore(features, w) {
  for (const f of features) f.properties._score = score(f.properties, w);
  const sorted = [...features].sort((a, b) => a.properties._score - b.properties._score);
  const n = Math.max(sorted.length - 1, 1);
  sorted.forEach((f, i) => {
    f.properties._pct = i / n;
  });
}

const pctLabel = (pct) => (pct >= 0.5 ? `Top ${Math.max(1, Math.round((1 - pct) * 100))}%` : `Bottom ${Math.round(pct * 100) + 1}%`);

export default {
  id: 'priority-score',
  name: 'Priority score',
  visible: true,
  async create(map) {
    const res = await fetch(`${import.meta.env.BASE_URL}data/areas.geojson`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const meta = data.meta || {};

    setLegendNote(meta.mock ? 'Mock data: fake numbers for development' : `Data through ${meta.as_of_month ?? 'latest month'}`);

    rescore(data.features, getWeights());

    const style = (f) => ({
      fillColor: colorFor(f.properties._pct),
      fillOpacity: 0.72,
      color: '#ffffff',
      weight: 0.6,
    });

    let selected = null;
    const layer = L.geoJSON(data, {
      renderer: L.canvas({ padding: 0.3 }),
      style,
      onEachFeature: (feature, lyr) => {
        lyr.bindTooltip(
          () => `<b>${feature.properties.name}</b><br>${pctLabel(feature.properties._pct)} · score ${feature.properties._score.toFixed(2)}`,
          { sticky: true, className: 'area-tooltip' }
        );
        lyr.on('mouseover', () => lyr.setStyle({ weight: 2, color: '#13261f' }));
        lyr.on('mouseout', () => lyr !== selected && layer.resetStyle(lyr));
        lyr.on('click', () => {
          if (selected) layer.resetStyle(selected);
          selected = lyr;
          lyr.setStyle({ weight: 2.5, color: '#13261f' });
          // The "why this area" panel (next step) listens for this.
          window.dispatchEvent(new CustomEvent('area-select', { detail: { ...feature.properties } }));
        });
      },
    });

    onWeightsChange((w) => {
      rescore(data.features, w);
      layer.setStyle(style);
      if (selected) selected.setStyle({ weight: 2.5, color: '#13261f' });
    });

    return layer;
  },
};
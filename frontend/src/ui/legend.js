import { tractColor } from '../forecast.js';

export function renderLegend(el, { metric, tractBreaks, forecast }) {
  el.replaceChildren();
  const title = document.createElement('div');
  title.className = 'legend-title';
  title.textContent = metric === 'rats' ? 'Rat probability · tracts & lots' : 'Predicted complaints per lot';
  el.append(title);
  const note = document.createElement('p');
  note.className = 'hint';
  function addBands(container, breaks) {
    const bands = document.createElement('div');
    bands.className = 'tract-bands';
    const cuts = [...breaks, metric === 'rats' ? 1 : Infinity];
    for (let i = 0; i < cuts.length; i++) {
      const row = document.createElement('div');
      const swatch = document.createElement('span');
      swatch.style.background = tractColor(i ? cuts[i - 1] + Number.EPSILON : 0, breaks);
      const label = document.createElement('span');
      const number = (value) => value.toLocaleString(undefined, { maximumSignificantDigits: 4 });
      const value = (v) => metric === 'rats' ? `${number(v * 100)}%` : number(v);
      label.textContent = !Number.isFinite(cuts[i]) ? `> ${value(cuts[i - 1])}`
        : i ? `> ${value(cuts[i - 1])} – ${value(cuts[i])}` : `0 – ${value(cuts[i])}`;
      row.append(swatch, label);
      bands.append(row);
    }
    container.append(bands);
  }
  if (forecast) {
    addBands(el, tractBreaks);
    note.textContent = 'Forecast ranges, fixed across months · tracts show lot averages · gray = unavailable';
  } else {
    note.textContent = 'No model predictions loaded.';
  }
  el.append(note);
}

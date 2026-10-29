// Map legend. The scoring layer can call setLegendNote() to explain what is shown.
export function initLegend(el) {
  el.innerHTML = `
    <div class="legend-title">Recommendation score</div>
    <div class="legend-ramp" aria-hidden="true"></div>
    <div class="legend-scale"><span>Lower priority</span><span>Higher priority</span></div>
    <div class="legend-note" id="legend-note">Showing example data</div>
  `;
}

export function setLegendNote(text) {
  const note = document.getElementById('legend-note');
  if (note) note.textContent = text;
}
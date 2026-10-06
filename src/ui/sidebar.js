// Weight sliders for the three score components. Other features listen with:
// window.addEventListener('weights-change', (e) => console.log(e.detail));
// The weights are normalized to sum to 1, so the actual values don't matter as long as they are non-negative.
const WEIGHTS = [
  { key: 'need', label: 'Sanitation need' },
  { key: 'pressure', label: 'Waste pressure' },
  { key: 'feasibility', label: 'Deployment feasibility' },
];

// Initialize the sidebar with weight sliders and dispatch a weights-change event on input
export function initSidebar(el) {
  el.innerHTML = `
    <h1>Empire Bin Planning</h1>
    <p class="subtitle">Adjust how much each factor counts.</p>
    ${WEIGHTS.map(
      (w) => `
      <label class="slider">
        <span>${w.label} <b id="v-${w.key}">50</b></span>
        <input type="range" id="w-${w.key}" min="0" max="100" value="50" />
      </label>`
    ).join('')}
  `;
  // Read the current weights from the sliders
  const read = () =>
    Object.fromEntries(
      WEIGHTS.map((w) => [w.key, Number(el.querySelector(`#w-${w.key}`).value)])
    );
  
  // Dispatch an initial weights-change event so other features can initialize themselves
  el.addEventListener('input', () => {
    const weights = read();
    WEIGHTS.forEach((w) => {
      el.querySelector(`#v-${w.key}`).textContent = weights[w.key];
    });
    window.dispatchEvent(new CustomEvent('weights-change', { detail: weights }));
  });
}
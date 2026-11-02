// Weight sliders for the three score components. Other features listen with:
// window.addEventListener('weights-change', (e) => console.log(e.detail));
// e.detail = { need, pressure, feasibility }, each 0-100.

const WEIGHTS = [
  { key: 'need', label: 'Sanitation need', hint: 'Bags on the street, rats, 311 complaints', color: '#194e43' },
  { key: 'pressure', label: 'Waste pressure', hint: 'Households served and trash produced', color: '#3f8f7a' },
  { key: 'feasibility', label: 'Can a bin fit?', hint: 'Curb space, eligibility, truck access', color: '#e0a92e' },
];

const PRESETS = {
  Balanced: { need: 50, pressure: 50, feasibility: 50 },
  'Need first': { need: 85, pressure: 45, feasibility: 25 },
  'Quick wins': { need: 40, pressure: 35, feasibility: 85 },
};

export function initSidebar(el) {
  el.innerHTML = `
    <header class="brand">
      <div class="eyebrow">AI4C · Cornell Urban Digital Twin</div>
      <h1>Empire Bin Planning</h1>
      <p>Where sealed curbside bins could help New York most.</p>
    </header>

    <section class="section">
      <div class="section-head">
        <h2>Set priorities</h2>
        <button type="button" class="link-btn" data-preset="Balanced">Reset</button>
      </div>
      <div class="presets" role="group" aria-label="Priority presets">
        ${Object.keys(PRESETS)
          .map((p) => `<button type="button" class="chip" data-preset="${p}">${p}</button>`)
          .join('')}
      </div>

      ${WEIGHTS.map(
        (w) => `
        <div class="weight" style="--c:${w.color}">
          <div class="weight-row">
            <label for="w-${w.key}">${w.label}</label>
            <output id="v-${w.key}" for="w-${w.key}">50</output>
          </div>
          <input id="w-${w.key}" type="range" min="0" max="100" step="5" value="50" />
          <div class="hint">${w.hint}</div>
        </div>`
      ).join('')}

      <div class="mix" aria-hidden="true">
        ${WEIGHTS.map((w) => `<span id="mix-${w.key}" style="background:${w.color}"></span>`).join('')}
      </div>
      <p class="mix-caption" id="mix-caption"></p>
    </section>
  `;

  const inputs = Object.fromEntries(WEIGHTS.map((w) => [w.key, el.querySelector(`#w-${w.key}`)]));
  const read = () => Object.fromEntries(WEIGHTS.map((w) => [w.key, Number(inputs[w.key].value)]));

  function render() {
    const vals = read();
    const total = Object.values(vals).reduce((a, b) => a + b, 0) || 1;
    for (const w of WEIGHTS) {
      inputs[w.key].style.setProperty('--fill', `${vals[w.key]}%`);
      el.querySelector(`#v-${w.key}`).textContent = vals[w.key];
      el.querySelector(`#mix-${w.key}`).style.flexGrow = vals[w.key];
    }
    el.querySelector('#mix-caption').textContent = WEIGHTS.map(
      (w) => `${w.label.replace('?', '')} ${Math.round((vals[w.key] / total) * 100)}%`
    ).join(' · ');

    // Highlight the preset that matches the current sliders, if any.
    for (const chip of el.querySelectorAll('.chip')) {
      const p = PRESETS[chip.dataset.preset];
      chip.classList.toggle('active', WEIGHTS.every((w) => p[w.key] === vals[w.key]));
    }
    window.dispatchEvent(new CustomEvent('weights-change', { detail: vals }));
  }

  el.addEventListener('input', (e) => {
    if (e.target.type === 'range') render();
  });
  el.addEventListener('click', (e) => {
    const name = e.target.closest('[data-preset]')?.dataset.preset;
    if (!name) return;
    for (const w of WEIGHTS) inputs[w.key].value = PRESETS[name][w.key];
    render();
  });

  render();
}
// Shared app state. Anything that needs the current slider weights reads them here,
// so a layer that loads after the sidebar still starts with the right values.
const weights = { need: 50, pressure: 50, feasibility: 50 };

export const getWeights = () => ({ ...weights });

export function setWeights(next) {
  Object.assign(weights, next);
  // Same event as before, so existing listeners keep working.
  window.dispatchEvent(new CustomEvent('weights-change', { detail: getWeights() }));
}

export function onWeightsChange(fn) {
  window.addEventListener('weights-change', (e) => fn(e.detail));
}
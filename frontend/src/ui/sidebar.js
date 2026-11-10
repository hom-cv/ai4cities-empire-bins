import { formatValue, targetMonth, valueFor, lotProperties, tractMapValue } from '../forecast.js';

const count = (n) => n.toLocaleString();

function paragraph(container, text, className) {
  const el = document.createElement('p');
  el.textContent = text;
  if (className) el.className = className;
  container.append(el);
}

function heading(container, text) {
  const el = document.createElement('h2');
  el.textContent = text;
  container.append(el);
}

function facts(container, entries) {
  const dl = document.createElement('dl');
  dl.className = 'facts';
  for (const [label, value] of entries) {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value ?? 'Unavailable';
    dl.append(dt, dd);
  }
  container.append(dl);
}

function disclosure(container, label) {
  const section = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = label;
  section.append(summary);
  container.append(section);
  return section;
}

export function initSidebar(el, { onChange, onBackToTracts, onSelectLot }) {
  el.innerHTML = `
    <header class="brand">
      <div class="eyebrow">AI4C · Decision support</div>
      <h1>Empire Bin Planning</h1>
    </header>
    <section class="section">
      <label class="field">Forecast
        <select id="metric">
          <option value="complaints">Core sanitation complaints</option>
          <option value="rats">Rat activity probability</option>
        </select>
      </label>
      <label class="field">Forecast horizon
        <select id="horizon">
          <option value="1">Next month</option>
          <option value="2">In 2 months</option>
          <option value="3">In 3 months</option>
        </select>
      </label>
      <button id="back-tracts" type="button" class="chip" hidden>← Back to tracts</button>
      <p id="period" class="hint"></p>
      <p id="status" role="status">Loading map data…</p>
    </section>
    <section class="section" id="details" aria-live="polite"></section>
    <details class="section">
      <summary>Methods & limitations</summary>
      <p class="hint">Tract shading shows average complaints per lot; details also show the total. Rat probability is the equal-weight average of lot probabilities, not the chance of any activity in a tract. Missing predictions are excluded; coverage counts mapped lots in this run.</p>
      <p class="hint">Dots represent tax lots, which may have several buildings or be vacant. Rat forecasts reflect initial inspections and their coverage.</p>
      <p class="hint">Colors use fixed forecast ranges across months and map levels, not validated risk categories. Complaint averages are per tax lot, not per resident. Selected tracts fade to reveal dots.</p>
      <p class="hint">Forecasts do not measure bin effectiveness, site eligibility, or prediction uncertainty.</p>
    </details>
    <details class="section">
      <summary>Model & data</summary>
      <div id="provenance" class="hint">No model run loaded.</div>
      <div id="validation" class="hint"></div>
    </details>`;

  el.querySelector('#back-tracts').onclick = onBackToTracts;
  el.addEventListener('change', (event) => {
    const { id, value } = event.target;
    if (id === 'metric') onChange({ metric: value });
    if (id === 'horizon') onChange({ horizon: Number(value) });
  });

  function renderDetails({ selected, forecast, tractIndex, aggregates, metric, horizon }) {
    const details = el.querySelector('#details');
    details.replaceChildren();
    if (!selected) {
      details.hidden = true;
      return;
    }
    details.hidden = false;
    const p = selected.properties;
    if (selected.kind === 'tract') {
      heading(details, p.name || `Tract ${p.area_id}`);
      paragraph(details, p.neighborhood || p.borough || "");
      const lots = (tractIndex.get(p.area_id) ?? []).map((row) => ({ properties: lotProperties(forecast, row) }));
      const available = lots.filter((f) => valueFor(f.properties, metric, horizon) !== null);
      const summary = aggregates.get(p.area_id);
      const coverage = (metric) => summary ? `${count(summary[metric].count)} / ${count(summary.lots)} mapped lots` : 'No mapped lots';
      facts(details, [
        ['Complaints per lot (map)', formatValue(tractMapValue(summary, 'complaints'), 'complaints')],
        ['Total predicted complaints', formatValue(summary?.complaints.value ?? null, 'complaints')],
        ['Complaint coverage', coverage('complaints')],
        ['Average rat probability', formatValue(summary?.rats.value ?? null, 'rats')],
        ['Rat forecast coverage', coverage('rats')],
      ]);

      if (!lots.length) return;
      const ranking = disclosure(details, 'Top 10 lots by selected forecast');
      const list = document.createElement('ol');
      list.className = 'lot-list';
      const ranked = [...available].sort((a, b) =>
        valueFor(b.properties, metric, horizon) - valueFor(a.properties, metric, horizon));
      for (const feature of ranked.slice(0, 10)) {
        const item = document.createElement('li');
        const button = document.createElement('button');
        button.className = 'link-btn';
        button.textContent = `${feature.properties.address || feature.properties.bbl}: ${formatValue(valueFor(feature.properties, metric, horizon), metric)}`;
        button.onclick = () => onSelectLot(feature);
        item.append(button);
        list.append(item);
      }
      ranking.append(list);
      return;
    }
    heading(details, p.address || `Tax lot ${p.bbl}`);
    facts(details, [
      ['Tax lot (BBL)', p.bbl], ['Residential units', p.res_units],
      ['Predicted core complaints', formatValue(valueFor(p, 'complaints', horizon), 'complaints')],
      ['Predicted rat activity', formatValue(valueFor(p, 'rats', horizon), 'rats')],
    ]);
    const context = disclosure(details, 'Observed context · prior 12 months');
    facts(context, [
      ['Census tract', p.tract_id],
      ['Core complaints, prior 12 months', p.sr_core_count_12m],
      ['Initial inspections, prior 12 months', p.rod_initial_count_12m],
      ['Rat activity among those inspections', formatValue(p.rod_initial_active_rate_12m ?? null, 'rats')],
    ]);
    paragraph(context, 'Includes the model origin month. Missing inspections mean unknown activity. Historical context does not explain model predictions.', 'hint');
  }

  function renderValidation({ forecast, metric, horizon }) {
    const container = el.querySelector('#validation');
    container.replaceChildren();
    if (!forecast) return;
    const task = metric === 'rats' ? 'rodent' : 'complaint';
    const row = forecast.meta.evaluation?.find((r) => r.task === task && r.horizon === horizon);
    heading(container, forecast.meta.evaluation_origin === forecast.meta.predict_month
      ? 'Held-out evaluation' : 'Historical held-out evaluation');
    paragraph(container, `Outcome month: ${targetMonth(forecast.meta.evaluation_origin, horizon)}`);
    if (!row) {
      paragraph(container, 'No evaluation results supplied for this output and horizon.');
      return;
    }
    const errors = metric === 'rats'
      ? [['Brier score', row.brier?.toFixed(3)], ['ROC AUC', row.roc_auc?.toFixed(3)]]
      : [['MAE (complaints)', row.mae?.toFixed(3)], ['RMSE (complaints)', row.rmse?.toFixed(3)]];
    facts(container, [
      ['Observed labels', count(row.n_rows)], ['Label coverage', `${(row.coverage * 100).toFixed(2)}%`], ...errors,
    ]);
    paragraph(container, metric === 'rats'
      ? 'Evaluation includes only lots with observed initial inspections. Sparse, selected inspection coverage limits generalization. Calibration and geographic robustness require review.'
      : 'Average errors can be dominated by zero-complaint lots. These errors alone do not validate placement decisions.');
  }

  return {
    render(state) {
      el.querySelector('#period').textContent = targetMonth(state.forecast?.meta.predict_month, state.horizon);
      el.querySelector('#status').textContent = state.status;
      el.querySelector('#back-tracts').hidden = !state.focusedTract;
      el.querySelector('#back-tracts').textContent = state.selected?.kind === 'lot' ? '← Back to tract' : '← Back to full view';
      renderDetails(state);
      renderValidation(state);
    },
    revealSelection() {
      el.querySelector('#details').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    },
    setProvenance(meta) {
      const container = el.querySelector('#provenance');
      container.replaceChildren();
      facts(container, [
        ['Run', meta.run_label], ['Origin month', meta.predict_month], ['Exported', meta.generated],
        ['Input prediction rows', meta.input_rows], ['Unmapped rows', meta.unmapped_rows],
        ['Training cohort limit', meta.training_max_lots ?? 'All available lots'],
        ['Rows without tract match', meta.unmatched_tract_rows],
        ['Model classes', meta.model_classes?.join(', ') || 'Not supplied'],
        ['Training origins', meta.train_window ? `${meta.train_window[0]} to ${meta.train_window[1]}` : 'Not supplied'],
        ['Training labels through', meta.train_window?.[2] || 'Not supplied'],
      ]);
      paragraph(container, meta.max_lots
        ? `Sampled run: ${count(meta.max_lots)} tax lots, not citywide coverage.`
        : 'Full input cohort; check unmapped rows above.');
    },
  };
}

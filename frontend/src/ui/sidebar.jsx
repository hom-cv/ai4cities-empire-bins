import React from 'react';
import { createRoot } from 'react-dom/client';
import Accordion from '@mui/material/Accordion';
import AccordionDetails from '@mui/material/AccordionDetails';
import AccordionSummary from '@mui/material/AccordionSummary';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import FormControl from '@mui/material/FormControl';
import InputLabel from '@mui/material/InputLabel';
import MenuItem from '@mui/material/MenuItem';
import Select from '@mui/material/Select';
import Typography from '@mui/material/Typography';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import { formatValue, targetMonth, valueFor, lotProperties, tractMapValue } from '../forecast.js';

const count = (n) => n.toLocaleString();
const themes = Object.fromEntries(['light', 'dark'].map((mode) => [mode, createTheme({
  palette: { mode, primary: { main: mode === 'dark' ? '#7fd1b9' : '#194e43' } },
  typography: { fontFamily: '"Noto Sans", system-ui, sans-serif', fontSize: 13 },
  shape: { borderRadius: 10 },
  components: {
    MuiAccordion: { defaultProps: { disableGutters: true, elevation: 0 }, styleOverrides: {
      root: {
        background: 'transparent', backgroundImage: 'none', margin: 0,
        '&.Mui-expanded': { margin: 0 },
        '&.section, &.section.Mui-expanded': { margin: '20px 0 0' },
        '&:before': { display: 'none' },
      },
    } },
    MuiAccordionSummary: { styleOverrides: { root: { padding: 0, minHeight: 44 }, content: { margin: '10px 0' } } },
    MuiAccordionDetails: { styleOverrides: { root: { padding: '0 0 12px' } } },
    MuiButton: { styleOverrides: { root: { textTransform: 'none' } } },
  },
})]));

function Facts({ entries }) {
  return <dl className="facts">{entries.map(([label, value]) => <React.Fragment key={label}>
    <dt>{label}</dt><dd>{value ?? 'Unavailable'}</dd>
  </React.Fragment>)}</dl>;
}
function Note({ children }) { return <p className="hint">{children}</p>; }
function Disclosure({ title, children, className }) {
  return <Accordion className={className}>
    <AccordionSummary expandIcon={<span aria-hidden="true">⌄</span>}>
      <Typography variant="body2" fontWeight={600}>{title}</Typography>
    </AccordionSummary>
    <AccordionDetails>{children}</AccordionDetails>
  </Accordion>;
}

function Selection({ state, onSelectLot }) {
  const { selected, forecast, tractIndex, aggregates, metric, horizon } = state;
  if (!selected) return null;
  const p = selected.properties;
  if (selected.kind === 'tract') {
    const lots = (tractIndex.get(p.area_id) ?? []).map((row) => lotProperties(forecast, row));
    const summary = aggregates.get(p.area_id);
    const coverage = (m) => summary ? `${count(summary[m].count)} / ${count(summary.lots)} mapped lots` : 'No mapped lots';
    const ranked = lots.filter((lot) => valueFor(lot, metric, horizon) !== null)
      .sort((a, b) => valueFor(b, metric, horizon) - valueFor(a, metric, horizon)).slice(0, 10);
    return <>
      <h2>{p.name || `Tract ${p.area_id}`}</h2>
      <p>{p.neighborhood || p.borough}</p>
      <Facts entries={[
        ['Complaints per lot (map)', formatValue(tractMapValue(summary, 'complaints'), 'complaints')],
        ['Total predicted complaints', formatValue(summary?.complaints.value ?? null, 'complaints')],
        ['Complaint coverage', coverage('complaints')],
        ['Average rat probability', formatValue(summary?.rats.value ?? null, 'rats')],
        ['Rat forecast coverage', coverage('rats')],
      ]} />
      {!!ranked.length && <Disclosure title="Top 10 lots by selected forecast">
        <ol className="lot-list">{ranked.map((lot) => <li key={lot.bbl}>
          <Button size="small" onClick={() => onSelectLot({ properties: lot })}
            sx={{ textAlign: 'left', justifyContent: 'flex-start', padding: 0 }}>
            {lot.address || lot.bbl}: {formatValue(valueFor(lot, metric, horizon), metric)}
          </Button>
        </li>)}</ol>
      </Disclosure>}
    </>;
  }
  return <>
    <h2>{p.address || `Tax lot ${p.bbl}`}</h2>
    <Facts entries={[
      ['Tax lot (BBL)', p.bbl], ['Residential units', p.res_units],
      ['Predicted core complaints', formatValue(valueFor(p, 'complaints', horizon), 'complaints')],
      ['Predicted rat activity', formatValue(valueFor(p, 'rats', horizon), 'rats')],
    ]} />
    <Disclosure title="Observed context · prior 12 months">
      <Facts entries={[
        ['Census tract', p.tract_id], ['Core complaints, prior 12 months', p.sr_core_count_12m],
        ['Initial inspections, prior 12 months', p.rod_initial_count_12m],
        ['Rat activity among those inspections', formatValue(p.rod_initial_active_rate_12m ?? null, 'rats')],
      ]} />
      <Note>Includes the model origin month. Missing inspections mean unknown activity. Historical context does not explain model predictions.</Note>
    </Disclosure>
  </>;
}

function Validation({ state }) {
  const { forecast, metric, horizon } = state;
  if (!forecast) return null;
  const meta = forecast.meta;
  const task = metric === 'rats' ? 'rodent' : 'complaint';
  const row = meta.evaluation?.find((r) => r.task === task && r.horizon === horizon);
  return <div id="validation" className="hint">
    <h2>{meta.evaluation_origin === meta.predict_month ? 'Held-out evaluation' : 'Historical held-out evaluation'}</h2>
    <p>Outcome month: {targetMonth(meta.evaluation_origin, horizon)}</p>
    {row ? <>
      <Facts entries={[
        ['Observed labels', count(row.n_rows)], ['Label coverage', `${(row.coverage * 100).toFixed(2)}%`],
        ...(metric === 'rats' ? [['Brier score', row.brier?.toFixed(3)], ['ROC AUC', row.roc_auc?.toFixed(3)]]
          : [['MAE (complaints)', row.mae?.toFixed(3)], ['RMSE (complaints)', row.rmse?.toFixed(3)]]),
      ]} />
      <Note>{metric === 'rats'
        ? 'Inspection-only evaluation; coverage may be biased.'
        : 'Zero-complaint lots can dominate average errors.'}</Note>
    </> : <Note>No evaluation available.</Note>}
  </div>;
}

function Sidebar({ state, meta, onChange, onBackToTracts, onSelectLot }) {
  return <>
    <header className="brand">
      <div className="eyebrow">AI4C · Decision support</div><h1>Empire Bin Planning</h1>
    </header>
    <Box component="section" className="section" sx={{ display: 'grid', gap: 2 }}>
      <FormControl fullWidth size="small">
        <InputLabel id="metric-label">Forecast</InputLabel>
        <Select id="metric" labelId="metric-label" label="Forecast" value={state.metric}
          onChange={(event) => onChange({ metric: event.target.value })}>
          <MenuItem value="complaints">Core sanitation complaints</MenuItem>
          <MenuItem value="rats">Rat activity probability</MenuItem>
        </Select>
      </FormControl>
      <FormControl fullWidth size="small">
        <InputLabel id="horizon-label">Forecast horizon</InputLabel>
        <Select id="horizon" labelId="horizon-label" label="Forecast horizon" value={state.horizon}
          onChange={(event) => onChange({ horizon: Number(event.target.value) })}>
          <MenuItem value={1}>Next month</MenuItem><MenuItem value={2}>In 2 months</MenuItem><MenuItem value={3}>In 3 months</MenuItem>
        </Select>
      </FormControl>
      {state.focusedTract && <Button id="back-tracts" variant="outlined" size="small" onClick={onBackToTracts} sx={{ justifySelf: 'start' }}>
        {state.selected?.kind === 'lot' ? '← Back to tract' : '← Back to full view'}
      </Button>}
      <Typography id="period" variant="caption" color="text.secondary">{targetMonth(state.forecast?.meta.predict_month, state.horizon)}</Typography>
      <Typography id="status" role="status" variant="body2">{state.status}</Typography>
    </Box>
    <section className="section" id="details" aria-live="polite" hidden={!state.selected}>
      <Selection key={state.selected?.properties.bbl ?? state.selected?.properties.area_id ?? 'none'} state={state} onSelectLot={onSelectLot} />
    </section>
    <Disclosure title="Methods & limitations" className="section">
      <Note>Dots are tax lots, not individual buildings. Tracts show lot averages; complaint totals appear in details. Missing forecasts are excluded.</Note>
      <Note>Rat probabilities reflect initial inspections; their average is not the chance of any activity in a tract.</Note>
      <Note>Colors are fixed forecast ranges, not risk ratings. Bin impact, site suitability, and uncertainty are not assessed.</Note>
    </Disclosure>
    <Disclosure title="Model & data" className="section">
      <div id="provenance" className="hint">{meta ? <>
        <Facts entries={[
          ['Forecast origin', meta.predict_month],
          ['Mapped lots', state.forecast ? count(state.forecast.rows.length) : 'Unavailable'],
          ['Training cohort', meta.training_max_lots ? `${count(meta.training_max_lots)} lots` : 'All available lots'],
          ['Unmapped / no tract', `${meta.unmapped_rows ?? '—'} / ${meta.unmatched_tract_rows ?? '—'}`],
        ]} />
        <Note>PLUTO lots · NYC census tracts · model forecasts{meta.max_lots ? ' · sampled run' : ''}.</Note>
      </> : 'No model run loaded.'}</div>
      <Disclosure title="Model accuracy"><Validation state={state} /></Disclosure>
    </Disclosure>
  </>;
}

export function initSidebar(el, callbacks) {
  const root = createRoot(el);
  let state = { metric: 'complaints', horizon: 1, selected: null, forecast: null, status: 'Loading map data…' };
  let meta = null;
  const draw = () => root.render(<ThemeProvider theme={themes[document.body.classList.contains('basemap-dark') ? 'dark' : 'light']}>
    <Sidebar state={state} meta={meta} {...callbacks} />
  </ThemeProvider>);
  const observer = new MutationObserver(draw);
  observer.observe(document.body, { attributes: true, attributeFilter: ['class'] });
  draw();
  return {
    render(nextState) { state = { ...nextState }; draw(); },
    setProvenance(nextMeta) { meta = nextMeta; draw(); },
    revealSelection() {
      requestAnimationFrame(() => el.querySelector('#details')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
    },
  };
}

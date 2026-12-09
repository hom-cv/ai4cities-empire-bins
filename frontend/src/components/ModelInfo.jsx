import React from 'react';
import { formatCount, METRICS, targetMonth } from '../forecast.js';
import { Facts } from './Facts.jsx';
import { Note } from './Note.jsx';
import { Disclosure } from './Disclosure.jsx';

function Validation({ state }) {
  const { forecast, metric, horizon } = state;
  if (!forecast) return null;
  const meta = forecast.meta;
  const task = METRICS[metric].task;
  if (metric === 'tonnage') {
    const row = (Array.isArray(meta.tonnage_evaluation) ? meta.tonnage_evaluation : []).find((r) => r.horizon === horizon);
    return <Note as="div" id="validation">
      <h2>Rolling-origin tonnage backtest</h2>
      <p>Forecast horizon: +{horizon} month ({targetMonth(meta.predict_month, horizon)})</p>
      {row ? <>
        <Facts entries={[
          ['Backtest rows', formatCount(row.n)],
          ['WAPE', Number.isFinite(row.wape) ? `${(row.wape * 100).toFixed(2)}%` : 'Unavailable'],
          ['MAE', Number.isFinite(row.mae) ? `${row.mae.toFixed(1)} tons` : 'Unavailable'],
          ['MAPE', Number.isFinite(row.mape) ? `${(row.mape * 100).toFixed(2)}%` : 'Unavailable'],
          ['Skill vs seasonal naive', Number.isFinite(row.wape_skill_vs_seasonal_naive) ? `${(row.wape_skill_vs_seasonal_naive * 100).toFixed(1)}%` : 'Unavailable'],
        ]} />
        <Note>Community-district total DSNY refuse, paper, and MGP tonnage across 59 NYC districts.</Note>
      </> : <Note>No tonnage evaluation available.</Note>}
    </Note>;
  }
  const row = (Array.isArray(meta.evaluation) ? meta.evaluation : []).find((r) => r.task === task && r.horizon === horizon);
  return <Note as="div" id="validation">
    <h2>{meta.evaluation_origin === meta.predict_month ? 'Held-out evaluation' : 'Historical held-out evaluation'}</h2>
    <p>Outcome month: {targetMonth(meta.evaluation_origin, horizon)}</p>
    {row ? <>
      <Facts entries={[
        ['Observed labels', formatCount(row.n_rows)], ['Label coverage', Number.isFinite(row.coverage) ? `${(row.coverage * 100).toFixed(2)}%` : 'Unavailable'],
        ['Brier score', row.brier?.toFixed(3)], ['Log loss', row.log_loss?.toFixed(3)],
        ['ROC AUC', row.roc_auc?.toFixed(3)], ['Average precision', row.average_precision?.toFixed(3)],
      ]} />
      <Note>{metric === 'rats'
        ? 'Inspection-only evaluation; coverage may be biased.'
        : 'Evaluates whether at least one core complaint occurs, not the number of complaints.'}</Note>
    </> : <Note>No evaluation available.</Note>}
  </Note>;
}

export function ModelInfo({ state }) {
  const meta = state.forecast?.meta;
  return <>
    <Disclosure title="Methods & limitations" className="section">
      <Note>Dots are tax lots, not individual buildings. Tracts show mean lot probabilities; details estimate the number of lots with complaints. Missing forecasts are excluded.</Note>
      <Note>Complaint probabilities mean at least one core complaint in that month. Rat probabilities reflect initial inspections. Tract averages are not the chance of any event in a tract.</Note>
      <Note>Colors are fixed forecast ranges, not risk ratings. Bin impact, site suitability, and uncertainty are not assessed.</Note>
    </Disclosure>
    <Disclosure title="Model & data" className="section">
      <Note as="div" id="provenance">{meta ? <>
        <Facts entries={[
          ['Forecast origin', meta.predict_month],
          ['Mapped lots', formatCount(state.forecast.rows.length)],
          ['Training cohort', meta.training_max_lots ? `${formatCount(meta.training_max_lots)} lots` : 'All available lots'],
          ['Unmapped / no tract', `${meta.unmapped_rows ?? '—'} / ${meta.unmatched_tract_rows ?? '—'}`],
        ]} />
        <Note>PLUTO lots · NYC census tracts · model forecasts{meta.max_lots ? ' · sampled run' : ''}.</Note>
      </> : 'No model run loaded.'}</Note>
      <Disclosure title="Model accuracy"><Validation state={state} /></Disclosure>
    </Disclosure>
  </>;
}

import { LotList } from './SelectionDetails.styles.js';
import React from 'react';
import Button from '@mui/material/Button';
import { formatCount, METRICS, formatValue, valueFor, tractMapValue, rankedLots } from '../forecast.js';
import { Facts } from './Facts.jsx';
import { Note } from './Note.jsx';
import { Disclosure } from './Disclosure.jsx';

export function SelectionDetails({ state, onSelectLot }) {
  const { selected, forecast, tractIndex, aggregates, metric, horizon } = state;
  if (!selected) return null;
  const p = selected.properties;
  if (selected.kind === 'tract') {
    const summary = aggregates.get(p.area_id);
    const coverage = (m) => summary ? `${formatCount(summary[m].count)} / ${formatCount(summary.lots)} mapped lots` : 'No mapped lots';
    const ranked = forecast ? rankedLots(forecast, tractIndex.get(p.area_id) ?? [], metric, horizon) : [];
    return <>
      <h2>{p.name || `Tract ${p.area_id}`}</h2>
      <p>{p.neighborhood || p.borough}</p>
      <Facts entries={[
        [METRICS.complaints.tractLabel, formatValue(tractMapValue(summary, 'complaints'), 'complaints')],
        ['Expected lots with complaints', Number.isFinite(summary?.complaints.value) ? summary.complaints.value.toLocaleString(undefined, { maximumFractionDigits: 1 }) : 'Unavailable'],
        ['Complaint coverage', coverage('complaints')],
        [METRICS.rats.tractLabel, formatValue(summary?.rats.value ?? null, 'rats')],
        ['Rat forecast coverage', coverage('rats')],
        [METRICS.tonnage.tractLabel, formatValue(summary?.tonnage?.value ?? null, 'tonnage')],
      ]} />
      {!!ranked.length && <Disclosure title="Top 10 lots by selected forecast">
        <LotList>{ranked.map((lot) => <li key={lot.bbl}>
          <Button size="small" onClick={() => onSelectLot(lot.bbl)}
            sx={{ textAlign: 'left', justifyContent: 'flex-start', padding: 0 }}>
            {lot.address || lot.bbl}: {formatValue(valueFor(lot, metric, horizon), metric)}
          </Button>
        </li>)}</LotList>
      </Disclosure>}
    </>;
  }
  return <>
    <h2>{p.address || `Tax lot ${p.bbl}`}</h2>
    <Facts entries={[
      ['Tax lot (BBL)', p.bbl], ['Residential units', p.res_units],
      [METRICS.complaints.lotLabel, formatValue(valueFor(p, 'complaints', horizon), 'complaints')],
      [METRICS.rats.lotLabel, formatValue(valueFor(p, 'rats', horizon), 'rats')],
      [METRICS.tonnage.lotLabel, formatValue(valueFor(p, 'tonnage', horizon), 'tonnage')],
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

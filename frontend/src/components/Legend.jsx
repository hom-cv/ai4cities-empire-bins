import { LegendPanel } from './Legend.styles.js';
import React from 'react';
import { forecastBands, METRICS } from '../forecast.js';
import { Note } from './Note.jsx';

export function Legend({ metric, forecast }) {
  return <LegendPanel id="legend" className="glass legend">
    <div className="legend-title">{METRICS[metric].legendLabel}</div>
    {forecast && <div className="tract-bands">
      {forecastBands(metric).map((band) => <div key={band.label}>
        <span style={{ background: band.color }} /><span>{band.label}</span>
      </div>)}
    </div>}
    <Note>{forecast
      ? 'Forecast ranges, fixed across months · tracts show lot averages · gray = unavailable'
      : 'No model predictions loaded.'}</Note>
  </LegendPanel>;
}

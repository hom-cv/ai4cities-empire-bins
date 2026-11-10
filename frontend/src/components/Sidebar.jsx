import { Panel } from './Sidebar.styles.js';
import React from 'react';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import FormControl from '@mui/material/FormControl';
import InputLabel from '@mui/material/InputLabel';
import MenuItem from '@mui/material/MenuItem';
import Select from '@mui/material/Select';
import Typography from '@mui/material/Typography';
import { METRICS, HORIZONS, targetMonth } from '../forecast.js';
import { SelectionDetails } from './SelectionDetails.jsx';
import { ModelInfo } from './ModelInfo.jsx';

export function Sidebar({ state, onChange, onBackToTracts, onSelectLot, onRetry }) {
  return <Panel id="sidebar" className="glass panel" aria-label="Planning controls">
    <header className="brand">
      <div className="eyebrow">AI4C · Decision support</div><h1>Empire Bin Planning</h1>
    </header>
    <Box component="section" className="section" sx={{ display: 'grid', gap: 2 }}>
      <FormControl fullWidth size="small" disabled={!state.forecast}>
        <InputLabel id="metric-label">Forecast</InputLabel>
        <Select id="metric" labelId="metric-label" label="Forecast" value={state.metric}
          onChange={(event) => onChange({ metric: event.target.value })}>
          {Object.entries(METRICS).map(([key, metric]) => <MenuItem key={key} value={key}>{metric.label}</MenuItem>)}
        </Select>
      </FormControl>
      <FormControl fullWidth size="small" disabled={!state.forecast}>
        <InputLabel id="horizon-label">Forecast horizon</InputLabel>
        <Select id="horizon" labelId="horizon-label" label="Forecast horizon" value={state.horizon}
          onChange={(event) => onChange({ horizon: Number(event.target.value) })}>
          {HORIZONS.map((h) => <MenuItem key={h} value={h}>{h === 1 ? 'Next month' : `In ${h} months`}</MenuItem>)}
        </Select>
      </FormControl>
      {state.focusedTract && <Button id="back-tracts" variant="outlined" size="small" onClick={onBackToTracts} sx={{ justifySelf: 'start' }}>
        {state.backLabel}
      </Button>}
      <Typography id="period" variant="caption" color="text.secondary">{targetMonth(state.forecast?.meta.predict_month, state.horizon)}</Typography>
      <Typography id="status" role="status" variant="body2">{state.status}</Typography>
      {state.canRetry && <Button size="small" onClick={onRetry}>Retry loading data</Button>}
    </Box>
    <section className="section" id="details" aria-live="polite" hidden={!state.selected}>
      <SelectionDetails key={state.selected?.properties.bbl ?? state.selected?.properties.area_id ?? 'none'} state={state} onSelectLot={onSelectLot} />
    </section>
    <ModelInfo state={state} />
  </Panel>;
}

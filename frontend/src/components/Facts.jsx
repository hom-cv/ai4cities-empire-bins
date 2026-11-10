import { FactsList } from './Facts.styles.js';
import React from 'react';

export function Facts({ entries }) {
  return <FactsList>{entries.map(([label, value]) => <React.Fragment key={label}>
    <dt>{label}</dt><dd>{value ?? 'Unavailable'}</dd>
  </React.Fragment>)}</FactsList>;
}

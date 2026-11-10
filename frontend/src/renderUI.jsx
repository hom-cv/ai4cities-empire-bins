import React from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider } from '@mui/material/styles';
import { themes } from './theme.js';
import { Sidebar } from './components/Sidebar.jsx';
import { Legend } from './components/Legend.jsx';

export function initUI(el, callbacks) {
  const root = createRoot(el);
  let revealFrame = null;
  return {
    render(state) {
      root.render(<ThemeProvider theme={themes[state.basemap === 'dark' ? 'dark' : 'light']}>
        <Sidebar state={state} {...callbacks} />
        <Legend metric={state.metric} forecast={state.forecast} />
      </ThemeProvider>);
    },
    revealSelection() {
      cancelAnimationFrame(revealFrame);
      revealFrame = requestAnimationFrame(() => el.querySelector('#details')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
    },
    dispose() { cancelAnimationFrame(revealFrame); root.unmount(); },
  };
}

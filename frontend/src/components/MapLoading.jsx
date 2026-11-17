import React from 'react';
import CircularProgress from '@mui/material/CircularProgress';
import { LoadingCard } from './MapLoading.styles.js';

export function MapLoading({ isLoading }) {
  if (!isLoading) return null;
  return <LoadingCard className="glass" role="status" aria-live="polite">
    <CircularProgress size={18} thickness={4} aria-hidden="true" />
    <span>Loading map data…</span>
  </LoadingCard>;
}

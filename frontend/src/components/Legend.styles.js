import { styled } from '@mui/material/styles';

export const LegendPanel = styled('div')`
  flex: none; padding: 14px 18px;
  & .legend-title { font: 700 13px var(--font-head); }
  
  & .tract-bands { display: grid; gap: 4px; margin-top: 8px; font-size: 11px; }
  & .tract-bands > div { display: flex; align-items: center; gap: 8px; }
  & .tract-bands > div > span:first-child { width: 24px; height: 12px; border-radius: 3px; flex-shrink: 0; }
  
  @media (max-width: 720px) {
    padding: 12px 16px;
  }
`;

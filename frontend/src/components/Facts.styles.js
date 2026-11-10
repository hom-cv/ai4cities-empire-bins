import { styled } from '@mui/material/styles';

export const FactsList = styled('dl')`
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px 12px; font-size: 12px; line-height: 1.4;
  & dt { color: var(--muted); }
  & dd { margin: 0; overflow-wrap: anywhere; font-weight: 600; }
`;

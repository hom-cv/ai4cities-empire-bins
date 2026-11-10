import { styled } from '@mui/material/styles';

export const Panel = styled('aside')`
  min-height: 0; overflow-y: auto; padding: 22px 22px 18px;
  flex: 1; overscroll-behavior: contain;
  overflow-anchor: none; scrollbar-width: thin;
  scrollbar-color: ${({ theme }) => theme.palette.mode === 'dark' ? 'rgba(127, 209, 185, 0.35)' : 'rgba(25, 78, 67, 0.28)'} transparent;
  &::-webkit-scrollbar { width: 5px; height: 5px; }
  &::-webkit-scrollbar-track { background: transparent; }
  &::-webkit-scrollbar-thumb {
    background: ${({ theme }) => theme.palette.mode === 'dark' ? 'rgba(127, 209, 185, 0.35)' : 'rgba(25, 78, 67, 0.28)'};
    border-radius: 999px;
  }
  &::-webkit-scrollbar-thumb:hover { background: rgba(25, 78, 67, 0.5); }
  & .brand .eyebrow {
    font: 700 11px/1 var(--font-head);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--green);
  }
  & .brand h1 {
    margin: 10px 0 6px;
    font: 800 26px/1.1 var(--font-head);
    letter-spacing: -0.01em;
  }
  & .brand p { margin: 0; font-size: 14px; line-height: 1.45; color: var(--muted); }

  & .section { margin-top: 20px; padding-top: 18px; border-top: 1px solid var(--line); }
  & .section-head { display: flex; align-items: baseline; justify-content: space-between; }
  & .section h2 { margin: 0; font: 700 15px/1.2 var(--font-head); }

  & #status, & #details p { font-size: 13px; line-height: 1.5; }

  @media (max-width: 720px) { flex: none; overflow: visible; padding: 16px; }
`;

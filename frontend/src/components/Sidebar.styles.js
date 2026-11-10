import { styled } from '@mui/material/styles';

export const Panel = styled('aside')`
  min-height: 0; overflow-y: auto; padding: 22px 22px 18px;
  flex: 1; overscroll-behavior: contain;
  overflow-anchor: none; scrollbar-width: thin;
  scrollbar-color: var(--scroll-thumb) transparent;
  &::-webkit-scrollbar { width: 5px; height: 5px; }
  &::-webkit-scrollbar-track { background: transparent; }
  &::-webkit-scrollbar-thumb {
    background: var(--scroll-thumb);
    border-radius: 999px;
  }
  &::-webkit-scrollbar-thumb:hover { background: var(--scroll-thumb-hover); }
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

  & .section { margin-top: 20px; padding-top: 18px; border-top: 1px solid var(--line); }
  & .section h2 { margin: 0; font: 700 15px/1.2 var(--font-head); }

  & #status, & #details p { font-size: 13px; line-height: 1.5; }

  @media (max-width: 720px) { flex: none; overflow: visible; padding: 16px; }
`;

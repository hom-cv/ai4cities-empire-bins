import { styled } from '@mui/material/styles';

export const LoadingCard = styled('div')`
  position: fixed;
  top: 20px;
  left: calc(50% + (var(--sidebar-width) + var(--sidebar-inset)) / 2);
  transform: translateX(-50%);
  z-index: 1100;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 14px;
  border-radius: 12px;
  font-size: 13px;
  white-space: nowrap;
  pointer-events: none;

  @media (max-width: 720px) {
    top: 16px;
    left: 50%;
  }
`;

import { createTheme } from '@mui/material/styles';

export const themes = Object.fromEntries(['light', 'dark'].map((mode) => [mode, createTheme({
  palette: { mode, primary: { main: mode === 'dark' ? '#7fd1b9' : '#194e43' } },
  typography: { fontFamily: '"Noto Sans", system-ui, sans-serif', fontSize: 13 },
  shape: { borderRadius: 10 },
  components: {
    MuiAccordion: { defaultProps: { disableGutters: true, elevation: 0 }, styleOverrides: {
      root: {
        background: 'transparent', backgroundImage: 'none', margin: 0,
        '&.Mui-expanded': { margin: 0 },
        '&.section, &.section.Mui-expanded': { margin: '20px 0 0' },
        '&:before': { display: 'none' },
      },
    } },
    MuiAccordionSummary: { styleOverrides: { root: { padding: 0, minHeight: 44 }, content: { margin: '10px 0' } } },
    MuiAccordionDetails: { styleOverrides: { root: { padding: '0 0 12px' } } },
    MuiButton: { styleOverrides: { root: { textTransform: 'none' } } },
  },
})]));


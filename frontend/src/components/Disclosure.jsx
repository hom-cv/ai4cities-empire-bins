import React from 'react';
import Accordion from '@mui/material/Accordion';
import AccordionDetails from '@mui/material/AccordionDetails';
import AccordionSummary from '@mui/material/AccordionSummary';
import Typography from '@mui/material/Typography';

export function Disclosure({ title, children, className }) {
  return <Accordion className={className}>
    <AccordionSummary expandIcon={<span aria-hidden="true">⌄</span>}>
      <Typography variant="body2" fontWeight={600}>{title}</Typography>
    </AccordionSummary>
    <AccordionDetails>{children}</AccordionDetails>
  </Accordion>;
}


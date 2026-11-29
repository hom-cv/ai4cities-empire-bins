
# Empire Bin Planning

An interactive map-based planning application for exploring geographic data in New York City. Built with React, Material UI, Leaflet, and Vite, the application features an interactive map, planning sidebar, configurable data layers, and a map legend.

## Features

- Interactive Leaflet map with an OpenStreetMap-based basemap
- Basemap controls for light, dark, and street views
- Sidebar for planning controls
- Map legend for interpreting displayed layers
- Modular architecture for map initialization, UI components, and data layers
- Model forecasts at tax-lot coordinates and selectable official census tracts

## Tech Stack

- JavaScript (ES modules)
- React and Material UI (Emotion styling)
- Leaflet
- Vite
- OpenStreetMap
- GeoJSON

## Project Structure

```text
ai4cities-empire-bins/
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── public/
│   │   └── data/
│   │       ├── areas.geojson
│   │       └── forecast.json.gz  # Committed forecast snapshot
│   └── src/
│       ├── main.js
│       ├── style.css
│       ├── state.js
│       ├── forecast.js
│       ├── data.js
│       ├── renderUI.jsx
│       ├── theme.js
│       ├── layers/
│       │   └── scoreLayer.js
│       ├── map/
│       │   ├── initMap.js
│       │   ├── navigation.js
│       │   └── hover.js
│       └── components/          # React components and adjacent .styles.js files
└── vite.config.js
```

## Getting Started

### Prerequisites

- [Node.js](https://nodejs.org/)
- npm

### Installation

Clone the repository and navigate to the project root:

```bash
git clone <repository-url>
cd ai4cities-empire-bins
```

Install the frontend dependencies:

```bash
npm ci --prefix frontend
```

### Development

Start the Vite development server from the project root:

```bash
npm --prefix frontend run dev
```

Open the local URL printed in the terminal, typically `http://localhost:5173/`.

### Production Build

Build the application for production:

```bash
npm --prefix frontend run build
```

The production build is generated in `frontend/dist/`.

Preview the production build locally:

```bash
npm --prefix frontend run preview
```

## Development Guide

### Model data and map layers

The frontend displays model predictions by tax lot, with separate complaint and
rat-probability outputs and three monthly horizons. Both outputs are classification probabilities.
Tract colors show mean lot probabilities; details also show the expected number of
lots with at least one core complaint, not the total number of complaints.
Click a tract to zoom in, inspect coverage, and reveal its tax-lot dots.

See [the frontend data guide](docs/frontend-data.md) for the export command,
source provenance, forecast and training coverage, and validation checks. The
forecast snapshot is committed for deployment and validated before production
builds. No backend process is required.

## Troubleshooting

### Cannot Find `package.json`

The frontend's `package.json` is located in the `frontend/` directory. Run npm commands from the repository root using the `--prefix frontend` option.

### Dependencies Are Missing

Install dependencies with:

```bash
npm ci --prefix frontend
```

### The Production Build Fails

Run the build command from the repository root:

```bash
npm --prefix frontend run build
```

Check the terminal output for missing dependencies, import errors, or incorrect file paths.

## License

The project license has not yet been specified.


# Empire Bin Planning

An interactive map-based planning application for exploring geographic data in New York City. Built with Leaflet and Vite, the application features an interactive map, planning sidebar, configurable data layers, and a map legend.

## Features

- Interactive Leaflet map with an OpenStreetMap-based basemap
- Layer controls for toggling geographic data layers
- Sidebar for planning controls
- Map legend for interpreting displayed layers
- Modular architecture for map initialization, UI components, and data layers
- Model forecasts at tax-lot coordinates and selectable official census tracts

## Tech Stack

- JavaScript (ES modules)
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
│   │       └── forecast.json.gz  # Generated locally
│   └── src/
│       ├── main.js
│       ├── style.css
│       ├── layers/
│       │   ├── index.js
│       │   └── scoreLayer.js
│       ├── map/
│       │   └── initMap.js
│       └── ui/
│           ├── legend.js
│           └── sidebar.js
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
rat-probability outputs and three monthly horizons. The map shows tract complaint totals or mean lot-level rat probabilities.
Click a tract to zoom in, inspect coverage, and reveal its tax-lot dots.

See [the frontend data guide](docs/frontend-data.md) for the export command,
source provenance, forecast and training coverage, and validation checks. Generated
forecasts remain local and are ignored by Git. No backend process is required.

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

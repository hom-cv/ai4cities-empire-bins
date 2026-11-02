
# Empire Bin Planning

An interactive map-based planning application for exploring geographic data in New York City. Built with Leaflet and Vite, the application features an interactive map, planning sidebar, configurable data layers, and a map legend.

## Features

- Interactive Leaflet map with an OpenStreetMap-based basemap
- Layer controls for toggling geographic data layers
- Sidebar for planning controls
- Map legend for interpreting displayed layers
- Modular architecture for map initialization, UI components, and data layers
- Example GeoJSON data for development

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
│   │       └── example.geojson
│   └── src/
│       ├── main.js
│       ├── style.css
│       ├── layers/
│       │   ├── index.js
│       │   └── examplePoints.js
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

### Adding a Map Layer

Add new layer implementations under `frontend/src/layers/` and register them in `frontend/src/layers/index.js`, following the existing layer structure.

### Adding Geographic Data

Place static geographic data files in `frontend/public/data/`. The existing example dataset is:

```text
frontend/public/data/example.geojson
```

Use the appropriate data path when loading files from the frontend application.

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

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
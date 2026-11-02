// Layer registry. To add a feature: create a file in this folder that
// exports { id, name, visible, create(map) }, then add it to this list.
import examplePoints from './examplePoints.js'; // Example layer of points, for demonstration purposes
import scoreLayer from './scoreLayer.js'; // The main choropleth layer, colored by priority score

export default [scoreLayer, { ...examplePoints, visible: false }];
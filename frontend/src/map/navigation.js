// Camera effects follow committed navigation transitions, regardless of whether
// the selection came from the map, the ranked list, or the Back button.
export function createMapNavigation(map, layers, rail) {
  let overview = { center: map.getCenter(), zoom: map.getZoom() };
  function padding() {
    const bounds = map.getContainer().getBoundingClientRect();
    const panel = rail.getBoundingClientRect();
    const overlaps = panel.top < bounds.bottom && panel.bottom > bounds.top && panel.left < bounds.right;
    return { left: overlaps ? Math.max(35, panel.right - bounds.left + 35) : 35, right: 35 };
  }
  return (before, after) => {
    if (before === after) return;
    map.stop();
    if (before.kind === 'overview' && after.kind !== 'overview') overview = { center: map.getCenter(), zoom: map.getZoom() };
    if (after.kind === 'overview') {
      map.setView(overview.center, overview.zoom);
    } else if (after.kind === 'tract') {
      const bounds = layers.tractBounds(after.tract.area_id);
      if (!bounds) return;
      const { left, right } = padding();
      map.fitBounds(bounds.pad(0.12), { paddingTopLeft: [left, 35], paddingBottomRight: [right, 35], maxZoom: 16 });
    } else {
      const { left, right } = padding();
      const target = map.project([after.lot.latitude, after.lot.longitude]);
      target.x -= (left - right) / 2;
      map.panTo(map.unproject(target));
    }
  };
}

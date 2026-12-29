// Map view (Leaflet).
import { italian } from "./language.js";
import { api } from "./api.js";
import { filterParams } from "./filters.js";
import { openPhotoById } from "./lightbox.js";
import { $, toast } from "./util.js";

// ---- map ------------------------------------------------------------------
let _map = null, _markers = null, _leafletIcons = false;

function ensureLeafletIcons() {
  if (_leafletIcons || !window.L) return;
  // Point Leaflet at the locally-vendored marker images (no CDN; offline-safe).
  delete L.Icon.Default.prototype._getIconUrl;
  L.Icon.Default.mergeOptions({
    iconRetinaUrl: "/static/vendor/leaflet/images/marker-icon-2x.png",
    iconUrl: "/static/vendor/leaflet/images/marker-icon.png",
    shadowUrl: "/static/vendor/leaflet/images/marker-shadow.png",
  });
  _leafletIcons = true;
}

// At maximum zoom several photos can still share a coordinate. Offer every
// original through a paged list without creating an unbounded marker spider.
function openCell(pt, params) {
  const dialog = document.createElement("dialog");
  dialog.className = "comparison";
  const close = document.createElement("button");
  close.className = "ghost";
  close.textContent = italian ? "Chiudi" : "Close";
  close.onclick = () => dialog.close();
  const strip = document.createElement("section");
  strip.className = "location-photos";
  const more = document.createElement("button");
  more.className = "ghost";
  more.textContent = italian ? "Altre foto" : "More photos";
  const query = new URLSearchParams(params);
  query.set("cell", pt.cell);
  more.onclick = async () => {
    more.disabled = true;
    query.set("offset", strip.childElementCount);
    try {
      const { photos } = await api("/api/map/cells?" + query);
      for (const { id } of photos) {
        const button = document.createElement("button");
        button.innerHTML = `<img src="/api/thumb/${id}" alt="Foto ${id}">`;
        button.onclick = () => { dialog.close(); openPhotoById(id); };
        strip.append(button);
      }
      more.hidden = photos.length < 20 || strip.childElementCount >= pt.n;
    } catch (_) { /* api already announced the failure */ }
    finally { more.disabled = false; }
  };
  dialog.append(close, strip, more);
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  more.click();
}

let current, timer;
async function loadVisible(fit) {
  current?.abort();
  const request = new AbortController();
  current = request;
  const params = filterParams();
  if (!fit) {
    const bounds = _map.getBounds();
    const span = bounds.getEast() - bounds.getWest();
    if (span < 360) {
      const west = L.Util.wrapNum(bounds.getWest(), [-180, 180]);
      params.set("west", west);
      params.set("east", west + span);
    }
    params.set("south", bounds.getSouth());
    params.set("north", bounds.getNorth());
  }
  let data;
  try { data = await api("/api/map/cells?" + params, { signal: request.signal }); }
  catch (_) { return; }
  if (request !== current) return;

  $("#map-status").textContent = italian ? `${data.total} foto` : `${data.total} photos`;
  if (_markers) _map.removeLayer(_markers);
  _markers = L.layerGroup().addTo(_map);
  $("#map-empty").style.display = !data.total && fit ? "block" : "none";
  const points = [];
  for (const pt of data.points) {
    const pos = [pt.lat, pt.lon];
    points.push([pt.south, pt.west], [pt.north, pt.east]);
    if (pt.n > 1) {
      const icon = L.divIcon({ className: "location-count", html: String(pt.n),
        iconSize: [42, 42] });
      L.marker(pos, { icon, title: String(pt.n) })
        .on("click", () => {
          const bounds = [[pt.south, pt.west], [pt.north, pt.east]];
          const together = pt.south === pt.north && pt.west === pt.east;
          if (together || _map.getBoundsZoom(bounds) <= _map.getZoom()) openCell(pt, params);
          else _map.fitBounds(bounds, { maxZoom: 19 });
        })
        .addTo(_markers);
      continue;
    }
    const marker = L.marker(pos).addTo(_markers);
    marker.bindPopup(() => {
      const pop = document.createElement("button");
      pop.className = "map-pop";
      pop.innerHTML = `<img src="/api/thumb/${pt.id}" alt="" loading="lazy" />
        <span class="cap">${italian ? "Apri" : "Open"} ↗</span>`;
      pop.onclick = () => openPhotoById(pt.id);
      return pop;
    }, { autoPan: false });
  }
  if (fit && points.length) {
    _map.fitBounds(points, { maxZoom: 12, padding: [30, 30] });
  }
}

export async function renderMap() {
  if (!window.L) { toast("Map library failed to load."); return; }
  ensureLeafletIcons();
  if (!_map) {
    _map = L.map("map", { worldCopyJump: true, maxZoom: 19 }).setView([20, 0], 2);
    _map.on("moveend", () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (_map.getContainer().offsetWidth) loadVisible(false);
      }, 160);
    });
    const tiles = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: "© OpenStreetMap contributors",
    });
    tiles.on("tileerror", () => { $("#map-status").textContent = "Map tiles unavailable. Photo markers still work."; });
    $("#map-online").onchange = (event) => {
      if (event.target.checked) tiles.addTo(_map);
      else _map.removeLayer(tiles);
    };
  }
  _map.invalidateSize({ pan: false });
  clearTimeout(timer);
  await loadVisible(true);
}

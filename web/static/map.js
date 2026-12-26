// The Map destination (design §13, §13.1): the owner's GPS photos as clusters on the
// bundled world map, and the selected cluster's photos as a grid beside it.
//
// Every map resource is a file of this app (web/static/map/); nothing comes from
// another host. The camera, the selected cluster and the grid's scroll live in the URL
// (`map_lat`, `map_lon`, `map_zoom`, `map_cell`, `map_scroll`), always replaced, never
// pushed, so a photo leaf's close or a cold link returns to the same place.
//
// The page arrives by a full load, by a boosted nav swap of <main>, by bfcache and by
// htmx's history cache. The handlers below are installed once; each arrival mounts the
// map into the current #map-view, and leaving removes it before the page is cached.
(() => {
  if (globalThis.ivmsMapInstalled) {
    globalThis.ivmsMapInstalled.mount();
    return;
  }

  const ASSETS = "/static/map";
  const CLUSTER_PAGE = 500;
  const PHOTO_PAGE = 100;
  const MAX_ZOOM = 20;
  const URL_DELAY_MS = 200;
  const t = (text, params) => globalThis.t(text, params);
  const tn = (one, other, count, params) => globalThis.tn(one, other, count, params);

  let libraries = null;
  let current = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = resolve;
      script.onerror = () => reject(new Error(`cannot load ${src}`));
      document.head.appendChild(script);
    });
  }

  function loadLibraries() {
    if (!libraries) {
      libraries = (async () => {
        const maplibregl = await import(`${ASSETS}/maplibre-gl.mjs`);
        if (!globalThis.pmtiles) { await loadScript(`${ASSETS}/pmtiles.js`); }
        if (!globalThis.basemaps) { await loadScript(`${ASSETS}/basemaps.js`); }
        maplibregl.addProtocol("pmtiles", new globalThis.pmtiles.Protocol().tile);
        return maplibregl;
      })();
      libraries.catch(() => { libraries = null; });
    }
    return libraries;
  }

  function basemapStyle(language) {
    const origin = location.origin;
    return {
      version: 8,
      glyphs: `${origin}${ASSETS}/fonts/{fontstack}/{range}.pbf`,
      sprite: `${origin}${ASSETS}/sprites/light`,
      sources: {
        protomaps: {
          type: "vector",
          url: `pmtiles://${origin}${ASSETS}/world.pmtiles`,
          attribution: "© OpenStreetMap · Protomaps",
        },
      },
      layers: globalThis.basemaps.layers(
        "protomaps", globalThis.basemaps.namedFlavor("light"), { lang: language }),
    };
  }

  function controlTexts() {
    return {
      "NavigationControl.ZoomIn": t("Zoom in"),
      "NavigationControl.ZoomOut": t("Zoom out"),
      "NavigationControl.ResetBearing": t("Reset bearing to north"),
      "AttributionControl.ToggleAttribution": t("Map credits"),
      "ScrollZoomBlocker.CtrlMessage": t("Use Ctrl + scroll to zoom the map"),
      "ScrollZoomBlocker.CmdMessage": t("Use ⌘ + scroll to zoom the map"),
      "TouchPanBlocker.Message": t("Use two fingers to move the map"),
    };
  }

  async function fetchJson(url, signal) {
    const response = await fetch(url, { signal, cache: "no-store" });
    if (!response.ok) { throw new Error(`${url}: ${response.status}`); }
    return response.json();
  }

  class MapView {
    constructor(root) {
      this.root = root;
      this.state = JSON.parse(root.dataset.state || "{}");
      this.language = root.dataset.language || "en";
      this.canvas = root.querySelector("#map-canvas");
      this.status = root.querySelector("#map-status");
      this.error = root.querySelector("#map-error");
      this.grid = root.querySelector("#map-grid");
      this.gridTitle = root.querySelector("#map-grid-title");
      this.gridScroll = root.querySelector("#map-grid-scroll");
      this.tiles = root.querySelector("#map-grid-tiles");
      this.more = root.querySelector("#map-grid-more");
      this.retry = root.querySelector("#map-retry");
      this.map = null;
      this.clusterRequest = null;
      this.gridRequest = null;
      this.gridNext = null;
      this.gridCount = 0;
      this.selection = 0;
      this.restoring = false;
      this.urlTimer = null;
      this.removed = false;
      this.listeners = [];
    }

    listen(target, type, handler) {
      target.addEventListener(type, handler);
      this.listeners.push(() => target.removeEventListener(type, handler));
    }

    async start() {
      this.listen(this.root.querySelector("#map-grid-close"), "click", () => this.unselect());
      this.listen(this.more, "click", () => this.loadGridPage());
      this.listen(this.retry, "click", () => this.loadClusters());
      this.listen(this.gridScroll, "scroll", () => this.saveSoon());
      this.listen(this.tiles, "click", (event) => {
        const tile = event.target.closest("a.tile");
        if (tile) { this.saveNow(); tile.href = this.leafUrl(tile.dataset.photoId); }
      });
      let maplibregl;
      try {
        maplibregl = await loadLibraries();
      } catch (error) {
        this.showError(t("The built-in world map could not load. Reload the page to try again."));
        return;
      }
      if (this.removed) { return; }
      this.map = new maplibregl.Map({
        container: this.canvas,
        style: basemapStyle(this.language),
        center: [Number(this.state.map_lon), Number(this.state.map_lat)],
        zoom: Number(this.state.map_zoom),
        minZoom: 0,
        maxZoom: MAX_ZOOM,
        renderWorldCopies: false,
        attributionControl: { compact: true },
        locale: controlTexts(),
      });
      this.map.addControl(new maplibregl.NavigationControl({ showCompass: false }));
      this.map.on("error", (event) => {
        if (event && event.sourceId === "protomaps") {
          this.showError(t("Part of the built-in world map could not load. Your photos are still shown."));
        }
      });
      this.map.on("load", () => {
        this.addClusterLayers();
        this.loadClusters();
        if (this.state.map_cell) { this.select(this.state.map_cell, Number(this.state.map_scroll || 0)); }
      });
      this.map.on("moveend", () => {
        this.saveNow();
        if (this.clusterZoom !== this.wantedZoom()) { this.loadClusters(); }
      });
    }

    wantedZoom() {
      return Math.max(0, Math.min(MAX_ZOOM, Math.floor(this.map.getZoom())));
    }

    addClusterLayers() {
      this.map.addSource("photo-clusters", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      this.map.addLayer({
        id: "photo-clusters",
        type: "circle",
        source: "photo-clusters",
        paint: {
          "circle-color": ["case", ["boolean", ["get", "selected"], false], "#d9480f", "#1c7ed6"],
          "circle-radius": ["interpolate", ["linear"], ["get", "count"], 1, 10, 10, 16, 100, 24, 1000, 32],
          "circle-stroke-color": "#ffffff",
          "circle-stroke-width": 2,
          "circle-opacity": 0.9,
        },
      });
      this.map.addLayer({
        id: "photo-cluster-counts",
        type: "symbol",
        source: "photo-clusters",
        layout: {
          "text-field": ["to-string", ["get", "count"]],
          "text-font": ["Noto Sans Medium"],
          "text-size": 12,
          "text-allow-overlap": true,
        },
        paint: { "text-color": "#ffffff" },
      });
      const open = (event) => {
        const feature = event.features && event.features[0];
        if (feature) { this.select(feature.properties.cell, 0); }
      };
      this.map.on("click", "photo-clusters", open);
      this.map.on("mouseenter", "photo-clusters", () => { this.map.getCanvas().style.cursor = "pointer"; });
      this.map.on("mouseleave", "photo-clusters", () => { this.map.getCanvas().style.cursor = ""; });
    }

    async loadClusters() {
      if (!this.map) { return; }
      const zoom = this.wantedZoom();
      if (this.clusterRequest) { this.clusterRequest.abort(); }
      const request = new AbortController();
      this.clusterRequest = request;
      this.status.textContent = t("Loading your photos…");
      this.retry.hidden = true;
      const items = [];
      let excluded = 0;
      try {
        let offset = 0;
        while (offset !== null) {
          const page = await fetchJson(
            `/api/map/clusters?zoom=${zoom}&offset=${offset}&limit=${CLUSTER_PAGE}`, request.signal);
          items.push(...page.items);
          excluded = page.excluded_count;
          offset = page.next_offset;
        }
      } catch (error) {
        if (request.signal.aborted || this.removed) { return; }
        this.status.textContent = t("Your photos could not be loaded on the map.");
        this.retry.hidden = false;
        return;
      }
      if (this.clusterRequest !== request || this.removed) { return; }
      this.clusterRequest = null;
      this.clusterZoom = zoom;
      this.clusters = items;
      this.drawClusters();
      this.showCounts(items.reduce((sum, item) => sum + item.count, 0), excluded);
    }

    drawClusters() {
      const source = this.map && this.map.getSource("photo-clusters");
      if (!source || !this.clusters) { return; }
      source.setData({
        type: "FeatureCollection",
        features: this.clusters.map((item) => ({
          type: "Feature",
          geometry: { type: "Point", coordinates: [item.lon, item.lat] },
          properties: { cell: item.cell, count: item.count, selected: item.cell === this.state.map_cell },
        })),
      });
    }

    showCounts(mapped, excluded) {
      const parts = [];
      if (mapped === 0 && excluded === 0) {
        parts.push(t("No photos yet. Upload photos to see them on the map."));
      } else if (mapped === 0) {
        parts.push(t("None of your photos has a location yet."));
      } else {
        parts.push(tn("{count} photo on the map.", "{count} photos on the map.", mapped));
      }
      if (excluded > 0) {
        parts.push(tn("{count} photo has no location and is not shown.",
          "{count} photos have no location and are not shown.", excluded));
      }
      this.status.textContent = parts.join(" ");
    }

    select(cell, scroll) {
      if (this.gridRequest) { this.gridRequest.abort(); this.gridRequest = null; }
      this.state.map_cell = cell;
      this.state.map_scroll = String(scroll || 0);
      this.tiles.replaceChildren();
      this.gridNext = 0;
      this.gridCount = 0;
      this.gridTitle.textContent = t("Loading the photos of this place…");
      this.grid.hidden = false;
      this.selection += 1;
      this.restoring = true;
      this.drawClusters();
      this.saveNow();
      this.restoreScroll(scroll || 0, this.selection);
    }

    async restoreScroll(scroll, selection) {
      while (this.gridNext !== null && !this.removed) {
        const loaded = await this.loadGridPage();
        if (selection !== this.selection) { return; }
        if (!loaded || this.gridScroll.scrollHeight - this.gridScroll.clientHeight >= scroll) { break; }
      }
      if (selection !== this.selection || this.removed) { return; }
      this.gridScroll.scrollTop = scroll;
      this.restoring = false;
      this.saveNow();
    }

    unselect() {
      if (this.gridRequest) { this.gridRequest.abort(); this.gridRequest = null; }
      this.selection += 1;
      this.restoring = false;
      delete this.state.map_cell;
      delete this.state.map_scroll;
      this.grid.hidden = true;
      this.tiles.replaceChildren();
      this.drawClusters();
      this.saveNow();
    }

    async loadGridPage() {
      if (this.gridNext === null || this.gridRequest) { return false; }
      const cell = this.state.map_cell;
      const request = new AbortController();
      this.gridRequest = request;
      this.more.hidden = true;
      let page;
      try {
        page = await fetchJson(
          `/api/map/photos?cell=${encodeURIComponent(cell)}&offset=${this.gridNext}&limit=${PHOTO_PAGE}`,
          request.signal);
      } catch (error) {
        if (this.gridRequest === request) { this.gridRequest = null; }
        if (request.signal.aborted || this.removed) { return false; }
        this.gridTitle.textContent = t("The photos of this place could not be loaded.");
        this.more.hidden = false;
        return false;
      }
      if (this.gridRequest !== request || this.removed) { return false; }
      this.gridRequest = null;
      page.photo_ids.forEach((photoId) => this.tiles.appendChild(this.tile(photoId)));
      this.gridCount += page.photo_ids.length;
      this.gridNext = page.next_offset;
      const cluster = (this.clusters || []).find((item) => item.cell === cell);
      const total = cluster && cell.split(":")[0] === String(this.clusterZoom) ? cluster.count : this.gridCount;
      this.gridTitle.textContent = this.gridCount === 0
        ? t("No photos here any more.")
        : tn("{count} photo here", "{count} photos here", Math.max(total, this.gridCount));
      this.more.hidden = this.gridNext === null;
      return true;
    }

    tile(photoId) {
      const link = document.createElement("a");
      link.className = "tile";
      link.dataset.photoId = String(photoId);
      link.href = this.leafUrl(photoId);
      const image = document.createElement("img");
      image.loading = "lazy";
      image.alt = "";
      image.src = `/thumb/${photoId}`;
      image.addEventListener("error", () => {
        const pending = document.createElement("span");
        pending.className = "map-tile-pending";
        pending.textContent = t("Preview not ready yet");
        image.replaceWith(pending);
      }, { once: true });
      link.appendChild(image);
      return link;
    }

    currentState() {
      const state = {};
      if (this.map) {
        const center = this.map.getCenter();
        state.map_lat = center.lat.toFixed(5);
        state.map_lon = center.lng.toFixed(5);
        state.map_zoom = this.map.getZoom().toFixed(2);
      } else {
        state.map_lat = this.state.map_lat;
        state.map_lon = this.state.map_lon;
        state.map_zoom = this.state.map_zoom;
      }
      if (this.state.map_cell) {
        state.map_cell = this.state.map_cell;
        state.map_scroll = this.restoring
          ? this.state.map_scroll
          : String(Math.round(this.gridScroll.scrollTop));
      }
      return state;
    }

    saveSoon() {
      clearTimeout(this.urlTimer);
      this.urlTimer = setTimeout(() => this.saveNow(), URL_DELAY_MS);
    }

    saveNow() {
      clearTimeout(this.urlTimer);
      if (this.removed || !document.contains(this.root)) { return; }
      Object.assign(this.state, this.currentState());
      const url = `/map?${new URLSearchParams(this.currentState())}`;
      if (location.pathname === "/map" && `${location.pathname}${location.search}` !== url) {
        history.replaceState(history.state, "", url);
      }
    }

    leafUrl(photoId) {
      const state = this.currentState();
      return `/photo/${photoId}?${new URLSearchParams({ ctx: `map:${state.map_cell}`, ...state })}`;
    }

    showError(text) {
      this.error.textContent = text;
      this.error.hidden = false;
    }

    resize() {
      if (this.map) { this.map.resize(); }
    }

    remove() {
      this.saveNow();
      this.root.dataset.state = JSON.stringify(this.currentState());
      this.removed = true;
      clearTimeout(this.urlTimer);
      if (this.clusterRequest) { this.clusterRequest.abort(); }
      if (this.gridRequest) { this.gridRequest.abort(); }
      this.listeners.forEach((stop) => stop());
      if (this.map) { this.map.remove(); }
      this.canvas.replaceChildren();
      delete this.root.dataset.mounted;
    }
  }

  function mount() {
    const root = document.getElementById("map-view");
    if (current && current.root !== root) { unmount(); }
    if (!root || root.dataset.mounted === "1") { return; }
    root.dataset.mounted = "1";
    current = new MapView(root);
    current.start();
  }

  function unmount() {
    if (current) { current.remove(); current = null; }
  }

  globalThis.ivmsMapInstalled = { mount };
  document.addEventListener("htmx:beforeHistorySave", unmount);
  document.addEventListener("htmx:beforeSwap", (event) => {
    const target = event.detail && event.detail.target;
    if (current && target && target.contains(current.root)) { unmount(); }
  });
  document.addEventListener("htmx:afterSettle", mount);
  document.addEventListener("htmx:historyRestore", () => {
    const root = document.getElementById("map-view");
    if (root) { delete root.dataset.mounted; }
    unmount();
    mount();
  });
  document.addEventListener("htmx:beforeRequest", () => { if (current) { current.saveNow(); } });
  window.addEventListener("pagehide", () => { if (current) { current.saveNow(); } });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted && current) { current.resize(); }
    mount();
  });
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mount, { once: true });
  } else {
    mount();
  }
})();

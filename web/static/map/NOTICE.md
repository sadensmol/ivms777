# Bundled map resources

The Map view (`docs/design.md` §13) loads every file it needs from this folder. Nothing
is fetched from another host while the owner browses. The files are copied in as they
were published; none is edited.

| Files | What | Version / source | License |
|---|---|---|---|
| `maplibre-gl.mjs`, `maplibre-gl-worker.mjs`, `maplibre-gl.css` | MapLibre GL JS renderer, its worker and its CSS | npm `maplibre-gl@6.23.1`, `dist/` | BSD-3-Clause, `licenses/maplibre-gl.txt` |
| `pmtiles.js` | PMTiles reader and MapLibre protocol | npm `pmtiles@4.5.0`, `dist/pmtiles.js` | BSD-3-Clause, `licenses/pmtiles.txt` |
| `basemaps.js` | Protomaps basemap style layers (`light` flavor) | npm `@protomaps/basemaps@5.7.2`, `dist/basemaps.js` | BSD-3-Clause code, CC0 visual design, `licenses/protomaps-basemaps.md` |
| `fonts/` | Glyph ranges of Noto Sans Regular, Medium, Italic and Devanagari Regular v1 | github.com/protomaps/basemaps-assets at `028c18f713baecad011301ff7a69acc39bcc2ae7`, `fonts/` | SIL Open Font License, `licenses/noto-sans-OFL.txt` |
| `sprites/light*` | Basemap icons | same commit, `sprites/v4/light*` | MIT (tangrams/icons), `licenses/tangrams-icons.md` |
| `world.pmtiles` | World overview, tile zoom 0–5 | `pmtiles extract https://build.protomaps.com/20261222.pmtiles world.pmtiles --maxzoom=5` with go-pmtiles v1.31.2; basemap tiles version 4.15.2 | © OpenStreetMap contributors, ODbL 1.0; Natural Earth (public domain) |

The map shows the OpenStreetMap attribution in its credits control.

## Size and digests

`world.pmtiles` is 15,064,137 bytes. The whole folder is about 30 MB, of which the
fonts are about 14 MB.

| File | SHA-256 |
|---|---|
| `maplibre-gl.mjs` | `f99eb3be858d8282bb7d02c7b5523e733b5a1dbd2ed9fcd80ca0439d9ee2b2f5` |
| `maplibre-gl-worker.mjs` | `e3fcb6ebf12f6192267019387b9d430c84303a78102e8270340f5366099dbd57` |
| `maplibre-gl.css` | `f93fe18e5d97ae0253cd2466781e5fb0f44504f89506b8d7a6eb5913c10a5f08` |
| `pmtiles.js` | `caf981bc46f6327ee7e65d5dc964d89d38a69f60edca2bd4c5c890c21b554c6c` |
| `basemaps.js` | `551864f01da1bfe3005e99987197f22f56d0c35f9a10fa1727a889e2434af16d` |
| `world.pmtiles` | `d334da7d277a839555aef427323a6ace7ad80a495f3b07393f60f8a8b7bc01f1` |
| `sprites/light.json` | `bfac76cf7ed5c2aa2992695904056a1c6b07785b7fd20e6c640cb44fd6244a2e` |
| `sprites/light.png` | `b6a34640917bdc57d0bd080836db33376371a3312ebe7b849045268015de3481` |
| `sprites/light@2x.json` | `1fb5b123fbe35d2e1f6ac171513ce01df89e671273a417ee89c44886a4c132f0` |
| `sprites/light@2x.png` | `23f6e9df27c2e9a14385763980a24e3608966bfc8192a106058bc2ca959ab563` |

## Update

Run the same `pmtiles extract` against a newer daily build listed in
`https://build-metadata.protomaps.dev/builds.json`, and copy the `dist/` files of newer
npm releases. Keep the basemap style package compatible with the tiles version. Record
the new versions, sizes and digests here. The extract sends no photo coordinates: it
reads whole-world zoom levels only.

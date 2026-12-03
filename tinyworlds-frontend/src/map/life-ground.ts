/**
 * Compact visible-road / building masks for the life overlay.
 *
 * Each z0 tile that has any road is stored at 128×128 (4 map px per cell), two bits
 * per cell: 0 other, 1 visible road, 2 building. Ground movers are only drawn on a
 * visible-road cell, so a car on a road that runs behind a facade is hidden.
 *
 * A missing file or a tile that was not exported is treated as visible, so an older
 * data set without this mask still shows traffic.
 */

export const LIFE_GROUND_CELL = 128;
export const LIFE_GROUND_OTHER = 0;
export const LIFE_GROUND_ROAD = 1;
export const LIFE_GROUND_BUILDING = 2;

export interface LifeGround {
  cell: number;
  tile: number;
  originX: number;
  originY: number;
  /** Byte offset of the packed 128×128 payload for each tile, keyed "tx,ty". */
  tiles: Map<string, number>;
  data: Uint8Array;
}

const MAGIC = 0x54535a47; // 'TSZG' as a big-endian u32
const RECORD = 4 + (LIFE_GROUND_CELL * LIFE_GROUND_CELL) / 4;

export function parseLifeGround(bytes: Uint8Array): LifeGround | null {
  if (bytes.byteLength < 22) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, false) !== MAGIC) return null;
  const version = view.getUint16(4, true);
  const cell = view.getUint16(6, true);
  const tile = view.getUint16(8, true);
  if (version !== 1 || cell !== LIFE_GROUND_CELL || tile <= 0) return null;
  const originX = view.getInt32(10, true);
  const originY = view.getInt32(14, true);
  const count = view.getUint32(18, true);
  const need = 22 + count * RECORD;
  if (bytes.byteLength < need) return null;
  const tiles = new Map<string, number>();
  for (let i = 0; i < count; i++) {
    const at = 22 + i * RECORD;
    const tx = view.getInt16(at, true);
    const ty = view.getInt16(at + 2, true);
    tiles.set(`${tx},${ty}`, at + 4);
  }
  return { cell, tile, originX, originY, tiles, data: bytes };
}

function cellValue(ground: LifeGround, x: number, y: number): number | null {
  const { tile, originX, originY, cell } = ground;
  const tx = Math.floor((x - originX) / tile);
  const ty = Math.floor((y - originY) / tile);
  const offset = ground.tiles.get(`${tx},${ty}`);
  if (offset === undefined) return null;
  const localX = x - originX - tx * tile;
  const localY = y - originY - ty * tile;
  const cx = Math.max(0, Math.min(cell - 1, Math.floor((localX * cell) / tile)));
  const cy = Math.max(0, Math.min(cell - 1, Math.floor((localY * cell) / tile)));
  const i = cy * cell + cx;
  const packed = ground.data[offset + (i >> 2)];
  const shift = 6 - 2 * (i & 3);
  return (packed >> shift) & 3;
}

/** True when this map point is on a road that is not covered by a building silhouette. */
export function roadVisible(ground: LifeGround | null | undefined, x: number, y: number): boolean {
  if (!ground) return true;
  const value = cellValue(ground, x, y);
  if (value === null) return true;
  return value === LIFE_GROUND_ROAD;
}

export function groundKind(ground: LifeGround, x: number, y: number): number | null {
  return cellValue(ground, x, y);
}

/** Pack a tiny mask. Used by tests, and handy for fixtures. */
export function encodeLifeGround(opts: {
  originX: number;
  originY: number;
  tile: number;
  tiles: { tx: number; ty: number; cells: { cx: number; cy: number; value: number }[] }[];
}): Uint8Array {
  const cell = LIFE_GROUND_CELL;
  const rec = 4 + (cell * cell) / 4;
  const out = new Uint8Array(22 + opts.tiles.length * rec);
  const view = new DataView(out.buffer);
  view.setUint32(0, MAGIC, false);
  view.setUint16(4, 1, true);
  view.setUint16(6, cell, true);
  view.setUint16(8, opts.tile, true);
  view.setInt32(10, opts.originX, true);
  view.setInt32(14, opts.originY, true);
  view.setUint32(18, opts.tiles.length, true);
  opts.tiles.forEach((tile, t) => {
    const at = 22 + t * rec;
    view.setInt16(at, tile.tx, true);
    view.setInt16(at + 2, tile.ty, true);
    const payload = out.subarray(at + 4, at + rec);
    for (const { cx, cy, value } of tile.cells) {
      const i = cy * cell + cx;
      payload[i >> 2] |= (value & 3) << (6 - 2 * (i & 3));
    }
  });
  return out;
}

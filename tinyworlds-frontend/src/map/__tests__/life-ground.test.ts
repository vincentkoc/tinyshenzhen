import { describe, expect, it } from "vitest";
import { encodeLifeGround, groundKind, parseLifeGround, roadVisible } from "../life-ground";

describe("life-ground", () => {
  const ground = parseLifeGround(
    encodeLifeGround({
      originX: 0,
      originY: 0,
      tile: 512,
      tiles: [
        {
          tx: 0,
          ty: 0,
          cells: [
            { cx: 10, cy: 20, value: 1 },
            { cx: 11, cy: 20, value: 2 },
          ],
        },
      ],
    }),
  );

  it("parses a packed tile and samples road vs building cells", () => {
    expect(ground).not.toBeNull();
    // cell 10,20 is road; each cell is 4 map px (512/128)
    expect(groundKind(ground!, 10 * 4 + 1, 20 * 4 + 1)).toBe(1);
    expect(roadVisible(ground, 10 * 4 + 1, 20 * 4 + 1)).toBe(true);
    expect(groundKind(ground!, 11 * 4 + 1, 20 * 4 + 1)).toBe(2);
    expect(roadVisible(ground, 11 * 4 + 1, 20 * 4 + 1)).toBe(false);
    expect(groundKind(ground!, 0, 0)).toBe(0);
    expect(roadVisible(ground, 0, 0)).toBe(false);
  });

  it("treats a missing mask, or a tile that was not exported, as visible", () => {
    expect(roadVisible(null, 0, 0)).toBe(true);
    expect(roadVisible(ground, 600, 0)).toBe(true);
  });

  it("rejects a buffer that is not a life-ground file", () => {
    expect(parseLifeGround(new Uint8Array([1, 2, 3]))).toBeNull();
  });
});

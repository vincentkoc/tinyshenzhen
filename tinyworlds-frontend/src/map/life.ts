import type { MapEngine, ViewState } from "./engine";
import { roadVisible, type LifeGround } from "./life-ground";

/**
 * "Life on the map": things that move over the still tiles. Ferries work the routes in
 * life.json across the water, flights (tour helicopters, a plane on approach) pass overhead
 * with their shadows on the ground, and when the view is zoomed in, light road traffic and
 * a few birds share the same layer.
 *
 * Ground traffic is clipped against a compact road/building mask so a car is hidden when
 * its road runs behind a facade. Traffic is kept light and is only drawn when zoomed in.
 */
export interface Flight {
  kind: "helicopter" | "plane";
  /** flat [lon, lat, altMetres, lon, lat, altMetres, ...] */
  path: number[];
  /** true: a closed circuit flown forever. false: flown start to end, then hidden for `pause`. */
  loop: boolean;
  /** ground metres per second */
  speed?: number;
  /** seconds between runs when `loop` is false */
  pause?: number;
}

export type TrafficKind = "car" | "bus" | "bike";

export interface TrafficRoute {
  kind: TrafficKind;
  /** flat [lon, lat, lon, lat, ...] */
  path: number[];
  /** ground metres per second */
  speed?: number;
}

export interface BirdPath {
  /** flat [lon, lat, altMetres, ...] */
  path: number[];
  loop?: boolean;
  /** ground metres per second */
  speed?: number;
  /** seconds between runs when `loop` is false */
  pause?: number;
}

export interface LifeFile {
  ferries: { name: string; path: number[] }[];
  flights?: Flight[];
  traffic?: TrafficRoute[];
  birds?: BirdPath[];
}

/** Minimum view.scale at which each kind of mover is drawn. */
export const LIFE_MIN_SCALE = {
  ferry: 0.1,
  flight: 0.2,
  bird: 0.5,
  car: 0.6,
  bus: 0.6,
  bike: 0.6,
} as const;

/** Hard cap on how many of each kind may be drawn in one frame. */
export const LIFE_VIEW_CAPS = {
  car: 96,
  bus: 24,
  bike: 48,
  bird: 16,
} as const;

/** Caps when Save-Data is on or the link is slow. */
export const LIFE_VIEW_CAPS_THIN = {
  car: 20,
  bus: 4,
  bike: 0,
  bird: 0,
} as const;

export type LifeScaleKind = keyof typeof LIFE_MIN_SCALE;
export type LifeCapKind = keyof typeof LIFE_VIEW_CAPS;

export function lifeScaleOk(kind: LifeScaleKind, scale: number): boolean {
  return scale >= LIFE_MIN_SCALE[kind];
}

export function lifeViewCap(kind: LifeCapKind, thin: boolean): number {
  return (thin ? LIFE_VIEW_CAPS_THIN : LIFE_VIEW_CAPS)[kind];
}

/** How many movers to place on a traffic route, from its length in ground px. */
export function trafficCount(kind: TrafficKind, length: number): number {
  if (!(length > 0)) return 0;
  if (kind === "bus") return length >= 200 ? (length >= 2800 ? 2 : 1) : 0;
  if (kind === "bike") return Math.min(4, Math.max(1, Math.floor(length / 1400)));
  return Math.min(6, Math.max(1, Math.floor(length / 1400)));
}

/** Ground metres per second, and seconds out of sight between runs. */
export const FLIGHT_DEFAULTS = {
  helicopter: { speed: 60 },
  plane: { speed: 75 },
  pause: 20,
} as const;

export interface Track {
  /** map px, flat */
  pts: Float32Array;
  /** distance from the start at each point */
  cum: Float32Array;
  /** metres above the ground at each point (flights only) */
  alt?: Float32Array;
  length: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface Pose {
  x: number;
  y: number;
  dx: number;
  dy: number;
  /** metres above the ground; 0 on a track without altitudes */
  alt?: number;
}

export const HEADINGS = 16;

/**
 * Project a path into a track. `stride` is 2 for [lon, lat, ...] and 3 for [lon, lat, alt, ...];
 * a closed track returns to its first point.
 */
function makeTrack(
  engine: MapEngine,
  path: readonly number[],
  closed = false,
  stride: 2 | 3 = 2,
): Track | null {
  const points = Math.floor(path.length / stride);
  const count = points + (closed ? 1 : 0);
  if (points < 2) return null;
  const pts = new Float32Array(count * 2);
  const cum = new Float32Array(count);
  const alt = stride === 3 ? new Float32Array(count) : undefined;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const j = (i % points) * stride;
    const p = engine.projection.toMap(path[j], path[j + 1]);
    pts[i * 2] = p.x;
    pts[i * 2 + 1] = p.y;
    if (alt) alt[i] = Math.max(0, path[j + 2]);
    // distance on the ground, where a screen row counts double
    if (i > 0) cum[i] = cum[i - 1] + Math.hypot(p.x - pts[i * 2 - 2], (p.y - pts[i * 2 - 1]) * 2);
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const length = cum[count - 1];
  return length > 0 ? { pts, cum, alt, length, minX, minY, maxX, maxY } : null;
}

/** Where a traveller is after `d` ground px along a track, and which way it points. */
export function poseAt(track: Track, d: number, out: Pose): Pose {
  const { pts, cum } = track;
  let lo = 0;
  let hi = cum.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= d) lo = mid;
    else hi = mid;
  }
  const span = cum[hi] - cum[lo] || 1;
  const t = Math.min(1, Math.max(0, (d - cum[lo]) / span));
  out.dx = pts[hi * 2] - pts[lo * 2];
  out.dy = pts[hi * 2 + 1] - pts[lo * 2 + 1];
  out.x = pts[lo * 2] + out.dx * t;
  out.y = pts[lo * 2 + 1] + out.dy * t;
  out.alt = track.alt ? track.alt[lo] + (track.alt[hi] - track.alt[lo]) * t : 0;
  return out;
}

/**
 * How far along its track a flight is at time `t` (seconds), in the track's own units, or -1
 * while it is out of sight between two runs. `phase` (0…1) staggers flights that share a clock.
 */
export function flightDistance(
  length: number,
  speed: number,
  loop: boolean,
  pause: number,
  phase: number,
  t: number,
): number {
  if (!(length > 0) || !(speed > 0)) return -1;
  if (loop) return (((((t * speed) / length + phase) % 1) + 1) % 1) * length;
  const run = length / speed;
  const cycle = run + Math.max(0, pause);
  const clock = (((t + phase * cycle) % cycle) + cycle) % cycle;
  return clock <= run ? clock * speed : -1;
}

/** Heading index for a direction in map px (ground angle, so vertical motion counts double). */
export const headingOf = (dx: number, dy: number): number =>
  ((Math.round((Math.atan2(dy * 2, dx) / (Math.PI * 2)) * HEADINGS) % HEADINGS) + HEADINGS) %
  HEADINGS;

interface Livery {
  deck: string;
  hull: string;
  cabin: string;
}

type Shape = (along: number, across: number) => boolean;
/** Fill every pixel of the sprite whose ground point, `lift` px below it, is inside the shape. */
type Plot = (lift: number, colour: string, shape: Shape) => void;

/**
 * One square sprite per heading, seen from the map's camera. Shapes are given on the ground in
 * the vehicle's own axes (along its nose, across to its right) and plotted pixel by pixel, so
 * nothing is anti-aliased; `lift` raises a layer off the ground.
 */
function headingSprites(size: number, paint: (plot: Plot) => void): HTMLCanvasElement[] {
  const half = size / 2;
  return Array.from({ length: HEADINGS }, (_, index) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return canvas;
    const angle = (index / HEADINGS) * Math.PI * 2;
    const hx = Math.cos(angle);
    const hy = Math.sin(angle);
    paint((lift, colour, shape) => {
      ctx.fillStyle = colour;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const gx = x + 0.5 - half;
          const gy = (y + 0.5 - half + lift) * 2;
          if (shape(gx * hx + gy * hy, -gx * hy + gy * hx)) ctx.fillRect(x, y, 1, 1);
        }
      }
    });
    return canvas;
  });
}

/** A boat: a hull a few px tall, a deck and a cabin. */
function boatSprites(
  length: number,
  beam: number,
  tall: number,
  livery: Livery,
): HTMLCanvasElement[] {
  return headingSprites(length + tall + 6, (plot) => {
    // a pointed bow, a square stern
    const hull: Shape = (along, across) =>
      along > -length / 2 &&
      along < length / 2 &&
      Math.abs(across) < (beam / 2) * Math.min(1, (length / 2 - along) / (length * 0.22) + 0.25);
    for (let lift = 0; lift < tall; lift++) plot(lift, livery.hull, hull);
    plot(tall, livery.deck, hull);
    plot(
      tall + 1,
      livery.cabin,
      (along, across) =>
        Math.abs(along + length * 0.05) < length * 0.24 && Math.abs(across) < beam * 0.3,
    );
  });
}

const SHADOW = "rgba(20, 26, 48, 0.28)";

/**
 * A regional turboprop, about 20 m long: a high straight wing with two engines, a T of a tail.
 * Returns the aircraft and, separately, its flat shadow for the ground below.
 */
function planeSprites(): { body: HTMLCanvasElement[]; shadow: HTMLCanvasElement[] } {
  const size = 78;
  const fuselage: Shape = (along, across) =>
    along > -28 &&
    along < 28 &&
    Math.abs(across) < 3.2 * Math.min(1, (28 - along) / 9 + 0.25, (along + 28) / 17 + 0.3);
  const wing: Shape = (along, across) =>
    Math.abs(across) < 31 &&
    along > 0.5 + Math.abs(across) * 0.05 &&
    along < 9 - Math.abs(across) * 0.06;
  const tailplane: Shape = (along, across) =>
    Math.abs(across) < 11 && along > -28 && along < -22.5 - Math.abs(across) * 0.12;
  const nacelle: Shape = (along, across) =>
    Math.abs(Math.abs(across) - 11.5) < 2 && along > 3 && along < 14.5;
  const propeller: Shape = (along, across) =>
    Math.abs(Math.abs(across) - 11.5) < 5.5 && along >= 14.5 && along < 16;
  const fin: Shape = (along, across) => Math.abs(across) < 1.2 && along > -28 && along < -19;
  const cockpit: Shape = (along, across) => Math.abs(across) < 2.3 && along > 19.5 && along < 24;

  const body = headingSprites(size, (plot) => {
    plot(0, "#8f9ba8", fuselage);
    plot(1, "#c5ced6", fuselage);
    plot(2, "#f3f5f7", fuselage);
    plot(2, "#27374d", cockpit);
    plot(2, "#d9e0e6", tailplane);
    plot(2, "#99a5b1", wing);
    plot(2, "#4c5764", nacelle);
    plot(3, "#e8ecf0", wing);
    plot(3, "#5d6977", nacelle);
    plot(3, "rgba(34, 40, 52, 0.5)", propeller);
    for (let lift = 3; lift <= 8; lift++) plot(lift, lift === 8 ? "#4a8be8" : "#2f6fd6", fin);
  });
  const shadow = headingSprites(size, (plot) => {
    plot(
      0,
      SHADOW,
      (along, across) => fuselage(along, across) || wing(along, across) || tailplane(along, across),
    );
  });
  return { body, shadow };
}

/** A light tour helicopter: a short cabin, skids, a tail boom and a two-frame rotor. */
function helicopterSprites(): { body: HTMLCanvasElement[][]; shadow: HTMLCanvasElement[] } {
  const size = 42;
  const cabin: Shape = (along, across) =>
    along > -6 && along < 8 && Math.abs(across) < 4.2 * Math.min(1, (8 - along) / 5 + 0.45);
  const boom: Shape = (along, across) => along > -16 && along < -5 && Math.abs(across) < 1.1;
  const fin: Shape = (along, across) => along > -16 && along < -11 && Math.abs(across) < 3.2;
  const skid: Shape = (along, across) =>
    along > -5 && along < 7 && Math.abs(Math.abs(across) - 3.6) < 0.7;
  const rotor =
    (spread: number): Shape =>
    (along, across) =>
      Math.abs(along - 1) < 1.1 && Math.abs(across) < 16 * spread;
  const frames = [0, 1].map((frame) =>
    headingSprites(size, (plot) => {
      plot(0, "#1c2233", skid);
      plot(2, "#273a5c", boom);
      plot(3, "#35507f", cabin);
      plot(4, "#35507f", cabin);
      plot(4, "#2a3c62", fin);
      plot(5, "#bfe3f2", (along, across) => along > 2 && along < 7.5 && Math.abs(across) < 2.4);
      plot(
        8,
        frame === 0 ? "rgba(30, 34, 46, 0.85)" : "rgba(30, 34, 46, 0.4)",
        rotor(frame === 0 ? 1 : 0.45),
      );
    }),
  );
  const shadow = headingSprites(size, (plot) => {
    plot(
      0,
      SHADOW,
      (along, across) => cabin(along, across) || boom(along, across) || rotor(1)(along, across),
    );
  });
  return { body: frames, shadow };
}

type Paint = { body: string; cabin: string; trim: string };

const CAR_PAINT: Paint[] = [
  { body: "#c9ced4", cabin: "#2a3344", trim: "#d8dde3" }, // silver
  { body: "#2b2e33", cabin: "#1a1d22", trim: "#3a3e45" }, // black
  { body: "#f3f4f6", cabin: "#2c3546", trim: "#ffffff" }, // white
  { body: "#c4453a", cabin: "#2a2830", trim: "#d56a5c" }, // red
  { body: "#3b5fa0", cabin: "#1e2430", trim: "#5476b5" }, // blue
  { body: "#f0c419", cabin: "#1f1f1f", trim: "#f6d85a" }, // taxi
];

/** Vehicle body in map px. The drawn canvas is length + tall + 6. */
export const VEHICLE_BODY = {
  car: { length: 24, beam: 9, tall: 5 },
  bus: { length: 40, beam: 11, tall: 7 },
} as const;

export function vehicleCanvasSize(kind: "car" | "bus"): number {
  const body = VEHICLE_BODY[kind];
  return body.length + body.tall + 6;
}

export const BIKE_CANVAS = 20;
export const BIRD_CANVAS = 24;

function vehicleSprites(
  length: number,
  beam: number,
  tall: number,
  paint: Paint,
): HTMLCanvasElement[] {
  const halfL = length / 2;
  const halfB = beam / 2;
  const nose = (along: number) =>
    Math.min(1, (halfL - along) / (length * 0.16) + 0.7, (along + halfL) / (length * 0.1) + 0.82);
  const body: Shape = (along, across) =>
    along > -halfL && along < halfL && Math.abs(across) < halfB * nose(along);
  const wheel: Shape = (along, across) =>
    Math.abs(Math.abs(along) - length * 0.28) < length * 0.08 &&
    Math.abs(across) > halfB * 0.55 &&
    Math.abs(across) < halfB * 1.05;
  const cabin: Shape = (along, across) =>
    along > -length * 0.06 && along < length * 0.3 && Math.abs(across) < halfB * 0.62 * nose(along);
  const glass: Shape = (along, across) =>
    along > length * 0.14 && along < length * 0.3 && Math.abs(across) < halfB * 0.5 * nose(along);
  const rearGlass: Shape = (along, across) =>
    along > -length * 0.04 && along < length * 0.04 && Math.abs(across) < halfB * 0.5;
  const headlamp: Shape = (along, across) =>
    along > halfL - length * 0.08 &&
    along < halfL &&
    Math.abs(Math.abs(across) - halfB * 0.55) < beam * 0.12;
  const tail: Shape = (along, across) =>
    along < -halfL + length * 0.07 &&
    along > -halfL &&
    Math.abs(Math.abs(across) - halfB * 0.55) < beam * 0.12;
  return headingSprites(length + tall + 6, (plot) => {
    plot(
      0,
      SHADOW,
      (along, across) => Math.abs(along) < halfL + 0.9 && Math.abs(across) < halfB + 1.1,
    );
    plot(1, "#1a1c20", wheel);
    for (let lift = 1; lift < tall; lift++) plot(lift, paint.body, body);
    plot(2, "#1a1c20", wheel);
    plot(
      tall,
      paint.trim,
      (along, across) => body(along, across) && Math.abs(across) < halfB * 0.92,
    );
    plot(tall, paint.cabin, cabin);
    plot(tall + 1, "#6f889c", glass);
    plot(tall, "#5a7386", rearGlass);
    plot(Math.max(2, tall - 1), "#f2e6b8", headlamp);
    plot(Math.max(2, tall - 1), "#c4453a", tail);
  });
}

function bikeSprites(): HTMLCanvasElement[] {
  return headingSprites(BIKE_CANVAS, (plot) => {
    const wheel: Shape = (along, across) =>
      Math.abs(Math.abs(along) - 3.8) < 1.3 && Math.abs(across) < 1.4;
    const frame: Shape = (along, across) => Math.abs(along) < 4.2 && Math.abs(across) < 0.8;
    const rider: Shape = (along, across) => Math.abs(along + 0.2) < 1.6 && Math.abs(across) < 1.1;
    plot(0, SHADOW, (along, across) => Math.abs(along) < 5.8 && Math.abs(across) < 2.4);
    plot(1, "#1e2024", wheel);
    plot(2, "#3a3e46", wheel);
    plot(3, "#d4a017", frame);
    plot(5, "#3a4658", rider);
    plot(7, "#2a3038", (along, across) => Math.abs(along - 0.2) < 0.8 && Math.abs(across) < 0.8);
  });
}

function birdSprites(): { body: HTMLCanvasElement[][]; shadow: HTMLCanvasElement[] } {
  const wing: Shape = (along, across) =>
    Math.abs(across) < 9.2 && Math.abs(along) < 1.5 + (1 - Math.abs(across) / 9.2) * 1.4;
  const body: Shape = (along, across) =>
    along > -3.4 && along < 4.0 && Math.abs(across) < 1.15 * Math.min(1, (4 - along) / 2.2 + 0.4);
  const tail: Shape = (along, across) => along > -4.6 && along < -2.6 && Math.abs(across) < 1.6;
  const frames = [0, 1].map((frame) =>
    headingSprites(BIRD_CANVAS, (plot) => {
      const spread = frame === 0 ? 1 : 0.52;
      const lifted: Shape = (along, across) => wing(along, across / spread);
      plot(0, "#3a342c", body);
      plot(1, "#6a5c4a", body);
      plot(1, "#5a4e40", tail);
      plot(frame === 0 ? 1 : 4, "#8a7a64", lifted);
      plot(3, "#2a2420", (along, across) => along > 2.4 && along < 4.0 && Math.abs(across) < 0.55);
    }),
  );
  const shadow = headingSprites(BIRD_CANVAS, (plot) => {
    plot(
      0,
      SHADOW,
      (along, across) => body(along, across) || wing(along, across) || tail(along, across),
    );
  });
  return { body: frames, shadow };
}

const FERRY: Livery = { deck: "#f1efe6", hull: "#2f4f7c", cabin: "#c9d3da" };
const STATEN_ISLAND: Livery = { deck: "#f3e7d0", hull: "#e8822e", cabin: "#f6f2e6" };
const WATER_TAXI: Livery = { deck: "#f7d038", hull: "#2b2f36", cabin: "#fff3b0" };

interface Aircraft {
  kind: Flight["kind"];
  track: Track;
  loop: boolean;
  /** ground px per second */
  speed: number;
  pause: number;
  phase: number;
  /** the most the flight ever rises on screen, px */
  top: number;
}

interface Ferry {
  track: Track;
  sprites: HTMLCanvasElement[];
  /** ground px per second */
  speed: number;
  phase: number;
  pause: number;
}

/**
 * Start the life layer. Returns a function that removes it.
 */
export function createLife(
  engine: MapEngine,
  file: LifeFile,
  ground?: LifeGround | null,
): () => void {
  const big = boatSprites(30, 11, 4, FERRY);
  const orange = boatSprites(38, 13, 5, STATEN_ISLAND);
  const small = boatSprites(18, 7, 3, WATER_TAXI);

  const ferries: Ferry[] = [];
  file.ferries.forEach((route, i) => {
    const track = makeTrack(engine, route.path);
    if (!track || track.length < 400) return;
    const staten = /staten island/i.test(route.name);
    const short = track.length < 2600;
    ferries.push({
      track,
      sprites: staten ? orange : short ? small : big,
      speed: staten ? 62 : short ? 44 : 54,
      phase: (i * 0.618034) % 1,
      pause: 5,
    });
  });

  // metres → the track's units: ground px, where a screen row counts double
  const { k, kz } = engine.manifest.geo;
  const pxPerMetre = k * Math.SQRT2;
  const risePerMetre = Number.isFinite(kz) && kz > 0 ? kz : k * Math.sqrt(1.5);
  const flights: Aircraft[] = [];
  (file.flights ?? []).forEach((flight, i) => {
    const track = makeTrack(engine, flight.path, flight.loop, 3);
    if (!track) return;
    flights.push({
      kind: flight.kind,
      track,
      loop: flight.loop,
      speed: (flight.speed ?? FLIGHT_DEFAULTS[flight.kind].speed) * pxPerMetre,
      pause: flight.pause ?? FLIGHT_DEFAULTS.pause,
      phase: (i * 0.37) % 1,
      top: Math.max(...(track.alt ?? [0])) * risePerMetre,
    });
  });
  const plane = flights.some((f) => f.kind === "plane") ? planeSprites() : null;
  const chopper = flights.some((f) => f.kind === "helicopter") ? helicopterSprites() : null;

  interface RoadMover {
    kind: TrafficKind;
    track: Track;
    sprites: HTMLCanvasElement[];
    speed: number;
    phase: number;
  }

  const defaultSpeed: Record<TrafficKind, number> = { car: 13, bus: 10, bike: 5 };
  const carBody = VEHICLE_BODY.car;
  const busBody = VEHICLE_BODY.bus;
  const carSets = CAR_PAINT.map((paint) =>
    vehicleSprites(carBody.length, carBody.beam, carBody.tall, paint),
  );
  const busSets = [
    vehicleSprites(busBody.length, busBody.beam, busBody.tall, {
      body: "#2f8f8a",
      cabin: "#e8f2f2",
      trim: "#3aa8a2",
    }),
    vehicleSprites(busBody.length, busBody.beam, busBody.tall, {
      body: "#d6b23a",
      cabin: "#2a2a2a",
      trim: "#e8c85c",
    }),
  ];
  const bikeSet = bikeSprites();
  const traffic: RoadMover[] = [];
  (file.traffic ?? []).forEach((route, ri) => {
    const track = makeTrack(engine, route.path);
    if (!track) return;
    const n = trafficCount(route.kind, track.length);
    const base = (route.speed ?? defaultSpeed[route.kind]) * pxPerMetre;
    for (let i = 0; i < n; i++) {
      const sprites =
        route.kind === "bus"
          ? busSets[(ri + i) % busSets.length]
          : route.kind === "bike"
            ? bikeSet
            : carSets[(ri * 3 + i) % carSets.length];
      traffic.push({
        kind: route.kind,
        track,
        sprites,
        speed: base * (0.88 + ((ri * 5 + i * 7) % 9) * 0.025),
        phase: (ri * 0.618 + i * 0.37) % 1,
      });
    }
  });

  interface BirdMover {
    track: Track;
    loop: boolean;
    speed: number;
    pause: number;
    phase: number;
    top: number;
  }
  const birdArt = (file.birds?.length ?? 0) > 0 ? birdSprites() : null;
  const birds: BirdMover[] = [];
  (file.birds ?? []).forEach((bird, i) => {
    const track = makeTrack(engine, bird.path, bird.loop === true, 3);
    if (!track) return;
    birds.push({
      track,
      loop: bird.loop === true,
      speed: (bird.speed ?? 11) * pxPerMetre,
      pause: bird.pause ?? 8,
      phase: (i * 0.41) % 1,
      top: Math.max(...(track.alt ?? [0])) * risePerMetre,
    });
  });

  const pose: Pose = { x: 0, y: 0, dx: 1, dy: 0 };

  const draw = (ctx: CanvasRenderingContext2D, view: Readonly<ViewState>, timeMs: number): void => {
    const t = timeMs / 1000;
    const margin = 64;
    const thin = engine.thinLife;
    const drawn: Record<LifeCapKind, number> = { car: 0, bus: 0, bike: 0, bird: 0 };

    // ---- road traffic: out and back along the route
    for (const mover of traffic) {
      if (!lifeScaleOk(mover.kind, view.scale)) continue;
      const cap = lifeViewCap(mover.kind, thin);
      if (cap <= 0 || drawn[mover.kind] >= cap) continue;
      const { track } = mover;
      if (
        track.maxX < view.left - 32 ||
        track.minX > view.right + 32 ||
        track.maxY < view.top - 32 ||
        track.minY > view.bottom + 32
      )
        continue;
      const cycle = track.length * 2;
      const dist = (((t * mover.speed + mover.phase * cycle) % cycle) + cycle) % cycle;
      const back = dist >= track.length;
      const d = back ? cycle - dist : dist;
      poseAt(track, d, pose);
      if (
        pose.x < view.left - 16 ||
        pose.x > view.right + 16 ||
        pose.y < view.top - 16 ||
        pose.y > view.bottom + 16
      )
        continue;
      if (!roadVisible(ground, pose.x, pose.y)) continue;
      const sign = back ? -1 : 1;
      const sprite = mover.sprites[headingOf(pose.dx * sign, pose.dy * sign)];
      drawn[mover.kind]++;
      ctx.drawImage(
        sprite,
        Math.round(pose.x - sprite.width / 2),
        Math.round(pose.y - sprite.height / 2),
      );
    }

    // ---- ferries: out, a pause at the slip, back
    if (lifeScaleOk("ferry", view.scale)) {
      for (const ferry of ferries) {
        const { track } = ferry;
        if (
          track.maxX < view.left - margin ||
          track.minX > view.right + margin ||
          track.maxY < view.top - margin ||
          track.minY > view.bottom + margin
        )
          continue;
        const leg = track.length / ferry.speed + ferry.pause;
        const clock = (t + ferry.phase * leg * 2) % (leg * 2);
        const back = clock >= leg;
        const along = Math.min(1, (back ? clock - leg : clock) / (leg - ferry.pause));
        const d = (back ? 1 - along : along) * track.length;
        poseAt(track, d, pose);
        const sign = back ? -1 : 1;
        const heading = headingOf(pose.dx * sign, pose.dy * sign);
        const sprite = ferry.sprites[heading];
        const x = Math.round(pose.x - sprite.width / 2);
        const y = Math.round(pose.y - sprite.height / 2);
        if (along > 0.01 && along < 0.99) {
          // the wake: foam falling behind, fading as it goes
          const len = Math.hypot(pose.dx, pose.dy * 2) || 1;
          const ux = (pose.dx / len) * sign;
          const uy = ((pose.dy * 2) / len) * sign;
          for (let i = 1; i <= 6; i++) {
            const back = sprite.width * 0.32 + i * 5 + ((t * 20) % 5);
            const spread = ((i * 7919 + Math.floor(t * 4)) % 3) - 1 + (i % 2 ? i * 0.5 : -i * 0.5);
            ctx.fillStyle = `rgba(214, 238, 244, ${0.62 - i * 0.09})`;
            ctx.fillRect(
              Math.round(pose.x - ux * back + -uy * spread),
              Math.round(pose.y - (uy * back) / 2 + (ux * spread) / 2),
              2,
              1,
            );
          }
        }
        ctx.drawImage(sprite, x, y);
      }
    }

    // ---- birds: a short arc and a shadow on the ground
    if (birdArt && lifeScaleOk("bird", view.scale)) {
      const cap = lifeViewCap("bird", thin);
      for (const bird of birds) {
        if (cap <= 0 || drawn.bird >= cap) break;
        const { track } = bird;
        if (
          track.maxX < view.left - bird.top / 1.05 - 24 ||
          track.minX > view.right + 24 ||
          track.maxY < view.top - 24 ||
          track.minY - bird.top > view.bottom + 24
        )
          continue;
        const d = flightDistance(track.length, bird.speed, bird.loop, bird.pause, bird.phase, t);
        if (d < 0) continue;
        poseAt(track, d, pose);
        const rise = (pose.alt ?? 0) * risePerMetre;
        const reach = rise / 1.05;
        if (
          pose.x < view.left - reach - 16 ||
          pose.x > view.right + 16 ||
          pose.y < view.top - 16 ||
          pose.y - rise > view.bottom + 16
        )
          continue;
        const heading = headingOf(pose.dx, pose.dy);
        const frame = Math.floor(t * 8) % 2;
        const sprite = birdArt.body[frame][heading];
        const half = sprite.width / 2;
        const sx = Math.round(pose.x + reach);
        const y = Math.round(pose.y);
        const top = Math.round(pose.y - rise);
        drawn.bird++;
        ctx.drawImage(birdArt.shadow[heading], Math.round(sx - half), Math.round(y - half));
        ctx.drawImage(sprite, Math.round(pose.x - half), Math.round(top - half));
      }
    }

    // ---- flights: a shadow on the ground, the machine above it
    if (lifeScaleOk("flight", view.scale)) {
      for (const flight of flights) {
        const { track } = flight;
        if (
          track.maxX < view.left - flight.top / 1.05 - 60 ||
          track.minX > view.right + 60 ||
          track.maxY < view.top - 60 ||
          track.minY - flight.top > view.bottom + 60
        )
          continue;
        const d = flightDistance(
          track.length,
          flight.speed,
          flight.loop,
          flight.pause,
          flight.phase,
          t,
        );
        if (d < 0) continue;
        poseAt(track, d, pose);
        const rise = (pose.alt ?? 0) * risePerMetre;
        // the sun is low on the left: a shadow lands to the right of what casts it
        const reach = rise / 1.05;
        if (
          pose.x < view.left - reach - 60 ||
          pose.x > view.right + 60 ||
          pose.y < view.top - 40 ||
          pose.y - rise > view.bottom + 40
        )
          continue;
        const x = Math.round(pose.x);
        const y = Math.round(pose.y);
        const sx = Math.round(pose.x + reach);
        const top = Math.round(pose.y - rise);

        if (flight.kind === "plane" && plane) {
          const heading = headingOf(pose.dx, pose.dy);
          const sprite = plane.body[heading];
          const half = sprite.width / 2;
          ctx.drawImage(plane.shadow[heading], Math.round(sx - half), Math.round(y - half));
          ctx.drawImage(sprite, Math.round(x - half), Math.round(top - half));
          continue;
        }

        if (chopper) {
          const heading = headingOf(pose.dx, pose.dy);
          const frame = Math.floor(t * 14) % 2;
          const sprite = chopper.body[frame][heading];
          const half = sprite.width / 2;
          ctx.drawImage(chopper.shadow[heading], Math.round(sx - half), Math.round(y - half));
          ctx.drawImage(sprite, Math.round(x - half), Math.round(top - half));
        }
      }
    }
  };

  return engine.addSceneLayer(draw);
}

export type CellState = "s" | "d" | "b" | "c" | "*" | "X" | null;

export type Phase = "placement" | "playing" | "finished";

export interface GameState {
  gameId: number;
  phase: Phase;
  currentTurn: string;
  winner: string | null;
  placedShipsA: number;
  placedShipsB: number;
  movesRemainingA: number;
  movesRemainingB: number;
  sonarRemainingA: number;
  sonarRemainingB: number;
  error?: string;
}

export interface BoardData {
  grid: CellState[][];
  width: number;
  height: number;
}

export interface FireResult {
  hit?: boolean;
  coordinate?: string;
  shipName?: string;
  sunk?: boolean;
  gameOver?: boolean;
  winner?: string;
  computerTurn?: ComputerTurnResult;
  error?: string;
}

export interface ComputerTurnResult {
  actionType: "fire" | "sonar";
  coordinate: string;
  hit?: boolean;
  shipName?: string;
  sunk?: boolean;
  gameOver?: boolean;
  winner?: string;
  submarines?: number;
  destroyers?: number;
  battleships?: number;
  carriers?: number;
}

export interface SonarResult {
  submarines?: number;
  destroyers?: number;
  battleships?: number;
  carriers?: number;
  computerTurn?: ComputerTurnResult;
  error?: string;
}

export interface MoveResult {
  success?: boolean;
  shipName?: string;
  computerTurn?: ComputerTurnResult;
  error?: string;
}

export type ShipName = "Submarine" | "Destroyer" | "Battleship" | "Carrier";

export interface ShipInfo {
  name: ShipName;
  size: number;
  orientations: string[];
  shape: "rectangle" | "tshape" | "zshape";
  color: string;
  label: string;
}

export const SHIP_CATALOG: Record<ShipName, ShipInfo> = {
  Submarine: {
    name: "Submarine",
    size: 2,
    orientations: ["H", "V"],
    shape: "rectangle",
    color: "var(--sub-cyan)",
    label: "SUB",
  },
  Destroyer: {
    name: "Destroyer",
    size: 3,
    orientations: ["H", "V"],
    shape: "rectangle",
    color: "var(--des-green)",
    label: "DES",
  },
  Battleship: {
    name: "Battleship",
    size: 4,
    orientations: ["U", "R", "D", "L"],
    shape: "tshape",
    color: "var(--bat-magenta)",
    label: "BAT",
  },
  Carrier: {
    name: "Carrier",
    size: 7,
    orientations: ["U", "R", "D", "L"],
    shape: "zshape",
    color: "var(--car-amber)",
    label: "CAR",
  },
};

export const ROW_LABELS = "ABCDEFGHIJKLMNOPQRST".split("");

export function coordStr(row: number, col: number): string {
  return `${ROW_LABELS[row]}${col}`;
}

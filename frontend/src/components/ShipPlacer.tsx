"use client";

import { ShipName, SHIP_CATALOG } from "@/lib/types";

const ORIENTATION_LABELS: Record<string, string> = {
  H: "H",
  V: "V",
  U: "UP",
  R: "RT",
  D: "DN",
  L: "LT",
};

interface ShipPlacerProps {
  shipName: ShipName;
  selectedOrientation: string;
  onOrientationChange: (o: string) => void;
  placedCount: number;
  totalShips: number;
}

export default function ShipPlacer({
  shipName,
  selectedOrientation,
  onOrientationChange,
  placedCount,
  totalShips,
}: ShipPlacerProps) {
  const ship = SHIP_CATALOG[shipName];

  return (
    <div
      className="w-60 animate-float-in terminal-panel p-4"
    >
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <span
          className="text-[9px] uppercase tracking-[0.2em]"
          style={{ color: "var(--phosphor-faint)" }}
        >
          Deploy Unit
        </span>
        <span
          className="text-[9px] font-bold"
          style={{ color: "var(--phosphor-dim)" }}
        >
          {placedCount + 1}/{totalShips}
        </span>
      </div>

      {/* Progress bar */}
      <div className="flex gap-0.5 mb-4">
        {Array.from({ length: totalShips }, (_, i) => (
          <div
            key={i}
            className="h-1 flex-1 transition-colors duration-300"
            style={{
              background:
                i < placedCount
                  ? "var(--phosphor)"
                  : i === placedCount
                  ? "var(--amber)"
                  : "var(--crt-border)",
            }}
          />
        ))}
      </div>

      {/* Ship name */}
      <h3
        className="text-lg font-bold tracking-tight mb-0.5"
        style={{ color: ship.color, fontFamily: "'Orbitron', sans-serif" }}
      >
        {shipName.toUpperCase()}
      </h3>
      <p className="text-[10px] mb-4" style={{ color: "var(--text-dim)" }}>
        {ship.size} cells &middot;{" "}
        {ship.shape === "rectangle"
          ? "Standard"
          : ship.shape === "tshape"
          ? "T-Shape"
          : "Z-Shape"}
      </p>

      {/* Orientation selector */}
      <div className="flex gap-1.5 mb-4">
        {ship.orientations.map((o) => (
          <button
            key={o}
            onClick={() => onOrientationChange(o)}
            className="px-2.5 py-1.5 text-[10px] font-bold tracking-wider transition-all duration-150"
            style={{
              background:
                selectedOrientation === o
                  ? "var(--phosphor)"
                  : "var(--crt-surface)",
              color:
                selectedOrientation === o
                  ? "var(--crt-black)"
                  : "var(--text-dim)",
              border: `1px solid ${
                selectedOrientation === o
                  ? "var(--phosphor)"
                  : "var(--crt-border)"
              }`,
            }}
          >
            {ORIENTATION_LABELS[o]}
          </button>
        ))}
      </div>

      {/* Instructions */}
      <div
        className="text-[9px] leading-4 pt-3"
        style={{
          color: "var(--text-ghost)",
          borderTop: "1px solid var(--crt-border)",
        }}
      >
        Click grid to place. Marker = anchor point.
      </div>
    </div>
  );
}

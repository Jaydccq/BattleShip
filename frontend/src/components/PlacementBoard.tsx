"use client";

import { useState, useCallback, useMemo } from "react";
import Board from "./Board";
import { CellState, ShipName, SHIP_CATALOG } from "@/lib/types";

function rotateShape(
  upShape: [number, number][],
  orientation: string
): [number, number][] {
  let shape = [...upShape.map(([r, c]) => [r, c] as [number, number])];
  const turns =
    orientation === "U" ? 0 : orientation === "R" ? 1 : orientation === "D" ? 2 : 3;
  for (let t = 0; t < turns; t++) {
    shape = shape.map(([r, c]) => [c, -r]);
  }
  const minR = Math.min(...shape.map(([r]) => r));
  const minC = Math.min(...shape.map(([, c]) => c));
  return shape.map(([r, c]) => [r - minR, c - minC]);
}

function getShipCells(
  shipName: ShipName,
  row: number,
  col: number,
  orientation: string
): [number, number][] {
  const ship = SHIP_CATALOG[shipName];
  const cells: [number, number][] = [];

  if (ship.shape === "rectangle") {
    const w = orientation === "H" ? ship.size : 1;
    const h = orientation === "V" ? ship.size : 1;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        cells.push([row + r, col + c]);
      }
    }
  } else if (ship.shape === "tshape") {
    const upShape: [number, number][] = [
      [0, 1],
      [1, 0],
      [1, 1],
      [1, 2],
    ];
    const rotated = rotateShape(upShape, orientation);
    for (const [dr, dc] of rotated) cells.push([row + dr, col + dc]);
  } else if (ship.shape === "zshape") {
    const upShape: [number, number][] = [
      [0, 0],
      [1, 0],
      [2, 0],
      [2, 1],
      [3, 1],
      [4, 1],
      [5, 1],
    ];
    const rotated = rotateShape(upShape, orientation);
    for (const [dr, dc] of rotated) cells.push([row + dr, col + dc]);
  }
  return cells;
}

interface PlacementBoardProps {
  grid: CellState[][];
  shipName: ShipName;
  orientation: string;
  onPlace: (row: number, col: number) => void;
}

export default function PlacementBoard({
  grid,
  shipName,
  orientation,
  onPlace,
}: PlacementBoardProps) {
  const [hoverPos, setHoverPos] = useState<[number, number] | null>(null);

  const hoverCells = useMemo(() => {
    if (!hoverPos) return new Set<string>();
    const cells = getShipCells(shipName, hoverPos[0], hoverPos[1], orientation);
    return new Set(cells.map(([r, c]) => `${r},${c}`));
  }, [hoverPos, shipName, orientation]);

  const handleClick = useCallback(
    (row: number, col: number) => {
      onPlace(row, col);
    },
    [onPlace]
  );

  return (
    <div
      onMouseMove={(e) => {
        const target = e.target as HTMLElement;
        const btn = target.closest("button");
        if (!btn) return;
        const row = btn.parentElement
          ? Array.from(btn.parentElement.children).indexOf(btn) - 1
          : -1;
        const rowDiv = btn.parentElement;
        const rowIdx = rowDiv?.parentElement
          ? Array.from(rowDiv.parentElement.children).indexOf(rowDiv) - 1
          : -1;
        if (rowIdx >= 0 && row >= 0) setHoverPos([rowIdx, row]);
      }}
      onMouseLeave={() => setHoverPos(null)}
    >
      <Board
        grid={grid}
        title="Your Fleet"
        isEnemy={false}
        onClick={handleClick}
        highlightCells={hoverCells}
      />
    </div>
  );
}

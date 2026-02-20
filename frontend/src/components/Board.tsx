"use client";

import { CellState, ROW_LABELS } from "@/lib/types";
import { motion } from "framer-motion";

const SHIP_CHARS = new Set(["s", "d", "b", "c"]);

function isHit(cell: CellState, isEnemy: boolean): boolean {
  if (cell === "*") return true;
  if (isEnemy && cell && SHIP_CHARS.has(cell)) return true;
  return false;
}

// Map ship char to its CSS color variable
function shipColor(cell: CellState): string | null {
  if (cell === "s") return "var(--sub-cyan)";
  if (cell === "d") return "var(--des-green)";
  if (cell === "b") return "var(--bat-magenta)";
  if (cell === "c") return "var(--car-amber)";
  return null;
}

function getCellClasses(cell: CellState, isEnemy: boolean): string {
  if (isHit(cell, isEnemy)) {
    // On enemy board, hits carry the ship char — use ship-specific color
    if (isEnemy && cell && SHIP_CHARS.has(cell)) {
      if (cell === "s") return "bg-[var(--sub-cyan)]/40 border-[var(--sub-cyan)]/50";
      if (cell === "d") return "bg-[var(--des-green)]/40 border-[var(--des-green)]/50";
      if (cell === "b") return "bg-[var(--bat-magenta)]/40 border-[var(--bat-magenta)]/50";
      if (cell === "c") return "bg-[var(--car-amber)]/40 border-[var(--car-amber)]/50";
    }
    // Self board hits ('*') stay red
    return "bg-[var(--hit-red)] border-[var(--hit-red)]/40";
  }
  if (cell === "X") return "bg-[var(--miss-mark)] border-[var(--crt-border)]";
  if (!isEnemy) {
    if (cell === "s") return "bg-[var(--sub-cyan)]/25 border-[var(--sub-cyan)]/30";
    if (cell === "d") return "bg-[var(--des-green)]/25 border-[var(--des-green)]/30";
    if (cell === "b") return "bg-[var(--bat-magenta)]/25 border-[var(--bat-magenta)]/30";
    if (cell === "c") return "bg-[var(--car-amber)]/25 border-[var(--car-amber)]/30";
  }
  return "cell-water";
}

function getCellContent(cell: CellState, isEnemy: boolean): string {
  if (isHit(cell, isEnemy)) {
    // Enemy board: show ship letter; self board ('*'): show ✖
    if (isEnemy && cell && SHIP_CHARS.has(cell)) return cell.toUpperCase();
    return "\u2716";
  }
  if (cell === "X") return "\u00B7";
  if (!isEnemy && cell) return cell.toUpperCase();
  return "";
}

function getCellColor(cell: CellState, isEnemy: boolean): string {
  if (isHit(cell, isEnemy)) {
    // Enemy hits: use ship color; self hits: red
    if (isEnemy && cell) {
      const sc = shipColor(cell);
      if (sc) return sc;
    }
    return "var(--hit-red)";
  }
  if (cell === "X") return "var(--text-ghost)";
  if (!isEnemy) {
    const sc = shipColor(cell);
    if (sc) return sc;
  }
  return "var(--text-ghost)";
}

interface BoardProps {
  grid: CellState[][];
  title: string;
  isEnemy: boolean;
  onClick?: (row: number, col: number) => void;
  highlightCells?: Set<string>;
  disabled?: boolean;
}

export default function Board({
  grid,
  title,
  isEnemy,
  onClick,
  highlightCells,
  disabled,
}: BoardProps) {
  const interactive = !!onClick && !disabled;

  return (
    <div className="flex flex-col items-center">
      {/* Title bar */}
      <div className="mb-2 w-full">
        <div className="flex items-center gap-2 mb-1.5">
          <div
            className="w-1.5 h-1.5 rounded-full"
            style={{
              background: isEnemy ? "var(--hit-red)" : "var(--phosphor)",
              boxShadow: isEnemy
                ? "0 0 6px var(--hit-red)"
                : "0 0 6px var(--phosphor)",
            }}
          />
          <h3
            className="text-[10px] uppercase tracking-[0.25em] font-semibold"
            style={{ color: isEnemy ? "var(--hit-red)" : "var(--phosphor-dim)" }}
          >
            {title}
          </h3>
        </div>
        <div
          className="h-px"
          style={{
            background: isEnemy
              ? "linear-gradient(90deg, var(--hit-red), transparent 60%)"
              : "linear-gradient(90deg, var(--phosphor-ghost), transparent 60%)",
            opacity: 0.5,
          }}
        />
      </div>

      {/* Board frame */}
      <div
        className="p-px"
        style={{
          border: `1px solid ${isEnemy ? "rgba(255,0,64,0.15)" : "var(--crt-border)"}`,
          background: "var(--crt-black)",
          boxShadow: isEnemy
            ? "0 0 20px rgba(255,0,64,0.05)"
            : "0 0 20px rgba(0,255,65,0.03)",
        }}
      >
        {/* Column headers */}
        <div className="flex">
          <div className="w-6 h-5" />
          {Array.from({ length: grid[0]?.length || 10 }, (_, i) => (
            <div
              key={i}
              className="w-6 h-5 flex items-center justify-center text-[8px]"
              style={{ color: "var(--text-ghost)" }}
            >
              {i}
            </div>
          ))}
        </div>

        {/* Grid rows */}
        {grid.map((row, r) => (
          <div key={r} className="flex">
            {/* Row label */}
            <div
              className="w-6 h-6 flex items-center justify-center text-[8px]"
              style={{ color: "var(--text-ghost)" }}
            >
              {ROW_LABELS[r]}
            </div>

            {/* Cells */}
            {row.map((cell, c) => {
              const key = `${r},${c}`;
              const isHighlighted = highlightCells?.has(key);
              const classes = getCellClasses(cell, isEnemy);
              const content = getCellContent(cell, isEnemy);
              const color = getCellColor(cell, isEnemy);
              const hit = isHit(cell, isEnemy);

              return (
                <motion.button
                  key={c}
                  className={`
                    w-6 h-6 border text-[8px] font-bold flex items-center justify-center
                    ${classes}
                    ${isHighlighted ? "!bg-[var(--phosphor)]/15 !border-[var(--phosphor)]/40" : ""}
                    ${interactive ? "cursor-target hover:!bg-[var(--phosphor-trace)] hover:!border-[var(--phosphor-ghost)]" : "cursor-default"}
                    transition-colors duration-75
                  `}
                  style={
                    hit
                      ? {
                          boxShadow:
                            isEnemy && cell && SHIP_CHARS.has(cell)
                              ? `0 0 6px ${color}50, inset 0 0 4px ${color}25`
                              : "0 0 6px rgba(255,0,64,0.3), inset 0 0 4px rgba(255,0,64,0.15)",
                        }
                      : undefined
                  }
                  onClick={() => onClick?.(r, c)}
                  disabled={disabled || !onClick}
                  whileHover={interactive ? { scale: 1.1 } : undefined}
                  whileTap={interactive ? { scale: 0.92 } : undefined}
                  initial={hit ? { scale: 1.5, opacity: 0 } : false}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ type: "spring", stiffness: 500, damping: 25 }}
                >
                  <span style={{ color }}>{content}</span>
                </motion.button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

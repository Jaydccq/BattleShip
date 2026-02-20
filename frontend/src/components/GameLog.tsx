"use client";

import { useRef, useEffect } from "react";

interface GameLogProps {
  messages: string[];
}

function getLogColor(msg: string): string {
  if (msg.includes("Hit") || msg.includes("SUNK")) return "var(--hit-red)";
  if (msg.includes("Miss")) return "var(--text-dim)";
  if (msg.includes("SONAR") || msg.includes("Sonar")) return "var(--phosphor)";
  if (msg.includes("MOVE") || msg.includes("Moved")) return "var(--amber)";
  if (msg.includes("ENEMY")) return "var(--hit-red)";
  if (msg.includes("Deployed")) return "var(--phosphor-dim)";
  return "var(--text-dim)";
}

export default function GameLog({ messages }: GameLogProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  return (
    <div className="terminal-panel p-3 max-h-48 overflow-y-auto w-full">
      {/* Header */}
      <div className="flex items-center gap-2 mb-2 pb-2" style={{ borderBottom: "1px solid var(--crt-border)" }}>
        <div className="w-1 h-1 rounded-full bg-[var(--phosphor)] animate-pulse-glow" />
        <span
          className="text-[9px] uppercase tracking-[0.25em]"
          style={{ color: "var(--phosphor-faint)" }}
        >
          Battle Log
        </span>
        <span className="text-[9px] ml-auto" style={{ color: "var(--text-ghost)" }}>
          {messages.length} entries
        </span>
      </div>

      {messages.length === 0 && (
        <div className="text-[10px] py-2" style={{ color: "var(--text-ghost)" }}>
          &gt; Awaiting orders<span className="animate-blink">_</span>
        </div>
      )}

      {messages.map((msg, i) => (
        <div
          key={i}
          className="text-[10px] py-0.5 flex gap-2"
          style={{ color: getLogColor(msg) }}
        >
          <span style={{ color: "var(--text-ghost)" }}>
            {String(i + 1).padStart(2, "0")}
          </span>
          <span>{msg}</span>
        </div>
      ))}
      <div ref={bottomRef} />
    </div>
  );
}

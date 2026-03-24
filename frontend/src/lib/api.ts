function resolveBaseUrl(): string {
  const configuredUrl = process.env.NEXT_PUBLIC_API_URL?.trim();

  if (configuredUrl) {
    const normalizedUrl = configuredUrl.replace(/\/+$/, "");
    if (normalizedUrl.endsWith("/api/game")) {
      return normalizedUrl;
    }
    if (normalizedUrl.endsWith("/api")) {
      return `${normalizedUrl}/game`;
    }
    return `${normalizedUrl}/api/game`;
  }

  if (process.env.NODE_ENV !== "production") {
    return "/api/game";
  }

  throw new Error(
    "NEXT_PUBLIC_API_URL is required in production. Point it to the Spring backend origin so the Vercel frontend can reach the AI game service."
  );
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await res.text();

  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text) as unknown;
    } catch {
      throw new Error(`Unexpected non-JSON response from ${url} (${res.status}).`);
    }
  }

  if (!res.ok) {
    const error =
      typeof payload === "object" &&
      payload !== null &&
      "error" in payload &&
      typeof payload.error === "string"
        ? payload.error
        : `Request to ${url} failed with status ${res.status}.`;
    throw new Error(error);
  }

  return payload as T;
}

export async function createGame(vsComputer: boolean) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<{ gameId: number; phase: string }>(baseUrl, {
    method: "POST",
    body: JSON.stringify({ vsComputer }),
  });
}

export async function getGameState(gameId: number) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<import("./types").GameState>(`${baseUrl}/${gameId}`);
}

export async function getBoard(
  gameId: number,
  player: string,
  view: "self" | "enemy"
) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<import("./types").BoardData>(
    `${baseUrl}/${gameId}/board/${player}?view=${view}`
  );
}

export async function getShipsToPlace(gameId: number, player: string) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<{
    totalShips: number;
    placedCount: number;
    nextShip: string;
    allShips: string[];
  }>(`${baseUrl}/${gameId}/ships/${player}`);
}

export async function placeShip(
  gameId: number,
  player: string,
  shipName: string,
  placement: string
) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<{ success?: boolean; phase?: string; error?: string }>(
    `${baseUrl}/${gameId}/place`,
    {
      method: "POST",
      body: JSON.stringify({ player, shipName, placement }),
    }
  );
}

export async function fireAt(
  gameId: number,
  player: string,
  coordinate: string
) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<import("./types").FireResult>(`${baseUrl}/${gameId}/fire`, {
    method: "POST",
    body: JSON.stringify({ player, coordinate }),
  });
}

export async function moveShip(
  gameId: number,
  player: string,
  from: string,
  newPlacement: string
) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<import("./types").MoveResult>(`${baseUrl}/${gameId}/move`, {
    method: "POST",
    body: JSON.stringify({ player, from, newPlacement }),
  });
}

export async function sonarScan(
  gameId: number,
  player: string,
  center: string
) {
  const baseUrl = resolveBaseUrl();
  return fetchJson<import("./types").SonarResult>(
    `${baseUrl}/${gameId}/sonar`,
    {
      method: "POST",
      body: JSON.stringify({ player, center }),
    }
  );
}

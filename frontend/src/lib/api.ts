const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL
    ? `${process.env.NEXT_PUBLIC_API_URL}/api/game`
    : "/api/game";

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  return res.json() as Promise<T>;
}

export async function createGame(vsComputer: boolean) {
  return fetchJson<{ gameId: number; phase: string }>(BASE_URL, {
    method: "POST",
    body: JSON.stringify({ vsComputer }),
  });
}

export async function getGameState(gameId: number) {
  return fetchJson<import("./types").GameState>(`${BASE_URL}/${gameId}`);
}

export async function getBoard(
  gameId: number,
  player: string,
  view: "self" | "enemy"
) {
  return fetchJson<import("./types").BoardData>(
    `${BASE_URL}/${gameId}/board/${player}?view=${view}`
  );
}

export async function getShipsToPlace(gameId: number, player: string) {
  return fetchJson<{
    totalShips: number;
    placedCount: number;
    nextShip: string;
    allShips: string[];
  }>(`${BASE_URL}/${gameId}/ships/${player}`);
}

export async function placeShip(
  gameId: number,
  player: string,
  shipName: string,
  placement: string
) {
  return fetchJson<{ success?: boolean; phase?: string; error?: string }>(
    `${BASE_URL}/${gameId}/place`,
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
  return fetchJson<import("./types").FireResult>(`${BASE_URL}/${gameId}/fire`, {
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
  return fetchJson<import("./types").MoveResult>(`${BASE_URL}/${gameId}/move`, {
    method: "POST",
    body: JSON.stringify({ player, from, newPlacement }),
  });
}

export async function sonarScan(
  gameId: number,
  player: string,
  center: string
) {
  return fetchJson<import("./types").SonarResult>(
    `${BASE_URL}/${gameId}/sonar`,
    {
      method: "POST",
      body: JSON.stringify({ player, center }),
    }
  );
}

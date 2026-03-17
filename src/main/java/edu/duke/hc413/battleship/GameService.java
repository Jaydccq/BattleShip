package edu.duke.hc413.battleship;

import org.springframework.stereotype.Service;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

@Service
public class GameService {
    private final ConcurrentHashMap<Long, GameSession> games = new ConcurrentHashMap<>();
    private final AtomicLong idCounter = new AtomicLong(1);

    public static class GameSession {
        public final long id;
        public final Board<Character> boardA;
        public final Board<Character> boardB;
        public final V2ShipFactory factory = new V2ShipFactory();
        public String phase = "placement";
        public String currentTurn = "A";
        public String winner = null;
        public int placedShipsA = 0;
        public int placedShipsB = 0;
        public int movesRemainingA = 3;
        public int movesRemainingB = 3;
        public int sonarRemainingA = 3;
        public int sonarRemainingB = 3;
        public boolean isComputerB = false;
        public ComputerAiState computerStateB = null;

        public final List<String> shipsToPlace = List.of(
            "Submarine", "Submarine",
            "Destroyer", "Destroyer", "Destroyer",
            "Battleship", "Battleship", "Battleship",
            "Carrier", "Carrier"
        );

        public GameSession(long id) {
            this.id = id;
            this.boardA = new BattleShipBoard<>(10, 20, 'X');
            this.boardB = new BattleShipBoard<>(10, 20, 'X');
        }
    }

    public GameSession createGame(boolean computerOpponent) {
        long id = idCounter.getAndIncrement();
        GameSession session = new GameSession(id);
        session.isComputerB = computerOpponent;
        if (computerOpponent) {
            session.computerStateB = new ComputerAiState(session.boardA.getHeight(), session.boardA.getWidth());
        }
        games.put(id, session);
        return session;
    }

    public GameSession getGame(long id) {
        return games.get(id);
    }

    public Board<Character> getBoard(GameSession game, String player) {
        return player.equals("A") ? game.boardA : game.boardB;
    }

    public String placeShip(GameSession game, String player, String shipName, String placementStr) {
        Board<Character> board = getBoard(game, player);
        int placed = player.equals("A") ? game.placedShipsA : game.placedShipsB;

        if (placed >= game.shipsToPlace.size()) {
            return "All ships already placed";
        }

        String expectedShip = game.shipsToPlace.get(placed);
        if (!expectedShip.equals(shipName)) {
            return "Expected to place " + expectedShip + " but got " + shipName;
        }

        try {
            Placement p = new Placement(placementStr);
            Ship<Character> ship = createShip(game.factory, shipName, p);
            String error = board.tryAddShip(ship);
            if (error != null) return error;

            if (player.equals("A")) {
                game.placedShipsA++;
            } else {
                game.placedShipsB++;
            }

            if (game.placedShipsA >= 10 && game.placedShipsB >= 10) {
                game.phase = "playing";
            }
            return null;
        } catch (IllegalArgumentException e) {
            return "Invalid placement: " + e.getMessage();
        }
    }

    private Ship<Character> createShip(V2ShipFactory factory, String name, Placement p) {
        if (name.equals("Submarine")) {
            return factory.makeSubmarine(p);
        } else if (name.equals("Destroyer")) {
            return factory.makeDestroyer(p);
        } else if (name.equals("Battleship")) {
            return factory.makeBattleship(p);
        } else if (name.equals("Carrier")) {
            return factory.makeCarrier(p);
        } else {
            throw new IllegalArgumentException("Unknown ship: " + name);
        }
    }

    public Map<String, Object> fire(GameSession game, String player, String coordinateStr) {
        if (!game.phase.equals("playing")) {
            return Map.of("error", "Game is not in playing phase");
        }
        if (!game.currentTurn.equals(player)) {
            return Map.of("error", "Not your turn");
        }

        Board<Character> enemyBoard = getBoard(game, player.equals("A") ? "B" : "A");
        try {
            Coordinate c = new Coordinate(coordinateStr);
            Ship<Character> hit = enemyBoard.fireAt(c);

            Map<String, Object> result = new HashMap<>();
            result.put("hit", hit != null);
            result.put("coordinate", coordinateStr);
            if (hit != null) {
                result.put("shipName", hit.getName());
                result.put("sunk", hit.isSunk());
            }

            if (enemyBoard.playerAllShipsSunk()) {
                game.phase = "finished";
                game.winner = player;
                result.put("gameOver", true);
                result.put("winner", player);
            } else {
                result.put("gameOver", false);
                game.currentTurn = player.equals("A") ? "B" : "A";
            }
            return result;
        } catch (IllegalArgumentException e) {
            return Map.of("error", "Invalid coordinate: " + e.getMessage());
        }
    }

    public Map<String, Object> moveShip(GameSession game, String player, String fromStr, String newPlacementStr) {
        if (!game.phase.equals("playing")) return Map.of("error", "Game not in playing phase");
        if (!game.currentTurn.equals(player)) return Map.of("error", "Not your turn");

        int movesRemaining = player.equals("A") ? game.movesRemainingA : game.movesRemainingB;
        if (movesRemaining <= 0) return Map.of("error", "No moves remaining");

        Board<Character> board = getBoard(game, player);
        try {
            Coordinate from = new Coordinate(fromStr);
            Ship<Character> oldShip = board.getShipAt(from);
            if (oldShip == null) return Map.of("error", "No ship at that coordinate");

            Placement newP = new Placement(newPlacementStr);
            Ship<Character> newShip = createShip(game.factory, oldShip.getName(), newP);

            List<Boolean> hitPattern = new ArrayList<>();
            for (Coordinate c : oldShip.getCoordinatesInOrder()) {
                hitPattern.add(oldShip.wasHitAt(c));
            }

            board.removeShip(oldShip);
            String error = board.tryAddShip(newShip);
            if (error != null) {
                board.tryAddShip(oldShip);
                return Map.of("error", error);
            }

            int i = 0;
            for (Coordinate c : newShip.getCoordinatesInOrder()) {
                if (i < hitPattern.size() && hitPattern.get(i)) {
                    newShip.recordHitAt(c);
                }
                i++;
            }

            if (player.equals("A")) game.movesRemainingA--;
            else game.movesRemainingB--;

            game.currentTurn = player.equals("A") ? "B" : "A";
            return Map.of("success", true, "shipName", oldShip.getName());
        } catch (IllegalArgumentException e) {
            return Map.of("error", "Invalid move: " + e.getMessage());
        }
    }

    public Map<String, Object> sonarScan(GameSession game, String player, String centerStr) {
        if (!game.phase.equals("playing")) return Map.of("error", "Game not in playing phase");
        if (!game.currentTurn.equals(player)) return Map.of("error", "Not your turn");

        int sonarRemaining = player.equals("A") ? game.sonarRemainingA : game.sonarRemainingB;
        if (sonarRemaining <= 0) return Map.of("error", "No sonar scans remaining");

        Board<Character> enemyBoard = getBoard(game, player.equals("A") ? "B" : "A");
        try {
            Coordinate center = new Coordinate(centerStr);
            int submarines = 0, destroyers = 0, battleships = 0, carriers = 0;

            for (int r = center.getRow() - 3; r <= center.getRow() + 3; r++) {
                for (int c = center.getColumn() - 3; c <= center.getColumn() + 3; c++) {
                    if (Math.abs(r - center.getRow()) + Math.abs(c - center.getColumn()) > 3) continue;
                    if (r < 0 || r >= enemyBoard.getHeight() || c < 0 || c >= enemyBoard.getWidth()) continue;
                    Ship<Character> ship = enemyBoard.getShipAt(new Coordinate(r, c));
                    if (ship == null) continue;
                    String shipNameLower = ship.getName().toLowerCase();
                    if (shipNameLower.equals("submarine")) {
                        submarines++;
                    } else if (shipNameLower.equals("destroyer")) {
                        destroyers++;
                    } else if (shipNameLower.equals("battleship")) {
                        battleships++;
                    } else if (shipNameLower.equals("carrier")) {
                        carriers++;
                    }
                }
            }

            if (player.equals("A")) game.sonarRemainingA--;
            else game.sonarRemainingB--;

            game.currentTurn = player.equals("A") ? "B" : "A";
            return Map.of(
                "submarines", submarines, "destroyers", destroyers,
                "battleships", battleships, "carriers", carriers
            );
        } catch (IllegalArgumentException e) {
            return Map.of("error", "Invalid coordinate: " + e.getMessage());
        }
    }

    public List<List<Character>> getBoardGrid(Board<Character> board, boolean isSelf) {
        List<List<Character>> grid = new ArrayList<>();
        for (int r = 0; r < board.getHeight(); r++) {
            List<Character> row = new ArrayList<>();
            for (int c = 0; c < board.getWidth(); c++) {
                Character cell = isSelf ? board.whatIsAtForSelf(new Coordinate(r, c))
                                        : board.whatIsAtForEnemy(new Coordinate(r, c));
                row.add(cell);
            }
            grid.add(row);
        }
        return grid;
    }
}

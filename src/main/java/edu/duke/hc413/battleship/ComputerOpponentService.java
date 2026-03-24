package edu.duke.hc413.battleship;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.HashMap;
import java.util.Map;

@Service
public class ComputerOpponentService {
    private static final Logger LOGGER = LoggerFactory.getLogger(ComputerOpponentService.class);

    private final ComputerActionSelector primarySelector;
    private final ComputerActionSelector fallbackSelector;

    @Autowired
    public ComputerOpponentService(
            RlComputerActionSelector primarySelector,
            FirstAvailableFireActionSelector fallbackSelector
    ) {
        this((ComputerActionSelector) primarySelector, fallbackSelector);
    }

    ComputerOpponentService(
            ComputerActionSelector primarySelector,
            ComputerActionSelector fallbackSelector
    ) {
        this.primarySelector = primarySelector;
        this.fallbackSelector = fallbackSelector;
    }

    public Map<String, Object> takeTurn(GameService.GameSession game) {
        if (!"playing".equals(game.phase)) {
            return Map.of("error", "Game is not in playing phase");
        }
        if (!"B".equals(game.currentTurn)) {
            return Map.of("error", "It is not the computer's turn");
        }

        if (game.computerStateB == null) {
            game.computerStateB = new ComputerAiState(game.boardA.getHeight(), game.boardA.getWidth());
        }

        ComputerAction action = chooseAction(game);
        if (action.type() == ComputerActionType.SONAR) {
            return executeSonar(game, game.computerStateB, action);
        }
        return executeFire(game, action);
    }

    private ComputerAction chooseAction(GameService.GameSession game) {
        ComputerAction primary = null;
        try {
            primary = primarySelector.selectAction(game, game.computerStateB);
        } catch (Exception e) {
            LOGGER.warn("RL selector failed; using fallback selector: {}", e.getMessage());
        }
        if (isValidAction(game.boardA, game.computerStateB, primary)) {
            return primary;
        }
        if (primary != null) {
            LOGGER.warn(
                    "RL selector returned invalid action {} at ({}, {}); using fallback selector",
                    primary.type(),
                    primary.row(),
                    primary.col()
            );
        }

        try {
            ComputerAction fallback = fallbackSelector.selectAction(game, game.computerStateB);
            if (isValidAction(game.boardA, game.computerStateB, fallback)) {
                return fallback;
            }
        } catch (Exception e) {
            LOGGER.error("Fallback selector failed: {}", e.getMessage(), e);
        }

        throw new IllegalStateException("No valid computer action available");
    }

    private boolean isValidAction(Board<Character> enemyBoard, ComputerAiState state, ComputerAction action) {
        if (action == null || action.type() == null) {
            return false;
        }
        if (action.row() < 0 || action.row() >= enemyBoard.getHeight()) {
            return false;
        }
        if (action.col() < 0 || action.col() >= enemyBoard.getWidth()) {
            return false;
        }

        Coordinate target = new Coordinate(action.row(), action.col());
        if (action.type() == ComputerActionType.SONAR) {
            return state.getSonarRemaining() > 0;
        }
        return enemyBoard.whatIsAtForEnemy(target) == null;
    }

    private Map<String, Object> executeFire(GameService.GameSession game, ComputerAction action) {
        Board<Character> enemyBoard = game.boardA;
        Coordinate target = new Coordinate(action.row(), action.col());
        Ship<Character> hit = enemyBoard.fireAt(target);

        Map<String, Object> result = new HashMap<>();
        result.put("actionType", "fire");
        result.put("coordinate", formatCoordinate(action.row(), action.col()));
        result.put("hit", hit != null);

        if (hit != null) {
            result.put("shipName", hit.getName());
            result.put("sunk", hit.isSunk());
        }

        if (enemyBoard.playerAllShipsSunk()) {
            game.phase = "finished";
            game.winner = "B";
            result.put("gameOver", true);
            result.put("winner", "B");
            return result;
        }

        game.currentTurn = "A";
        result.put("gameOver", false);
        return result;
    }

    private Map<String, Object> executeSonar(GameService.GameSession game, ComputerAiState state, ComputerAction action) {
        Map<String, Integer> counts = scanEnemyBoard(game.boardA, action.row(), action.col());
        state.recordSonarScan(action.row(), action.col(), counts);

        game.currentTurn = "A";

        Map<String, Object> result = new HashMap<>();
        result.put("actionType", "sonar");
        result.put("coordinate", formatCoordinate(action.row(), action.col()));
        result.put("submarines", counts.get("submarines"));
        result.put("destroyers", counts.get("destroyers"));
        result.put("battleships", counts.get("battleships"));
        result.put("carriers", counts.get("carriers"));
        return result;
    }

    private Map<String, Integer> scanEnemyBoard(Board<Character> enemyBoard, int centerRow, int centerCol) {
        int submarines = 0;
        int destroyers = 0;
        int battleships = 0;
        int carriers = 0;

        for (int r = centerRow - 3; r <= centerRow + 3; r++) {
            for (int c = centerCol - 3; c <= centerCol + 3; c++) {
                if (Math.abs(r - centerRow) + Math.abs(c - centerCol) > 3) {
                    continue;
                }
                if (r < 0 || r >= enemyBoard.getHeight() || c < 0 || c >= enemyBoard.getWidth()) {
                    continue;
                }
                Ship<Character> ship = enemyBoard.getShipAt(new Coordinate(r, c));
                if (ship == null) {
                    continue;
                }
                String shipName = ship.getName().toLowerCase();
                if (shipName.equals("submarine")) {
                    submarines++;
                } else if (shipName.equals("destroyer")) {
                    destroyers++;
                } else if (shipName.equals("battleship")) {
                    battleships++;
                } else if (shipName.equals("carrier")) {
                    carriers++;
                }
            }
        }

        Map<String, Integer> counts = new HashMap<>();
        counts.put("submarines", submarines);
        counts.put("destroyers", destroyers);
        counts.put("battleships", battleships);
        counts.put("carriers", carriers);
        return counts;
    }

    private String formatCoordinate(int row, int col) {
        return "" + (char) ('A' + row) + col;
    }
}

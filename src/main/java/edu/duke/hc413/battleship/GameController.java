package edu.duke.hc413.battleship;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.bind.annotation.*;
import java.util.*;

@RestController
@RequestMapping("/api/game")
public class GameController {
    private static final Logger LOGGER = LoggerFactory.getLogger(GameController.class);
    private static final int COMPUTER_PLACEMENT_MAX_ATTEMPTS = 50;

    private final GameService gameService;
    private final ComputerOpponentService computerOpponentService;

    public GameController(GameService gameService, ComputerOpponentService computerOpponentService) {
        this.gameService = gameService;
        this.computerOpponentService = computerOpponentService;
    }

    @PostMapping
    public Map<String, Object> createGame(@RequestBody Map<String, Object> body) {
        boolean vsComputer = Boolean.TRUE.equals(body.get("vsComputer"));
        GameService.GameSession game = gameService.createGame(vsComputer);

        if (vsComputer) {
            autoPlaceComputerShips(game);
        }

        return Map.of("gameId", game.id, "phase", game.phase);
    }

    private void autoPlaceComputerShips(GameService.GameSession game) {
        int expectedShips = game.shipsToPlace.size();
        Exception lastFailure = null;

        for (int attempt = 1; attempt <= COMPUTER_PLACEMENT_MAX_ATTEMPTS; attempt++) {
            clearBoard(game.boardB);
            ComputerPlayer cp = new ComputerPlayer("B", game.boardB, System.out, game.factory);
            try {
                cp.doPlacementPhase();
                int actualShips = countDistinctShips(game.boardB);
                if (actualShips == expectedShips) {
                    game.placedShipsB = actualShips;
                    if (game.placedShipsA >= expectedShips) {
                        game.phase = "playing";
                    }
                    return;
                }
                lastFailure = new IllegalStateException(
                        "Computer placement incomplete: expected " + expectedShips + " ships but found " + actualShips
                );
            } catch (Exception e) {
                lastFailure = e;
                LOGGER.warn("Computer placement attempt {} failed: {}", attempt, e.getMessage());
            }
        }

        throw new IllegalStateException(
                "Computer failed to place all ships after " + COMPUTER_PLACEMENT_MAX_ATTEMPTS + " attempts",
                lastFailure
        );
    }

    private void clearBoard(Board<Character> board) {
        for (Ship<Character> ship : collectDistinctShips(board)) {
            board.removeShip(ship);
        }
    }

    private int countDistinctShips(Board<Character> board) {
        return collectDistinctShips(board).size();
    }

    private Set<Ship<Character>> collectDistinctShips(Board<Character> board) {
        Set<Ship<Character>> ships = new HashSet<>();
        for (int r = 0; r < board.getHeight(); r++) {
            for (int c = 0; c < board.getWidth(); c++) {
                Ship<Character> ship = board.getShipAt(new Coordinate(r, c));
                if (ship != null) {
                    ships.add(ship);
                }
            }
        }
        return ships;
    }

    @GetMapping("/{id}")
    public Map<String, Object> getGameState(@PathVariable long id) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");
        Map<String, Object> state = new HashMap<>();
        state.put("gameId", game.id);
        state.put("phase", game.phase);
        state.put("currentTurn", game.currentTurn);
        state.put("winner", game.winner);
        state.put("placedShipsA", game.placedShipsA);
        state.put("placedShipsB", game.placedShipsB);
        state.put("movesRemainingA", game.movesRemainingA);
        state.put("movesRemainingB", game.movesRemainingB);
        state.put("sonarRemainingA", game.sonarRemainingA);
        state.put("sonarRemainingB", game.sonarRemainingB);
        return state;
    }

    @GetMapping("/{id}/board/{player}")
    public Map<String, Object> getBoard(@PathVariable long id,
                                         @PathVariable String player,
                                         @RequestParam(defaultValue = "self") String view) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");
        Board<Character> board = gameService.getBoard(game, player);
        boolean isSelf = view.equals("self");
        List<List<Character>> grid = gameService.getBoardGrid(board, isSelf);
        return Map.of("grid", grid, "width", board.getWidth(), "height", board.getHeight());
    }

    @GetMapping("/{id}/ships/{player}")
    public Map<String, Object> getShipsToPlace(@PathVariable long id, @PathVariable String player) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");
        int placed = player.equals("A") ? game.placedShipsA : game.placedShipsB;
        String nextShip = placed < game.shipsToPlace.size() ? game.shipsToPlace.get(placed) : null;
        return Map.of(
            "totalShips", game.shipsToPlace.size(),
            "placedCount", placed,
            "nextShip", nextShip != null ? nextShip : "",
            "allShips", game.shipsToPlace
        );
    }

    @PostMapping("/{id}/place")
    public Map<String, Object> placeShip(@PathVariable long id, @RequestBody Map<String, String> body) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");
        String error = gameService.placeShip(game, body.get("player"), body.get("shipName"), body.get("placement"));
        if (error != null) return Map.of("error", error);
        return Map.of("success", true, "phase", game.phase);
    }

    @PostMapping("/{id}/fire")
    public Map<String, Object> fire(@PathVariable long id, @RequestBody Map<String, String> body) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");

        Map<String, Object> result = gameService.fire(game, body.get("player"), body.get("coordinate"));

        if (game.isComputerB && game.currentTurn.equals("B") && game.phase.equals("playing")) {
            result = new HashMap<>(result);
            result.put("computerTurn", computerOpponentService.takeTurn(game));
        }

        return result;
    }

    @PostMapping("/{id}/move")
    public Map<String, Object> moveShip(@PathVariable long id, @RequestBody Map<String, String> body) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");

        Map<String, Object> result = gameService.moveShip(game, body.get("player"), body.get("from"), body.get("newPlacement"));

        if (game.isComputerB && game.currentTurn.equals("B") && game.phase.equals("playing")) {
            result = new HashMap<>(result);
            result.put("computerTurn", computerOpponentService.takeTurn(game));
        }

        return result;
    }

    @PostMapping("/{id}/sonar")
    public Map<String, Object> sonarScan(@PathVariable long id, @RequestBody Map<String, String> body) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");

        Map<String, Object> result = gameService.sonarScan(game, body.get("player"), body.get("center"));

        if (game.isComputerB && game.currentTurn.equals("B") && game.phase.equals("playing")) {
            result = new HashMap<>(result);
            result.put("computerTurn", computerOpponentService.takeTurn(game));
        }

        return result;
    }
}

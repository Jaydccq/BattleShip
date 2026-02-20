package edu.duke.hc413.battleship;

import org.springframework.web.bind.annotation.*;
import java.util.*;

@RestController
@RequestMapping("/api/game")
public class GameController {
    private final GameService gameService;

    public GameController(GameService gameService) {
        this.gameService = gameService;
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
        ComputerPlayer cp = new ComputerPlayer("B", game.boardB, System.out, game.factory);
        try { cp.doPlacementPhase(); } catch (Exception ignored) {}
        game.placedShipsB = 10;
        if (game.placedShipsA >= 10) game.phase = "playing";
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
            result.put("computerTurn", doComputerTurn(game));
        }

        return result;
    }

    private Map<String, Object> doComputerTurn(GameService.GameSession game) {
        for (int r = 0; r < game.boardA.getHeight(); r++) {
            for (int c = 0; c < game.boardA.getWidth(); c++) {
                Coordinate target = new Coordinate(r, c);
                Character cellState = game.boardA.whatIsAtForEnemy(target);
                if (cellState == null) {
                    Ship<Character> hit = game.boardA.fireAt(target);
                    Map<String, Object> computerResult = new HashMap<>();
                    computerResult.put("coordinate", "" + (char)('A' + r) + c);
                    computerResult.put("hit", hit != null);
                    if (hit != null) {
                        computerResult.put("shipName", hit.getName());
                        computerResult.put("sunk", hit.isSunk());
                    }
                    if (game.boardA.playerAllShipsSunk()) {
                        game.phase = "finished";
                        game.winner = "B";
                        computerResult.put("gameOver", true);
                    } else {
                        game.currentTurn = "A";
                    }
                    return computerResult;
                }
            }
        }
        return Map.of();
    }

    @PostMapping("/{id}/move")
    public Map<String, Object> moveShip(@PathVariable long id, @RequestBody Map<String, String> body) {
        GameService.GameSession game = gameService.getGame(id);
        if (game == null) return Map.of("error", "Game not found");

        Map<String, Object> result = gameService.moveShip(game, body.get("player"), body.get("from"), body.get("newPlacement"));

        if (game.isComputerB && game.currentTurn.equals("B") && game.phase.equals("playing")) {
            result = new HashMap<>(result);
            result.put("computerTurn", doComputerTurn(game));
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
            result.put("computerTurn", doComputerTurn(game));
        }

        return result;
    }
}

package edu.duke.hc413.battleship;

import org.springframework.stereotype.Component;

@Component
public class FirstAvailableFireActionSelector implements ComputerActionSelector {
    @Override
    public ComputerAction selectAction(GameService.GameSession game, ComputerAiState state) {
        Board<Character> enemyBoard = game.boardA;
        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                Coordinate target = new Coordinate(r, c);
                if (enemyBoard.whatIsAtForEnemy(target) == null) {
                    return new ComputerAction(ComputerActionType.FIRE, r, c);
                }
            }
        }
        throw new IllegalStateException("No available fire action for computer opponent");
    }
}

package edu.duke.hc413.battleship;

@FunctionalInterface
public interface ComputerActionSelector {
    ComputerAction selectAction(GameService.GameSession game, ComputerAiState state) throws Exception;
}

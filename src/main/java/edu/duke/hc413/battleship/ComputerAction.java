package edu.duke.hc413.battleship;

public class ComputerAction {
    private final ComputerActionType type;
    private final int row;
    private final int col;

    public ComputerAction(ComputerActionType type, int row, int col) {
        this.type = type;
        this.row = row;
        this.col = col;
    }

    public ComputerActionType type() {
        return type;
    }

    public int row() {
        return row;
    }

    public int col() {
        return col;
    }
}

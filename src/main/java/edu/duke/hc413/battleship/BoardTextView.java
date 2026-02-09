package edu.duke.hc413.battleship;

import java.util.function.Function;

/**
 * @author HongxiChen
 * @version 1.0 2/3/26
 *
 */

public class BoardTextView {
    /**
     * board instance displayed by this text view
     */
    private final Board<Character> toDisplay;


    /**
     * Create a text view for the given board
     * @param toDisplay is the board to render
     * @throws IllegalArgumentException when board dimensions exceed 10x26
     */
    public BoardTextView(Board<Character> toDisplay) {
        this.toDisplay = toDisplay;
        if (toDisplay.getWidth() > 10 || toDisplay.getHeight() > 26) {
            throw new IllegalArgumentException(
                    "Board must be no larger than 10x26, but is " + toDisplay.getWidth() + "x" + toDisplay.getHeight());
        }
    }

    /**
     * Build header line for the board view
     *   0|1|2|3|4|5|6|7|8|9
     * @return header text with column numbers separated by '|'
     */
    String makeHeader() {
        StringBuilder ans = new StringBuilder("  ");
        String sep = "";
        for (int i = 0; i < toDisplay.getWidth(); i++) {
            ans.append(sep);
            ans.append(i);
            sep = "|";
        }
        ans.append("\n");
        return ans.toString();
    }

    /**
     * A  | | | | | | | | |  A
     * @param getSquareFn get the display info
     * @return board text including top and bottom headers
     */
    protected String displayAnyBoard(Function<Coordinate, Character> getSquareFn) {
        StringBuilder sb = new StringBuilder();
        String header = makeHeader();
        sb.append(header);
        for (int r = 0; r < toDisplay.getHeight(); r++) {
            char rowLetter = (char) ('A' + r);
            sb.append(rowLetter).append(' ');
            for (int c = 0; c < toDisplay.getWidth(); c++) {
                Character ch = getSquareFn.apply(new Coordinate(r, c));
                sb.append(ch == null ? ' ' : ch);
                if (c != toDisplay.getWidth() - 1) {
                    sb.append('|');
                }
            }
            sb.append(' ').append(rowLetter).append("\n");
        }
        sb.append(header);
        return sb.toString();
    }

    /**
     * @return textual display for this player's own board
     */
    public String displayMyOwnBoard() {
        return displayAnyBoard((c) -> toDisplay.whatIsAtForSelf(c));
    }


    /**
     * @return textual display for the enemy board
     */
    public String displayEnemyBoard() {
        return displayAnyBoard((c) -> toDisplay.whatIsAtForEnemy(c));
    }

}

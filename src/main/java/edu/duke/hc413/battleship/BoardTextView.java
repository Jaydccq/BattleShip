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
     * @param toDisplay is the board 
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
     * Build the text for a board using the given function to get the display character 
     * A  | | | | | | | | |  A
     * @param getSquareFn function to get the display info for each coordinate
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
     * Display the player's own board
     * @return display for this player's own board
     */
    public String displayMyOwnBoard() {
        return displayAnyBoard((c) -> toDisplay.whatIsAtForSelf(c));
    }

    /**
     * Display the enemy's board
     * @return display for the enemy board
     */
    public String displayEnemyBoard() {
        return displayAnyBoard((c) -> toDisplay.whatIsAtForEnemy(c));
    }

    /**
     * Display my own board on the left and enemy board on the right.
     * @param enemyView view of enemy board
     * @param myHeader title shown above the left board
     * @param enemyHeader title shown above the right board
     * @return combined side-by-side board display
     */
    public String displayMyBoardWithEnemyNextToIt(BoardTextView enemyView, String myHeader, String enemyHeader) {
        String[] myLines = displayMyOwnBoard().split("\n");
        String[] enemyLines = enemyView.displayEnemyBoard().split("\n");

        StringBuilder ans = new StringBuilder();

        int width = toDisplay.getWidth();
        int boardStart = 2 * width + 19;
        int headerStart = 2 * width + 22;

        ans.append(" ".repeat(5));
        ans.append(myHeader);
        ans.append(" ".repeat(Math.max(0, headerStart - (5 + myHeader.length()))));
        ans.append(enemyHeader).append("\n");

        for (int i = 0; i < myLines.length; i++) {
            ans.append(myLines[i]);
            ans.append(" ".repeat(Math.max(0, boardStart - myLines[i].length())));
            ans.append(enemyLines[i]).append("\n");
        }
        return ans.toString();
    }

}

package edu.duke.hc413.battleship;

import java.io.IOException;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/11/26
 */
public interface GamePlayer {
    /**
     * Handle the placement phase for the player
     * @throws IOException if there is an error reading input
     */
    void doPlacementPhase() throws IOException;

    /**
     * Handle one turn of this player firing at the enemy board
     * @param enemyBoard the enemy board to fire at
     * @param enemyView the view of the enemy board to display
     * @param enemyName the name of the enemy player (for display purposes)
     * @throws IOException if there is an error reading input
     */
    void playOneTurn(Board<Character> enemyBoard, BoardTextView enemyView, String enemyName) throws IOException;

    /**
     * Print this player's win message to this player's output stream.
     */
    void announceWin();

    /**
     * Get this player's name
     * @return this player's name
     */
    String getName();

    /**
     * Get this player's board
     * @return this player's board
     */
    Board<Character> getBoard();

    /**
     * Get this player's view of own board
     * @return this player's view of own board
     */
    BoardTextView getView();
}

package edu.duke.hc413.battleship;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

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

    /**
     * Get the coordinates of a ship in a consistent order
     * @param ship is the ship to inspect
     * @return ordered coordinates for this ship
     */
    default ArrayList<Coordinate> indexedCoordinates(Ship<Character> ship) {
        ArrayList<Coordinate> coords = new ArrayList<>();
        for (Coordinate c : ship.getCoordinatesInOrder()) {
            coords.add(c);
        }
        return coords;
    }

    /**
     * Capture which pieces of a ship were hit in index order
     * @param ship is the ship to inspect
     * @return hit pattern where each index matches indexedCoordinates(ship)
     */
    default ArrayList<Boolean> captureHit(Ship<Character> ship) {
        ArrayList<Boolean> ans = new ArrayList<>();
        for (Coordinate c : indexedCoordinates(ship)) {
            ans.add(ship.wasHitAt(c));
        }
        return ans;
    }

    /**
     * Apply a captured hit pattern to a ship in index order
     * @param ship is the ship to modify
     * @param hitPattern marks whether each coordinate has been hit
     */
    default void applyHit(Ship<Character> ship, List<Boolean> hitPattern) {
        List<Coordinate> coords = indexedCoordinates(ship);
        int n = Math.min(coords.size(), hitPattern.size());
        for (int i = 0; i < n; i++) {
            if (hitPattern.get(i)) {
                ship.recordHitAt(coords.get(i));
            }
        }
    }
}

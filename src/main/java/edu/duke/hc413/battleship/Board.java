package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/3/26
 */

public interface Board<T> {
    /**
     * Get the board width
     * @return the number of columns in the board
     */
    public int getWidth();

    /**
     * Get the board height
     * @return the number of rows in the board
     */
    public int getHeight();


    /**
     * Add the given ship to the board
     * @param toAdd is the ship to add
     * @return null if the ship was added successfully, otherwise a string describing
     */
    String tryAddShip(Ship<T> toAdd);

    /**
     * Return information at the given coordinate on the player's own board
     * @param where is the coordinate
     * @return the information at the given coordinate on the player's own board
     */
    T whatIsAtForSelf(Coordinate where);

    /**
     * Return information at the given coordinate on the enemy's board
     * @param where is the coordinate
     * @return the information at the given coordinate on the enemy's board
     */
    T whatIsAtForEnemy(Coordinate where);

    /**
     * Record that the given coordinate was fired at
     * @param c is the coordinate that was fired at
     * @return the ship that was hit
     */
    Ship<T> fireAt(Coordinate c);


    /**
     * Checks whether all ships are sunk.
     * @return true if every ship is sunk
     */
    boolean playerAllShipsSunk();

    /**
     * Get the ship at the given coordinate
     * @param where is the coordinate to check
     * @return the ship at the given coordinate, or null if there is no ship
     */
    Ship<T> getShipAt(Coordinate where);

    /**
     * Remove the given ship from the board
     * @param toRemove is the ship to remove
     * @return true if the ship was removed successfully, false if the ship was not found
     */
    boolean removeShip(Ship<T> toRemove);

}

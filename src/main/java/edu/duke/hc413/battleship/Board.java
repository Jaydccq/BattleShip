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
     * Get what is at the given coordinate
     * @param where is the coordinate to check
     * @return the object at that coordinate, or null if nothing is there
     */
    T whatIsAt(Coordinate where);
}

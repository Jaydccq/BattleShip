package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/3/26
 */

public interface Board {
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
<<<<<<< HEAD:app/src/main/java/edu/duke/hc413/battleship/Board.java
=======

    /**
     * Add the given ship to the board
     * @param toAdd is the ship to add
     * @return true if the ship was added successfully, false otherwise
     */
    boolean tryAddShip(Ship<T> toAdd);

    /**
     * Get what is at the given coordinate
     * @param where is the coordinate to check
     * @return the object at that coordinate, or null if nothing is there
     */
    T whatIsAt(Coordinate where);
>>>>>>> 59987ad (task9: app skeleton):src/main/java/edu/duke/hc413/battleship/Board.java
}

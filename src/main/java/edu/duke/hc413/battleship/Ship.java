package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */

public interface Ship<T> {
    /**
     * Check if this ship occupies the given coordinate
     * @param where is the Coordinate to check if this Ship occupies
     * @return true if where is inside this ship, false if not.
     */
    public boolean occupiesCoordinates(Coordinate where);

    /**
     * Check if this ship has been hit in all of its locations
     * @return true if this ship has been sunk, false otherwise.
     */
    public boolean isSunk();

    /**
     * Make this ship hit record
     * @param where the coordinates were hit
     * @throws IllegalArgumentException if where is not part of the Ship
     */
    public void recordHitAt(Coordinate where);


    /**
     * Check if this ship was hit at the specified coordinates
     * @param where is the coordinates to check
     * @return true if this ship was hit, and false otherwise    
     * @throws IllegalArgumentException if the coordinates are not part of ship
     */
    public boolean wasHitAt(Coordinate where);



    /**
     * Return information at the given coordinate
     * @param where is the coordinate 
     * @param myShip is true if the ship is on the player's own board
     * @throws IllegalArgumentException if where is not part of the Ship
     */
    public T getDisplayInfoAt(Coordinate where, boolean myShip);

    /**
     * Get the name of this Ship, such as "submarine"
     * @return the name of this ship
     */
    public String getName();

    /**
     * Get all of the Coordinates that this Ship occupies
     * @return An Iterable with the coordinates that this Ship occupies
     */
    public Iterable<Coordinate> getCoordinates();

    /**
     * Get the coordinates of this ship in the order specified by UP_SHAP
     * @return the coordinates
     */
    public Iterable<Coordinate> getCoordinatesInOrder();
}

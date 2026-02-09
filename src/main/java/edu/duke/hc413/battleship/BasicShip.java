package edu.duke.hc413.battleship;

import java.util.HashMap;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */

/**
 * Abstract ship implementation that stores its occupied coordinates and hit status
 */
public abstract class BasicShip<T> implements Ship<T> {

    /**
     * if myPieces.get(c)  is null, c is not part of this Ship
     * if myPieces.get(c)  is false, c is part of this ship and has not been hit
     * if myPieces.get(c)  is true, c is part of this ship and has been hit
     */
    protected final HashMap<Coordinate,Boolean> myPieces;
    protected final ShipDisplayInfo<T> myDisplayInfo;
    protected final ShipDisplayInfo<T> enemyDisplayInfo;


    public BasicShip(Iterable<Coordinate> where, ShipDisplayInfo<T> myDisplayInfo, ShipDisplayInfo<T> enemyDisplayInfo) {
        this.myPieces = new HashMap<>();
        for (Coordinate c : where) {
            myPieces.put(c, false);
        }
        this.myDisplayInfo = myDisplayInfo;
        this.enemyDisplayInfo = enemyDisplayInfo;
    }

    /**
     * Check if this Ship occupies the given Coordinate
     * @param where is the Coordinate to check if this Ship occupies
     */
    @Override
    public boolean occupiesCoordinates(Coordinate where) {
        return myPieces.containsKey(where);
    }


    protected void checkCoordinateInThisShip(Coordinate c) {
        if (!myPieces.containsKey(c)) {
            throw new IllegalArgumentException("This Coordinate not part of ship: " + c);
        }
    }

    /**
     * Check if this Ship has been sunk
     * @return true if all parts of this Ship have been hit
     */
    @Override
    public boolean isSunk() {
        for (Boolean hit_ship: myPieces.values()) {
            if (!hit_ship) {
                return false;
            }
        }
        return true;
    }

    /**
     * Record a hit at the given Coordinate
     * @param where is the Coordinate where the hit occurred
     */
    @Override
    public void recordHitAt(Coordinate where) {
        checkCoordinateInThisShip(where);
        myPieces.put(where, true);
    }

    /**
     * Check if the part of this Ship at the given Coordinate has been hit
     * @return true if the part at the given Coordinate has been hit
     */
    @Override
    public boolean wasHitAt(Coordinate where) {
        checkCoordinateInThisShip(where);
        return myPieces.get(where);
    }

    /**
     * Return information at the given coordinate
     * @param where is the coordinate
     * @param myShip is true if the ship is on the player's own board
     * @return the information at the given coordinate
     */
    @Override
    public T getDisplayInfoAt(Coordinate where, boolean myShip) {
        checkCoordinateInThisShip(where);
        if (myShip) {
            return myDisplayInfo.getInfo(where, myPieces.get(where));
        }
        return enemyDisplayInfo.getInfo(where, myPieces.get(where));
    }

    /**
     * Get the name of this Ship, such as "submarine"
     * @return the name of this ship
     */
    @Override
    public Iterable<Coordinate> getCoordinates() {
        return myPieces.keySet();
    }
}

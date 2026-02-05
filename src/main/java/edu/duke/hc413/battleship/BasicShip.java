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



    public BasicShip(Iterable<Coordinate> where, ShipDisplayInfo<T> myDisplayInfo) {
        this.myPieces = new HashMap<>();
        for (Coordinate c : where) {
            myPieces.put(c, false);
        }
        this.myDisplayInfo = myDisplayInfo;
    }

    /**
     * Check if this Ship occupies the given Coordinate
     * @param where is the Coordinate to check if this Ship occupies
     * @return
     */
    @Override
    public boolean occupiesCoordinates(Coordinate where) {
        return myPieces.containsKey(where);
    }


    @Override
    public boolean isSunk() {
        return false;
    }

    @Override
    public void recordHitAt(Coordinate where) {

    }

    @Override
    public boolean wasHitAt(Coordinate where) {
        return false;
    }

    @Override
    public T getDisplayInfoAt(Coordinate where) {
        if (!myPieces.containsKey(where)) {
            throw new IllegalArgumentException("Coordinate is not part of the ship");
        }
        return myDisplayInfo.getInfo(where, myPieces.get(where));
    }
}

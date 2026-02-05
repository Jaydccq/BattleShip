package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class BasicShip implements  Ship<Character> {
    private final Coordinate myLocation;

    public BasicShip(Coordinate c) {
        this.myLocation = c;
    }

    /**
     *  whether this Ship occupies the given Coordinate
     * @param where is the Coordinate to check if this Ship occupies
     * @return
     */
    @Override
    public boolean occupiesCoordinates(Coordinate where) {
        return where.equals(myLocation);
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
    public Character getDisplayInfoAt(Coordinate where) {
        return 's';
    }
}

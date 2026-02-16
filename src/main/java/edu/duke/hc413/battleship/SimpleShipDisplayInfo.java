package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/5/26
 */
public class SimpleShipDisplayInfo<T> implements ShipDisplayInfo<T> {
    private final T myData;
    private final T onHit;

    /**
     * Create a object with the given data for normal and hit
     * @param myData the data to display when the ship part is not hit
     * @param onHit  the data to display when the ship part is hit
     */
    public SimpleShipDisplayInfo(T myData, T onHit) {
        this.myData = myData;
        this.onHit = onHit;
    }

    /**
     * Get the display information based on the given coordinate or has been hit
     * @param where the coordinate of the ship 
     * @param hit whether the ship part has been hit
     * @return the display information for the ship part
     */
    @Override
    public T getInfo(Coordinate where, boolean hit) {
        return hit ? onHit : myData;
    }
}

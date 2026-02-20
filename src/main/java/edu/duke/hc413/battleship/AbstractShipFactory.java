package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/5/26
 */

/**
 * This interface represents an Abstract Factory pattern
 */
public interface AbstractShipFactory<T> {
    /**
     * Make a submarine
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship 
     */

    public Ship<T> makeSubmarine(Placement where);


    /**
     * Make a battleship
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship 
     */
    public Ship<T> makeBattleship(Placement where);

    /**
     * Make a carrier
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship
     */
    public Ship<T> makeCarrier(Placement where);

    /**
     * Make a destroyer
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship 
     */

    public Ship<T> makeDestroyer(Placement where);

}
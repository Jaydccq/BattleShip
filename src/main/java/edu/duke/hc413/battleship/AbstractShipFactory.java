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
     * Make a submarine.
     *
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship created for the submarine.
     */

    public Ship<T> makeSubmarine(Placement where);


    /**
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship created for the battleship.
     */
    public Ship<T> makeBattleship(Placement where);

    /**
     *
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship created for the carrier.
     */
    public Ship<T> makeCarrier(Placement where);

    /**
     *
     * @param where specifies the location and orientation of the ship to make
     * @return the Ship created for the destroyer.
     */

    public Ship<T> makeDestroyer(Placement where);

}
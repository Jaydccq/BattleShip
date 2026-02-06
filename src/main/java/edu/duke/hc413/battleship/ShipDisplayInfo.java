package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */


public interface ShipDisplayInfo<T> {
    T getInfo(Coordinate where, boolean hit);
}

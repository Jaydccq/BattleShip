package edu.duke.hc413.battleship;

import java.util.HashSet;
import java.util.LinkedHashSet;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */

/**
 * rectangle starting at upper-left coordinate and occupying coordinates form a width-by-height
 *
 * @param <T> the view-specific data type used to display this ship
 */
public class RectangleShip<T> extends BasicShip<T> {

    private final String name;
    /**
     * Build the set of coordinates for a rectangle
     *
     * @param upperLeft the upper-left coordinate of the rectangle
     * @param width  the rectangle width
     * @param height the rectangle height
     * @return a set containing all coordinates in the rectangle
     */
    public static HashSet<Coordinate> makeCoords(Coordinate upperLeft, int width, int height) {
        HashSet<Coordinate> coords_set = new LinkedHashSet<>();
        for (int r = 0; r < height; r++) {
            for (int c = 0; c < width; c++) {
                coords_set.add(new Coordinate(upperLeft.getRow() + r, upperLeft.getColumn() + c));
            }
        }
        return coords_set;
    }

    /**
     * Create a rectangle ship with the given upper-left coordinate, width, height, and display info
     */
    public RectangleShip(String name,Coordinate upperLeft, int width, int height, ShipDisplayInfo<T> info,ShipDisplayInfo<T> enemyInfo) {
        super(makeCoords(upperLeft, width, height),info,enemyInfo);
        this.name = name;
    }

    /**
     * Our perspective: Display data when not hit, display onHit when hit
     * Enemy perspective: Do not display (empty) when not hit, display data when hit
     *
     */
    public RectangleShip(String name,Coordinate upperLeft, int width, int height, T data, T onHit) {
        this(name,upperLeft, width, height, new SimpleShipDisplayInfo<T>(data, onHit),new SimpleShipDisplayInfo<T>(null,data));
    }

    public RectangleShip(Coordinate upperLeft, T data, T onHit) {
        this("testship", upperLeft, 1, 1, data, onHit);
    }

    @Override
    public String getName() {
        return name;
    }
}

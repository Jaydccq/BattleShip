package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public class ZShapedShip<T> extends BasicShip<T> {
    private static final int[][] UP_SHAPE = {
            {0, 0},
            {1, 0},
            {2, 0},
            {2, 1},
            {3, 0},
            {3, 1},
            {4, 1}
    };

    private final String name;

    /**
     * Create a Z-shaped ship with the given name, placement, and display info
     */
    public ZShapedShip(String name, Placement placement, ShipDisplayInfo<T> myDisplayInfo, ShipDisplayInfo<T> enemyDisplayInfo) {
        super(makeCoordsFromUpShape(UP_SHAPE, placement), myDisplayInfo, enemyDisplayInfo);
        this.name = name;
    }

    /**
     * Create a Z-shaped ship with  the given name, placement, and display data
     */
    public ZShapedShip(String name, Placement placement, T data, T onHit) {
        this(name, placement, new SimpleShipDisplayInfo<T>(data, onHit), new SimpleShipDisplayInfo<T>(null, data));
    }

    @Override
    public String getName() {
        return name;
    }
}

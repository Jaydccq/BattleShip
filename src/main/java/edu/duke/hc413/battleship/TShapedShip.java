package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public class TShapedShip<T> extends BasicShip<T> {
    private static final int[][] UP_SHAPE = {
            {0, 1},
            {1, 0},
            {1, 1},
            {1, 2}
    };

    private final String name;

    /**
     * Constructor for TShapedShip
     * @param name
     * @param placement
     * @param myDisplayInfo
     * @param enemyDisplayInfo
     */
    public TShapedShip(String name, Placement placement, ShipDisplayInfo<T> myDisplayInfo,ShipDisplayInfo<T> enemyDisplayInfo) {
        super(makeCoordsFromUpShape(UP_SHAPE, placement), myDisplayInfo, enemyDisplayInfo);
        this.name = name;
    }

    /**
     * Constructor for TShapedShip
     * @param name
     * @param placement
     * @param data
     * @param onHit
     */
    public TShapedShip(String name, Placement placement, T data, T onHit) {
        this(name, placement, new SimpleShipDisplayInfo<T>(data, onHit), new SimpleShipDisplayInfo<T>(null, data));
    }

    @Override
    public String getName() {
        return name;
    }
}

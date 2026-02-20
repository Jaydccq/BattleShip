package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public class TShapedShip<T> extends BasicShip<T> {

    //   *b      OR    B         Bbb        *b
    //   bbb           bb   OR    b     OR  bb
    //                 b                     b

    //    Up          Right      Down      Left



    private static final int[][] UP_SHAPE = {
            {0, 1},
            {1, 0},
            {1, 1},
            {1, 2}
    };

    private final String name;

    /**
     * Create a T-shaped ship with the given name, placement, and display info
     * @param name the name of the ship
     * @param placement the placement of the ship
     * @param myDisplayInfo the display info for this ship when viewed by the owner
     * @param enemyDisplayInfo the display info for this ship when viewed by the enemy
     * 
     */
    public TShapedShip(String name, Placement placement, ShipDisplayInfo<T> myDisplayInfo,ShipDisplayInfo<T> enemyDisplayInfo) {
        super(makeCoordsFromUpShape(UP_SHAPE, placement), myDisplayInfo, enemyDisplayInfo);
        this.name = name;
    }

    /**
     * Create a T-shaped ship with  the given name, placement, and display data
     * @param name the name of the ship
     * @param placement the placement of the ship
     * @param data the display data for this ship when viewed by the owner
     * @param onHit the display data for this ship when viewed by the enemy
     */
    public TShapedShip(String name, Placement placement, T data, T onHit) {
        this(name, placement, new SimpleShipDisplayInfo<T>(data, onHit), new SimpleShipDisplayInfo<T>(null, data));
    }

    @Override
    public String getName() {
        return name;
    }
}

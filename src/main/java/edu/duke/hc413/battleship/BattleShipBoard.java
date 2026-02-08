package edu.duke.hc413.battleship;

import java.util.ArrayList;

/**
 * @author HongxiChen
 * @version 1.0 2/2/26
 */



public class BattleShipBoard<T> implements Board<T> {
    /**
     * Construct a BattleShipBoard with width and height
     * @param width is the width of board.
     * @param height is the height of board.
     * @throws IllegalArgumentException if the width or height are less than or equal to zero.
     */
    private final int width;
    private final int height;
    private final ArrayList<Ship<T>> myShips;
    private final PlacementRuleChecker<T> placementChecker;


    /**
     * Construct a BattleShipBoard with width and height
     * @param width is the width of board.
     * @param height is the height of board.
     * @param placementChecker is the rule checker for placing ships.
     * @throws IllegalArgumentException if the width or height are less than or equal to zero.
     */
    public BattleShipBoard(int width, int height, PlacementRuleChecker<T> placementChecker) {
        if (width <= 0) {
            throw new IllegalArgumentException(
                    "BattleShipBoard's width must be positive but is " + width);
        }
        if (height <= 0) {
            throw new IllegalArgumentException(
                    "BattleShipBoard's height must be positive but is " + height);
        }
        this.width = width;
        this.height = height;
        this.myShips = new ArrayList<>();
        this.placementChecker = placementChecker;
    }

    public BattleShipBoard(int w, int h) {
        this(w, h, new InBoundsRuleChecker<>(new NoCollisionRuleChecker<>(null)));
    }

    @Override
    public int getWidth() {
        return width;
    }

    @Override
    public int getHeight() {
        return height;
    }


    /**
     * Add the given ship to the board
     * @param toAdd is the ship to add
     * @return null if the ship was added successfully, otherwise a string describing
     */
    @Override
    public String tryAddShip(Ship<T> toAdd) {
        String problem = placementChecker.checkPlacement(toAdd, this);
        if (problem == null) {
            myShips.add(toAdd);
        }
        return problem;
    }
    /**
     *  Tell what is at the given coordinate
     * @param where is the coordinate to check
     * @return the object at that coordinate
     */
    @Override
    public T whatIsAt(Coordinate where) {
        for (Ship<T> s : myShips) {
            if (s.occupiesCoordinates(where)) {
                return s.getDisplayInfoAt(where);
            }
        }
        return null;
    }

}

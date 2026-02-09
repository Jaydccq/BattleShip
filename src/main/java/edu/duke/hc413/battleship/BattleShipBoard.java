package edu.duke.hc413.battleship;

import java.util.ArrayList;
import java.util.HashSet;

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
    private final HashSet<Coordinate> enemyMisses;
    private final T missInfo;

    /**
     * Construct a BattleShipBoard with width and height
     * @param width is the width of board.
     * @param height is the height of board.
     * @param placementChecker is the rule checker for placing ships.
     * @throws IllegalArgumentException if the width or height are less than or equal to zero.
     */
    public BattleShipBoard(int width, int height, PlacementRuleChecker<T> placementChecker, T missInfo) {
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
        this.enemyMisses = new HashSet<>();
        this.missInfo = missInfo;
    }

    public BattleShipBoard(int w, int h, T missInfo) {
        this(w, h, new InBoundsRuleChecker<>(new NoCollisionRuleChecker<>(null)), missInfo);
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
     * Depend on self or enemy perspective
     * @param where is the coordinate
     * @param isSelf true for owner, false for enemy
     * @return the object at that coordinate
     */
    protected T whatIsAt(Coordinate where, boolean isSelf) {
        for (Ship<T> s : myShips) {
            if (s.occupiesCoordinates(where)) {
                return s.getDisplayInfoAt(where, isSelf);
            }
        }
        if (!isSelf && enemyMisses.contains(where)) {
            return missInfo;
        }
        return null;
    }


    @Override
    public T whatIsAtForSelf(Coordinate where) {
        return whatIsAt(where, true);
    }

    @Override
    public T whatIsAtForEnemy(Coordinate where) {
        return whatIsAt(where, false);
    }

    /**
     * Fire at the given coordinate
     * @param c is the coordinate to attack
     * @return the ship that was hit, or null
     */
    @Override
    public Ship<T> fireAt(Coordinate c) {
        for (Ship<T> s : myShips) {
            if (s.occupiesCoordinates(c)) {
                s.recordHitAt(c);
                return s;
            }
        }
        enemyMisses.add(c);
        return null;
    }

    /**
     * Check if all ships are sunk
     * @return
     */
    @Override
    public boolean playerAllShipsSunk() {
        for (Ship<T> s : myShips) {
            if (!s.isSunk()) {
                return false;
            }
        }
        return true;

    }

}

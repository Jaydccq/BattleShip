package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/2/26
 */



public class BattleShipBoard implements Board {
    /**
     * Constructs a BattleShipBoard with the specified width and height
     * @param width is the width of the newly constructed board.
     * @param height is the height of the newly constructed board.
     * @throws IllegalArgumentException if the width or height are less than or equal to zero.
     */
    int width;
    int height;

    public BattleShipBoard(int width, int height) {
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
    }

    @Override
    public int getWidth() {
        return width;
    }

    @Override
    public int getHeight() {
        return height;
    }


}

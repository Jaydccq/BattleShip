package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/2/26
 */



public class BattleShipBoard implements Board {
    /**
<<<<<<< HEAD:app/src/main/java/edu/duke/hc413/battleship/BattleShipBoard.java
     * Constructs a BattleShipBoard with the specified width and height
     * @param width is the width of the newly constructed board.
     * @param height is the height of the newly constructed board.
=======
     * Construct a BattleShipBoard with width and height
     * @param width is the width of board.
     * @param height is the height of board.
>>>>>>> 59987ad (task9: app skeleton):src/main/java/edu/duke/hc413/battleship/BattleShipBoard.java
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


<<<<<<< HEAD:app/src/main/java/edu/duke/hc413/battleship/BattleShipBoard.java
=======
    /**
     * Add the given ship to the board
     * @param toAdd is the ship to add
     * @return
     */
    @Override
    public boolean tryAddShip(Ship<T> toAdd) {
        myShips.add(toAdd);
        return true;
    }

    /**
     *  Tell what is at the given coordinate
     * @param where is the coordinate to check
     * @return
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


>>>>>>> 59987ad (task9: app skeleton):src/main/java/edu/duke/hc413/battleship/BattleShipBoard.java
}

package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class Coordinate {
    private final int row;
    private final int column;

    /**
     * Construct a coordinate
     * @param row
     * @param column
     */
    public Coordinate(int row, int column) {
        this.row = row;
        this.column = column;
    }

    /**
     * Construct a coordinate from a two-character description A0
     * @param descr coordinate string in letter + digit
     * @throws IllegalArgumentException when input is null or not in valid format
     */
    public Coordinate(String descr) {
        if (descr == null || descr.length() != 2) {
            throw new IllegalArgumentException("Coordinate must have length 2");
        }
        char rowLetter = Character.toUpperCase(descr.charAt(0));
        char colChar = descr.charAt(1);
        if (rowLetter < 'A' || rowLetter > 'Z') {
            throw new IllegalArgumentException("Row must be A-Z");
        }
        if (colChar < '0' || colChar > '9') {
            throw new IllegalArgumentException("Column must be 0-9");
        }
        this.row = rowLetter - 'A';
        this.column = colChar - '0';
    }

    /**
     * get row index
     */
    public int getRow() {
        return row;
    }

    /**
     * get column index
     */
    public int getColumn() {
        return column;
    }

    /**
     * Check whether this coordinate equals another object
     * @param o object to compare
     * @return true when object is same row and column
     */
    @Override
    public boolean equals(Object o) {
        if (o != null && o.getClass().equals(getClass())) {
            Coordinate c = (Coordinate) o;
            return row == c.row && column == c.column;
        }
        return false;
    }

    /**
     * Generate hash code based on string representation
     * @return hash code value
     */
    @Override
    public int hashCode() {
        return toString().hashCode();
    }

    /**
     * Generate string representation 
     * @return string in (row, column) format
     */
    @Override
    public String toString() {
        return "(" + row + ", " + column + ")";
    }
}

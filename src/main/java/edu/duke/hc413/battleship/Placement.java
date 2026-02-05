package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class Placement {
    /**
     * Starting coordinate for this placement.
     */
    private final Coordinate where;

    /**
     * Orientation character for this placement.
     */
    private final char orientation;

    /**
     * Constructs a placement
     * @param where starting coordinate
     * @param orientation orientation character
     */
    public  Placement(Coordinate where, char orientation) {
        this.where = where;
        this.orientation = Character.toUpperCase(orientation);
    }

    /**
     * Constructs a placement from A0V
     *
     * @param descr placement text in coordinate + orientation format
     * @throws IllegalArgumentException when description length is not 3
     */
    public Placement(String descr) {
        if ( descr == null|| descr.length() != 3 ) {
            throw new IllegalArgumentException("Placement string must have length 3");
        }

        this.where = new Coordinate(descr.substring(0,2));
        this.orientation = Character.toUpperCase(descr.charAt(2));
    }

    /**
     * Returns the starting coordinate
     */
    public Coordinate getWhere() {
        return where;
    }

    /**
     * Returns the orientation character
     */
    public char getOrientation() {
        return orientation;
    }

    /**
     * Returns a printable representation of this placement
     * @return string in "(coordinate, orientation)" format
     */
    @Override
    public String toString() {
        return "(" + where.toString() + ", " + orientation + ")";
    }

    /**
     * Returns hash code for this placement
     * @return hash code value
     */
    @Override
    public int hashCode() {
        return toString().hashCode();
    }

    /**
     * Checks whether this placement equals another object
     * @param o object to compare
     * @return true when object is same coordinate and orientation
     */
    @Override
    public boolean equals(Object o) {
        if (o != null && o.getClass().equals(getClass())) {
            Placement p = (Placement) o;
            return where.equals(p.where) && orientation == p.orientation;
        }
        return false;
    }

}

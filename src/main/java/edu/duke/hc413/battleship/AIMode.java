package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/14/26
 */
public enum AIMode {
    SEARCH,
    TARGET;

    boolean isSearch() {
        return this == SEARCH;
    }
}

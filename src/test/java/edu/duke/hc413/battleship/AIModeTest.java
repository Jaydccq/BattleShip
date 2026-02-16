package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class AIModeTest {

    @Test
    void test_value_of_works_for_both_modes() {
        assertEquals(AIMode.SEARCH, AIMode.valueOf("SEARCH"));
        assertEquals(AIMode.TARGET, AIMode.valueOf("TARGET"));
    }

    @Test
    void test_is_search() {
        assertTrue(AIMode.SEARCH.isSearch());
        assertFalse(AIMode.TARGET.isSearch());
    }
}

package edu.duke.hc413.battleship;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintStream;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/7/26
 */
public class TextPlayer {
    private final String name;
    private final Board<Character> theBoard;
    private final BoardTextView view;
    private final BufferedReader inputReader;
    private final PrintStream out;
    private final AbstractShipFactory<Character> shipFactory;

    public TextPlayer(String name, Board<Character> theBoard, BufferedReader inputReader,
                      PrintStream out, AbstractShipFactory<Character> shipFactory) {
        this.name = name;
        this.theBoard = theBoard;
        this.view = new BoardTextView(theBoard);
        this.inputReader = inputReader;
        this.out = out;
        this.shipFactory = shipFactory;
    }

    /**
     * @param prompt the prompt to display to the user
     * @return the Placement read from input
     * @throws IOException if there is an error reading input
     */
    public Placement readPlacement(String prompt) throws IOException {
        out.println(prompt);
        String s = inputReader.readLine();
        return new Placement(s);
    }

    /**
     * Perform one ship placement by reading input and updating the board
     *
     * @throws IOException if there is an error reading input
     */
    public void doOnePlacement() throws IOException {
        Placement p = readPlacement("Player " + name + " where do you want to place a Destroyer?");
        Ship<Character> s = shipFactory.makeDestroyer(p);
        //d
        theBoard.tryAddShip(s);
        out.print(view.displayMyOwnBoard());
    }

    public void doPlacementPhase() throws IOException {
        out.print(view.displayMyOwnBoard());
        out.println("Player " + name + ": you are going to place the following ships (which are all rectangular).");
        out.println("For each ship, type the coordinate of the upper left side of the ship,");
        out.println("followed by either H (for horizontal) or V (for vertical).");
        out.println("For example M4H would place a ship horizontally starting at M4 and going to the right. You have");
        out.println();
        out.println("2 \"Submarines\" ships that are 1x2 ");
        out.println("3 \"Destroyers\" that are 1x3");
        out.println("3 \"Battleships\" that are 1x4");
        out.println("2 \"Carriers\" that are 1x6");
        out.println();
        doOnePlacement();
    }
}
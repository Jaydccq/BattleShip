package edu.duke.hc413.battleship;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class TestCaseGenerate {

    public static void main(String[] args) throws IOException {
        Path outDir = Path.of("src", "test", "resources");

        Files.write(outDir.resolve("input1.txt"), buildHumanVsHuman());
        Files.write(outDir.resolve("input2.txt"), buildHumanVsComputer());
        Files.write(outDir.resolve("input3.txt"), buildComputerVsComputer());

        generateOutputs(outDir);
    }

    private static List<String> buildHumanVsHuman() {
        List<String> lines = new ArrayList<>();
        lines.add("H");
        lines.add("H");
        lines.addAll(humanPlacements());
        lines.addAll(humanPlacements());
        lines.addAll(specialActionPairedPass());
        lines.addAll(firePairedPass());
        return lines;
    }

    private static List<String> buildHumanVsComputer() {
        List<String> lines = new ArrayList<>();
        lines.add("H");
        lines.add("C");
        lines.addAll(humanPlacements());
        lines.addAll(specialActionSinglePass());
        for (int i = 0; i < 3; i++) {
            lines.addAll(fireSinglePass());
        }
        return lines;
    }

    private static List<String> buildComputerVsComputer() {
        return List.of("C", "C");
    }

    private static List<String> specialActionPairedPass() {
        return List.of(
                "S", "D3",
                "S", "D3",
                "M", "A0", "P8H",
                "M", "A2", "R7H"
        );
    }

    private static List<String> specialActionSinglePass() {
        return List.of(
                "S", "D3",
                "M", "A2", "R7H"
        );
    }

    private static List<String> humanPlacements() {
        return List.of(
                "A0V", "A2V", "C0V", "C2V", "C4V",
                "G0U", "G3U", "G6U", "K0U", "K3U"
        );
    }

    private static List<String> fireSinglePass() {
        List<String> lines = new ArrayList<>();
        for (char row = 'A'; row <= 'T'; row++) {
            for (int col = 0; col <= 9; col++) {
                lines.add("F");
                lines.add(row + Integer.toString(col));
            }
        }
        return lines;
    }

    private static List<String> firePairedPass() {
        List<String> lines = new ArrayList<>();
        for (char row = 'A'; row <= 'T'; row++) {
            for (int col = 0; col <= 9; col++) {
                String target = row + Integer.toString(col);
                lines.add("F");
                lines.add(target);
                lines.add("F");
                lines.add(target);
            }
        }
        return lines;
    }

    private static void generateOutputs(Path outDir) throws IOException {
        for (int i = 1; i <= 3; i++) {
            Path input = outDir.resolve("input" + i + ".txt");
            Path output = outDir.resolve("output" + i + ".txt");
            runAppWithInput(input, output);
        }
    }

    private static void runAppWithInput(Path inputFile, Path outputFile) throws IOException {
        InputStream oldIn = System.in;
        PrintStream oldOut = System.out;

        try (InputStream in = Files.newInputStream(inputFile);
             ByteArrayOutputStream bytes = new ByteArrayOutputStream();
             PrintStream out = new PrintStream(bytes, true)) {
            System.setIn(in);
            System.setOut(out);
            App.main(new String[0]);
            Files.writeString(outputFile, bytes.toString());
        }
        finally {
            System.setIn(oldIn);
            System.setOut(oldOut);
        }
    }
}

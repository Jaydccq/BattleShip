package edu.duke.hc413.battleship;

import java.util.Map;

public class ComputerAiState {
    private final float[][] sonarScanned;
    private final float[][] sonarDensity;
    private int sonarRemaining;
    private int totalSonars;

    public ComputerAiState(int height, int width) {
        this.sonarScanned = new float[height][width];
        this.sonarDensity = new float[height][width];
        this.sonarRemaining = 3;
        this.totalSonars = 0;
    }

    public int getSonarRemaining() {
        return sonarRemaining;
    }

    public int getTotalSonars() {
        return totalSonars;
    }

    public float[][] getSonarScanned() {
        return sonarScanned;
    }

    public float[][] getSonarDensity() {
        return sonarDensity;
    }

    public void recordSonarScan(int centerRow, int centerCol, Map<String, Integer> typeCounts) {
        if (sonarRemaining <= 0) {
            throw new IllegalStateException("No sonar scans remaining");
        }
        sonarRemaining--;
        totalSonars++;

        int totalShipSquares = 0;
        for (Integer count : typeCounts.values()) {
            totalShipSquares += count;
        }

        int diamondCells = 0;
        for (int r = centerRow - 3; r <= centerRow + 3; r++) {
            for (int c = centerCol - 3; c <= centerCol + 3; c++) {
                if (r < 0 || r >= sonarScanned.length || c < 0 || c >= sonarScanned[0].length) {
                    continue;
                }
                if (Math.abs(r - centerRow) + Math.abs(c - centerCol) > 3) {
                    continue;
                }
                diamondCells++;
            }
        }

        float density = diamondCells == 0 ? 0.0f : ((float) totalShipSquares) / diamondCells;
        for (int r = centerRow - 3; r <= centerRow + 3; r++) {
            for (int c = centerCol - 3; c <= centerCol + 3; c++) {
                if (r < 0 || r >= sonarScanned.length || c < 0 || c >= sonarScanned[0].length) {
                    continue;
                }
                if (Math.abs(r - centerRow) + Math.abs(c - centerCol) > 3) {
                    continue;
                }
                sonarScanned[r][c] = 1.0f;
                sonarDensity[r][c] = density;
            }
        }
    }
}

package edu.duke.hc413.battleship;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

import java.io.IOException;

@Component
public class RlPredictorWarmup {
    private static final Logger LOGGER = LoggerFactory.getLogger(RlPredictorWarmup.class);

    private final PythonRlAgentClient client;
    private final boolean enabled;
    private final boolean warmupOnStartup;
    private final long warmupTimeoutMs;

    public RlPredictorWarmup(
            PythonRlAgentClient client,
            @Value("${battleship.rl.enabled:true}") boolean enabled,
            @Value("${battleship.rl.warmup-on-startup:true}") boolean warmupOnStartup,
            @Value("${battleship.rl.warmup-timeout-ms:180000}") long warmupTimeoutMs
    ) {
        this.client = client;
        this.enabled = enabled;
        this.warmupOnStartup = warmupOnStartup;
        this.warmupTimeoutMs = warmupTimeoutMs;
    }

    @EventListener(ApplicationReadyEvent.class)
    public void warmUpPredictor() {
        if (!enabled || !warmupOnStartup) {
            return;
        }

        Thread warmupThread = new Thread(() -> {
            try {
                LOGGER.info("Starting RL predictor warmup");
                client.warmUp(warmupTimeoutMs);
                LOGGER.info("RL predictor warmup completed");
            } catch (IOException e) {
                LOGGER.warn("RL predictor warmup did not complete: {}", e.getMessage());
            }
        }, "battleship-rl-warmup");
        warmupThread.setDaemon(true);
        warmupThread.start();
    }
}

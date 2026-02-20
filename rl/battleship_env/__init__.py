from gymnasium.envs.registration import register

register(
    id="BattleshipV2-v0",
    entry_point="battleship_env.env:BattleshipEnv",
)

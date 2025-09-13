class Config:
    ENV_NAME = "f110-v0"
    MAP_NAME = "Austin"
    MAX_EPISODES = 1000
    MAX_STEPS = 4000000
    GAMMA = 0.99
    TAU = 0.005
    ACTOR_LR = 1e-4    # Further reduced for more stable learning
    CRITIC_LR = 3e-4   # Keep critic LR higher than actor
    POLICY_NOISE = 0.1  # Reduced from 0.2 for more stable Q-targets
    NOISE_CLIP = 0.2    # Reduced from 0.5 for less noisy targets
    POLICY_FREQ = 2
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    START_TIMESTEPS = 25000
    EXPLORATION_STEERING_LIMIT = 0.8
    PHASE1_STEPS = 3000000

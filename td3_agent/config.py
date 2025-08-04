# Hyperparameters for TD3
class Config:
    ENV_NAME = "f110-v0"  # Change to your gym env
    MAX_EPISODES = 350  # Increase episodes for better learning with new rewards
    MAX_STEPS = 5000 
    GAMMA = 0.99
    TAU = 0.005  # target network update rate
    ACTOR_LR = 3e-4  # Reduce learning rate for more stable learning
    CRITIC_LR = 3e-4  # Reduce learning rate for more stable learning
    POLICY_NOISE = 0.3  # Increase noise for more exploration
    NOISE_CLIP = 0.5
    POLICY_FREQ = 2
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    START_TIMESTEPS = 5000  # Reduce random exploration phase
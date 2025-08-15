# Hyperparameters for TD3
class Config:
    ENV_NAME = "f110-v0" 
    MAP_NAME = "austin" 
    MAX_EPISODES = 1000
    MAX_STEPS = 5000 
    GAMMA = 0.99
    TAU = 0.005
    ACTOR_LR = 1e-4  # Lower learning rate for more stable learning
    CRITIC_LR = 1e-4  # Lower learning rate for more stable learning
    POLICY_NOISE = 0.1  # Reduce noise for better policy learning
    NOISE_CLIP = 0.2
    POLICY_FREQ = 2
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    START_TIMESTEPS = 10000  # More exploration before policy learning
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to prevent display errors
import matplotlib.pyplot as plt
import numpy as np
import threading

# --- Learning Curve Monitor ---
class LearningCurveMonitor:
    """Monitors and plots the learning curve (reward vs episode) during training."""
    def __init__(self, plot_interval=10, save_interval=20, save_path="../data/plots/learning_curve_sac.png"):
        self.episode_rewards = []
        self.episodes = []
        self.avg_rewards = []
        self.cumulative_reward = 0.0
        self.total_episodes = 0
        self.plot_interval = plot_interval
        self.save_interval = save_interval
        self.save_path = save_path
        self._lock = threading.Lock()
        self._fig = None
        self._ax = None

    def add(self, episode, reward):
        """
        Add the reward for the current episode and the episode number.
        The y-axis will be the running average reward up to this episode.
        """
        with self._lock:
            self.episode_rewards.append(reward)
            self.episodes.append(episode)
            self.cumulative_reward += reward
            self.total_episodes += 1
            avg_reward = self.cumulative_reward / self.total_episodes
            self.avg_rewards.append(avg_reward)
            if self.total_episodes % self.plot_interval == 0:
                self.plot()
            if self.total_episodes % self.save_interval == 0:
                self.save()

    def plot(self):
        if self._fig is None or self._ax is None:
            self._fig, self._ax = plt.subplots()
        self._ax.clear()
        window = 50
        if len(self.episode_rewards) >= window:
            # Compute moving average and std
            rewards = np.array(self.episode_rewards)
            episodes = np.array(self.episodes)
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            stds = np.array([
                np.std(rewards[i-window+1:i+1]) if i >= window-1 else 0
                for i in range(len(rewards))
            ])
            stds = stds[window-1:]
            episodes_smoothed = episodes[window-1:]
            self._ax.plot(episodes_smoothed, smoothed, label="Smoothed Reward (window=50)")
            self._ax.fill_between(episodes_smoothed, smoothed-0.5*stds, smoothed+0.5*stds, alpha=0.2, label="Half Std Dev")
        else:
            self._ax.plot(self.episodes, self.avg_rewards, label="Average Reward")
        self._ax.set_xlabel("Episode")
        self._ax.set_ylabel("Average Reward")
        self._ax.set_title("SAC Learning Curve (Smoothed, Shaded Half Std, window=50)")
        self._ax.grid(True, alpha=0.3)
        self._ax.legend()
        # Removed plt.pause() - causes issues in non-interactive mode

    def save(self):
        import os
        if self._fig is None:
            self.plot()
        # Ensure the directory exists
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self._fig.savefig(self.save_path, dpi=150, bbox_inches="tight")

    def close(self):
        if self._fig is not None:
            plt.close(self._fig)


# --- Simple Reward Per Episode Monitor ---
class SimpleRewardMonitor:
    """Simple monitor that plots raw reward per episode without smoothing."""
    def __init__(self, plot_interval=10, save_interval=20, save_path="../data/plots/simple_rewards_sac.png"):
        self.episode_rewards = []
        self.episodes = []
        self.plot_interval = plot_interval
        self.save_interval = save_interval
        self.save_path = save_path
        self._lock = threading.Lock()
        self._fig = None
        self._ax = None

    def add(self, episode, reward):
        """Add episode number and reward."""
        with self._lock:
            self.episodes.append(episode)
            self.episode_rewards.append(reward)
            
            # Plot at specified intervals
            if episode % self.plot_interval == 0:
                self.plot()
            
            # Save at specified intervals
            if episode % self.save_interval == 0:
                self.save()

    def plot(self):
        """Plot raw episode rewards."""
        if len(self.episode_rewards) == 0:
            return
            
        if self._fig is None or self._ax is None:
            # Removed plt.ion() - not needed for non-interactive backend
            self._fig, self._ax = plt.subplots(figsize=(10, 6))
            
        self._ax.clear()
        
        # Plot raw rewards only
        self._ax.plot(self.episodes, self.episode_rewards, 'b-', alpha=0.7, linewidth=1, label='Episode Reward')
        
        self._ax.set_xlabel("Episode")
        self._ax.set_ylabel("Reward")
        self._ax.set_title("SAC Episode Rewards (Raw)")
        self._ax.grid(True, alpha=0.3)
        self._ax.legend()
        # Removed plt.pause() - causes issues in non-interactive mode

    def save(self):
        """Save the current plot."""
        import os
        if self._fig is None:
            self.plot()
        # Ensure the directory exists
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self._fig.savefig(self.save_path, dpi=150, bbox_inches="tight")

    def close(self):
        """Close the plot."""
        if self._fig is not None:
            plt.close(self._fig)

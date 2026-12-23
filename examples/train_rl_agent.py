"""
Example: Training a Deep Reinforcement Learning Agent for Trapped-Ion Pulse Calibration
"""

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from ti_calib.rl.environment import TrappedIonCalibrationEnv
from ti_calib.simulation import TrappedIonRabiSimulator


def train_rl_calibrator(total_timesteps: int = 100_000,
                       eval_freq: int = 10_000,
                       log_dir: str = "./logs/"):
    
    # Create simulator
    simulator = TrappedIonRabiSimulator(
        levels=2,
        detuning=0.02,           # small detuning
        decoherence_rate=0.015
    )
    
    # Create vectorized environment
    env = make_vec_env(
        lambda: TrappedIonCalibrationEnv(
            simulator=simulator,
            max_steps=30,
            drift_range=(0.80, 1.30),
            target_fidelity=0.995
        ),
        n_envs=4
    )
    
    # PPO Agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=42,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        tensorboard_log=log_dir
    )
    
    # Evaluation callback
    eval_env = TrappedIonCalibrationEnv(simulator=simulator)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=eval_freq,
        deterministic=True,
        render=False
    )
    
    print("Starting RL training for trapped-ion pulse calibration...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    
    # Save final model
    model.save("ti_calib_ppo_agent")
    print("Training completed. Model saved as 'ti_calib_ppo_agent.zip'")
    
    return model


if __name__ == "__main__":
    trained_model = train_rl_calibrator(total_timesteps=150_000)
    
    # Quick test of trained agent
    env = TrappedIonCalibrationEnv()
    obs, _ = env.reset()
    
    print("\n=== Testing Trained Agent ===")
    for step in range(15):
        action, _ = trained_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated or truncated:
            print(f"Calibration finished in {step+1} steps with P1 = {info['p1']:.5f}")
            break

import random
import numpy as np 
from grid_world import GridWorldEnvironment
import matplotlib.pyplot as plt

class CentralQLearningMultiAgent:
    def __init__(self, environment, num_agents=2, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.1):
        self.environment = environment
        self.num_agents = num_agents
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table = {
            (state, action): 0.0
            for state in environment.states
            for action in environment.actions
        }
        self.agents_positions = [self.environment.initial_state for _ in range(num_agents)]

    def decay_epsilon(self):
        """Decay the exploration rate."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def choose_action(self, state):
        """
        Choisit une action en utilisant une stratégie epsilon-greedy.
        
        :param state: L'état actuel (case visible).
        :return: Une action (tuple).
        """
        self.decay_epsilon()
        if random.random() < self.epsilon:  # Exploration
            return random.choice(self.environment.actions)
        else:  # Exploitation
            q_values = [self.q_table[(state, action)] for action in self.environment.actions]
            max_q = max(q_values)
            max_actions = [action for action in self.environment.actions if self.q_table[(state, action)] == max_q]
            return random.choice(max_actions)

    def set_initial_state(self):
        if self.environment.randIS:
            for i in range(self.num_agents):
                self.environment.reset_initial_state()
                self.agents_positions[i] = self.environment.initial_state                                            
        else:
            self.agents_positions = [self.environment.initial_state for _ in range(self.num_agents)]

    def update_q_value(self, state, action, reward, next_state):
        """
        Met à jour la valeur Q pour un état et une action donnés.
        
        :param state: L'état actuel.
        :param action: L'action effectuée.
        :param reward: La récompense obtenue.
        :param next_state: Le nouvel état après l'action.
        """
        next_q_values = [self.q_table[(next_state, a)] for a in self.environment.actions]
        max_next_q = max(next_q_values)
        self.q_table[(state, action)] += self.alpha * (reward + self.gamma * max_next_q - self.q_table[(state, action)])

    def train(self, episodes):
        """
        Entraîne l'agent sur un certain nombre d'épisodes.
        
        :param episodes: Nombre d'épisodes d'entraînement.
        """
        rewards = []
        mean_rewards = []
        for episode in range(episodes):
            self.environment.reset()
            total_reward = 0
            self.set_initial_state()
            if self.environment.mazenbr != 3:
                while any(s != self.environment.terminal_state for s in self.agents_positions) or len(self.environment.targets) > 0:
                    for i in range(self.num_agents):
                        if self.agents_positions[i] == self.environment.terminal_state and len(self.environment.targets) == 0:
                            continue
                        state = self.agents_positions[i]
                        action = self.choose_action(state)
                        next_state, reward = self.environment.step(state, action)
                        self.update_q_value(state, action, reward, next_state)
                        self.agents_positions[i] = next_state
                        total_reward += reward
            else:
                alltargets = self.environment.targets
                while self.environment.nbrtargets - len(self.environment.targets) < self.num_agents:
                    for i in range(self.num_agents):
                        if alltargets.count(self.agents_positions[i]) == 1:
                            continue
                        state = self.agents_positions[i]
                        action = self.choose_action(state)
                        next_state, reward = self.environment.step(state, action)
                        self.update_q_value(state, action, reward, next_state)
                        self.agents_positions[i] = next_state
                        total_reward += reward
            
            rewards.append(total_reward)
            mean_rewards.append(sum(rewards)/len(rewards))

            if episode%100 == 0:
                for state in self.environment.states:
                    print(f"État : {state}")
                    for action in self.environment.actions:
                        print(f"  Action : {action}, Q : {self.q_table[(state, action)]:.2f}")
                print(f"Épisode {episode + 1}: Récompense totale = {total_reward}")
        
        plt.plot(mean_rewards)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Learning Progress")
        plt.show()

    def test(self):
        """
        Teste l'agent dans l'environnement après entraînement.
        """
        self.environment.reset()
        self.set_initial_state()
        paths = [[pos] for pos in self.agents_positions]
        total_rewards = [0] * self.num_agents
        self.environment.print_board()
        if self.environment.mazenbr != 3:
            while any(s != self.environment.terminal_state for s in self.agents_positions) or len(self.environment.targets) > 0:
                for i in range(self.num_agents):
                    if self.agents_positions[i] == self.environment.terminal_state and len(self.environment.targets) == 0:
                        continue
                    state = self.agents_positions[i]
                    action = self.choose_action(state)

                    next_state, reward = self.environment.step(state, action)
                    paths[i].append(next_state)
                    total_rewards[i] += reward
                    self.agents_positions[i] = next_state

        else:
            alltargets = self.environment.targets
            while self.environment.nbrtargets - len(self.environment.targets) < self.num_agents:
                for i in range(self.num_agents):
                    if alltargets.count(self.agents_positions[i]) > 0 and self.agents_positions.count(self.agents_positions[i]) == 1 and len(self.environment.targets) == 0:
                        continue
                    state = self.agents_positions[i]
                    q_values = [self.q_table[(state, action)] for action in self.environment.actions]
                    max_q = max(q_values)
                    max_actions = [action for action in self.environment.actions if self.q_table[(state, action)] == max_q]
                    action = random.choice(max_actions)

                    next_state, reward = self.environment.step(state, action)
                    paths[i].append(next_state)
                    total_rewards[i] += reward
                    self.agents_positions[i] = next_state

        for i, path in enumerate(paths):
            print(f"Agent {i + 1}: Chemin suivi = {path}, Récompense totale = {total_rewards[i]}")


if __name__ == "__main__":
    gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)], mazenbr=1,initial_state=None,terminal_state=(3,3), nbrtargets=2)

    gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

    gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)

    agentH = CentralQLearningMultiAgent(gridH)

    agentE = CentralQLearningMultiAgent(gridE)

    agentG = CentralQLearningMultiAgent(gridG)

    agentH.train(episodes=1000)

    agentH.test()
import random
from grid_world import GridWorldEnvironment
import matplotlib.pyplot as plt

class QAgent:
    def __init__(self, environment, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay = 0.999, min_epsilon=0.1):
        self.environment = environment
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table = {
            (state, action): 0
            for state in environment.states
            for action in environment.actions
        }
        self.state = environment.initial_state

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

    def train(self, episodes, details=False):
        """
        Entraîne l'agent sur un certain nombre d'épisodes.
        
        :param episodes: Nombre d'épisodes d'entraînement.
        """
        rewards = []
        mean_rewards = []
        for episode in range(episodes):
            self.environment.reset()
            state = self.environment.initial_state
            total_reward = 0
            if self.environment.mazenbr != 3:
                while state != self.environment.terminal_state or len(self.environment.targets) > 0:
                    action = self.choose_action(state)
                    next_state, reward = self.environment.step(state, action)
                    self.update_q_value(state, action, reward, next_state)
                    state = next_state
                    total_reward += reward
            else:
                while len(self.environment.targets) == self.environment.nbrtargets:
                    action = self.choose_action(state)
                    next_state, reward = self.environment.step(state, action)
                    self.update_q_value(state, action, reward, next_state)
                    state = next_state
                    total_reward += reward
            
            rewards.append(total_reward)
            mean_rewards.append(sum(rewards)/len(rewards))
        
        if details:
            plt.plot(mean_rewards)
            plt.xlabel("Episode")
            plt.ylabel("Total Reward")
            plt.title("Learning Progress")
            plt.show()

    def test(self, allpath=False):
        """
        Teste l'agent dans l'environnement après entraînement.
        """
        self.environment.reset()
        print(self.environment.print_board())
        state = self.environment.initial_state
        path = [state]
        total_reward = 0
        self.epsilon = 0
        if self.environment.mazenbr != 3:
            while state != self.environment.terminal_state or len(self.environment.targets) > 0:
                action = self.choose_action(state)
                next_state, reward = self.environment.step(state, action)
                path.append(next_state)
                total_reward += reward
                #print("reward : ",reward," state : ",state," action : ",action," next state : ",next_state)
                state = next_state
        else:
            while len(self.environment.targets) == self.environment.nbrtargets: # troisième salle se termine dès qu'un objectif est atteint
                action = self.choose_action(state)
                next_state, reward = self.environment.step(state, action)
                path.append(next_state)
                total_reward += reward
                #print("reward : ",reward," state : ",state," action : ",action," next state : ",next_state)
                state = next_state

        print(self.environment.print_board())
        if len(path) > 50 and not allpath:
            print("path too long")
        else:
            print("Chemin suivi : ",path)
        print("Récompense totale : ",total_reward)


if __name__ == "__main__":
    gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)],mazenbr=1,initial_state=None,terminal_state=(3,3), nbrtargets=2)

    gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

    gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)

    agentH = QAgent(gridH)

    agentE = QAgent(gridE)

    agentG = QAgent(gridG)

    agentH.train(episodes=1000,details=True)
    agentE.train(episodes=1000)
    agentG.train(episodes=1000)

    print("====================================")
    agentH.test()
    print("====================================")
    agentE.test(allpath=False) # Set to True in order to see the full path no matter the lenght of it
    print("====================================")
    agentG.test()

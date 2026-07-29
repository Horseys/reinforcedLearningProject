import numpy as np
from grid_world import GridWorldEnvironment

class MultiAgentValueIteration:
    def __init__(self, environment, num_agents=2, gamma=0.9, theta=1e-6):
        """
        :param environment: Instance de GridWorldEnvironment.
        :param num_agents: Nombre d'agents dans l'environnement.
        :param gamma: Facteur de discount.
        :param theta: Seuil de convergence pour l'itération des valeurs.
        """
        self.environment = environment
        self.num_agents = num_agents
        self.gamma = gamma
        self.theta = theta
        self.value_function = {state: 0 for state in environment.states}
        self.policy = {state: None for state in environment.states}
        self.agents_positions = [self.environment.initial_state for _ in range(num_agents)]

    def set_initial_state(self):
        if self.environment.randIS:
            for i in range(self.num_agents):
                self.environment.reset_initial_state()
                self.agents_positions[i] = self.environment.initial_state                                            
        else:
            self.agents_positions = [self.environment.initial_state for _ in range(self.num_agents)]


    def value_iteration(self):
        """
        Effectue une itération des valeurs pour calculer une politique optimale commune pour tous les agents.
        """
        while True:
            delta = 0
            new_value_function = self.value_function.copy()

            for state in self.environment.states:
                if state == self.environment.terminal_state or state in self.environment.bad_states:
                    continue  # Ignorez les états terminaux ou bloqués

                max_value = float('-inf')
                best_action = None

                for action in self.environment.actions:
                    transitions = self.environment.get_transitions(state, action)
                    value = sum(prob * (reward + self.gamma * self.value_function[new_state])
                                for new_state, prob, reward in transitions)

                    if value > max_value:
                        max_value = value
                        best_action = action

                new_value_function[state] = max_value
                self.policy[state] = best_action

                delta = max(delta, abs(self.value_function[state] - max_value))

            self.value_function = new_value_function

            if delta < self.theta:
                break

    def test_policy(self):
        """
        Simule les déplacements des agents dans l'environnement selon la politique apprise.
        :param max_steps: Nombre maximal d'étapes.
        """
        self.set_initial_state()
        paths = [[pos] for pos in self.agents_positions]
        total_rewards = [0] * self.num_agents

        if self.environment.mazenbr != 3:
            while any(s != self.environment.terminal_state for s in self.agents_positions) or len(self.environment.targets) > 0:
                for i in range(self.num_agents):
                    if self.agents_positions[i] == self.environment.terminal_state and len(self.environment.targets) == 0:
                        continue
                    state = self.agents_positions[i]

                    action = self.policy.get(state, None)
                    next_state, reward = self.environment.step(state, action)

                    self.agents_positions[i] = next_state
                    paths[i].append(next_state)
                    total_rewards[i] += reward

                    if len(self.environment.targets) < self.environment.nbrtargets:
                        self.value_iteration()
        else:
            alltargets = self.environment.targets.copy()
            while len(self.environment.targets) > self.environment.nbrtargets - self.num_agents:
                for i in range(self.num_agents):
                    # Ne fonctionne pas si trois agents -> deux peuvent rester sur une case de recharge
                    for target in alltargets:
                        if self.agents_positions.count(target) <= self.num_agents-i and self.agents_positions.count(target) > 0:
                            continue
                    state = self.agents_positions[i]

                    action = self.policy.get(state, None)
                    next_state, reward = self.environment.step(state, action)

                    self.agents_positions[i] = next_state
                    paths[i].append(next_state)
                    total_rewards[i] += reward

                    if len(self.environment.targets) < self.environment.nbrtargets:
                        self.value_iteration()

        for i, path in enumerate(paths):
            print(f"Agent {i + 1}: Chemin suivi = {path}")
            print(f"Récompense totale = {total_rewards[i]}")


if __name__ == "__main__":
    gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)],mazenbr=1,initial_state=None,terminal_state=(3,3), nbrtargets=2)

    gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

    gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)

    agentH = MultiAgentValueIteration(gridH)

    agentE = MultiAgentValueIteration(gridE)

    agentG = MultiAgentValueIteration(gridG)


    print("Agent pour la salle numéro 1")

    agentH.value_iteration()
    gridH.print_board()
    agentH.test_policy()
    gridH.print_board()

    print("Agent pour la salle numéro 2")

    agentE.value_iteration()
    gridE.print_board()
    agentE.test_policy()
    gridE.print_board()

    print("Agent pour la salle numéro 3")

    agentG.value_iteration()
    gridG.print_board()
    agentG.test_policy()
    gridG.print_board()
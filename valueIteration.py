import numpy as np
from grid_world import GridWorldEnvironment

class ValueIterationAgent:
    def __init__(self, environment, gamma=0.9, theta=1e-6):
        self.environment = environment
        self.gamma = gamma
        self.theta = theta
        self.value_function = {state: 0 for state in environment.states}
        self.policy = {state: None for state in environment.states}

    def value_iteration(self):
        """
        Effectue une itération des valeurs pour chaque état en fonction des cibles actuelles.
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
        Teste la politique apprise et met à jour l'itération des valeurs chaque fois qu'un objet est collecté.
        """
        state = self.environment.initial_state
        path = [state]
        total_reward = 0
        if self.environment.mazenbr != 3:
            while state != self.environment.terminal_state or len(self.environment.targets):
                action = self.policy.get(state, None)

                state, reward = self.environment.step(state, action)
                path.append(state)
                total_reward += reward

                # Réinitialisez l'itération des valeurs si un objet est collecté
                if len(self.environment.targets) < self.environment.nbrtargets:
                    self.value_iteration()
        else:
            while len(self.environment.targets) == self.environment.nbrtargets:
                action = self.policy.get(state, None)

                state, reward = self.environment.step(state, action)
                path.append(state)
                total_reward += reward

                # Réinitialisez l'itération des valeurs si un objet est collecté
                if len(self.environment.targets) < self.environment.nbrtargets:
                    self.value_iteration()

        print("Chemin suivi :", path)
        print("Récompense totale :", total_reward)


if __name__ == "__main__":
    gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)],mazenbr=1,initial_state=None,terminal_state=(3,3), nbrtargets=2)

    gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

    gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)

    agentH = ValueIterationAgent(gridH)

    agentE = ValueIterationAgent(gridE)

    agentG = ValueIterationAgent(gridG)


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
import random
import numpy as np
import math

class GridWorldEnvironment:
    def __init__(self, height: int, width: int, holes, mazenbr, initial_state = None, terminal_state = None, nbrtargets = 0):
        self.height = height
        self.width = width
        self.mazenbr = mazenbr
        if initial_state == None:
            self.randIS = True
        else:
            self.randIS = False
            self.saveIS = initial_state

        self.states = set((i, j) for i in range(height) for j in range(width))

        UP = (-1, 0)
        DOWN = (1, 0)
        LEFT = (0, -1)
        RIGHT = (0, 1)

        self.actions = [UP, DOWN, LEFT, RIGHT]

        self.bad_states = holes

        self.initial_state = initial_state
        self.terminal_state = terminal_state
        self.nbrtargets = nbrtargets
        
        self.reset()

    # Model free
    def step(self, state, action):
        new_state = (state[0] + action[0], state[1] + action[1])
        if new_state not in self.states:  # Si hors de la grille
            new_state = state 
        reward = self.rewards[new_state]
        if new_state in self.targets:
            self.targets.remove(new_state)
            if len(self.targets) == 0:
                self._resetRewards(False)
                self.rewards[self.terminal_state] = 1
        self.rewards[state] = -0.1
        return new_state, reward
    
    # Model based
    def get_transitions(self, state, action):
        """
        Retourne les transitions possibles pour un état donné et une action.
        Peut inclure des transitions probabilistes.
        """
        transitions = []
        for a in self.actions:
            new_state = (state[0] + a[0], state[1] + a[1])
            if new_state not in self.states:
                new_state = state

            if a == action:
                prob = 0.8  # Probabilité de suivre l'action choisie
            else:
                prob = 0.2 / (len(self.actions) - 1)  # Probabilité des autres actions

            reward = self.rewards[new_state]
            transitions.append((new_state, prob, reward))
        return transitions
    
    def _resetTargets(self):
        self.targets = []
        if self.nbrtargets >= self.width*self.height - (2+len(self.bad_states)):
            for state in self.states:
                if state != self.terminal_state and state != self.initial_state and self.bad_states.count(state) == 0:
                    self.targets.append(state)
        else:
            for _ in range(self.nbrtargets):
                coor = np.random.randint(0, self.height),np.random.randint(0, self.width)
                while self.bad_states.count(coor) != 0 or self.initial_state == coor or self.terminal_state == coor or self.targets.count(coor) != 0:
                    coor = np.random.randint(0, self.height),np.random.randint(0, self.width)
                self.targets.append(coor)

    def _resetRewards(self,parsing):
        self.rewards = {
            state: 0
            for state in self.states
        }  # a dictionary of type "{(s,a,s') : reward of the transition(s,a,s')}"

        for state in self.states:
            if state == self.terminal_state:
                self.rewards[state] = -0.1
            elif self.targets.count(state) != 0:
                self.rewards[state] = 5
            elif self.bad_states.count(state) != 0:
                self.rewards[state] = -10
            else:
                if parsing:
                    self.rewards[state] = 0.1
                else:
                    self.rewards[state] = -0.1

    def reset_initial_state(self):
        if self.randIS:
            self.initial_state = np.random.randint(0, self.height),np.random.randint(0, self.width)
            while self.bad_states.count(self.initial_state) != 0 or self.initial_state == self.terminal_state:
                self.initial_state = np.random.randint(0, self.height),np.random.randint(0, self.width)
        else:
            self.initial_state = self.saveIS
        
    def reset(self):
        self.reset_initial_state()
        self._resetTargets()
        self._resetRewards(True)

    def print_board(self, agents = None):
        cell_width = 3
        horizontal_border = "+" + ("-" * cell_width + "+") * self.width

        print(horizontal_border)
        for i in range(self.height):
            row = "|"
            for j in range(self.width):
                if (i, j) == self.terminal_state:
                    cell = "T".center(cell_width)
                elif (i, j) == self.initial_state:
                    cell = "I".center(cell_width)
                elif self.targets.count((i,j)):
                    cell = "O".center(cell_width)
                elif (i, j) in self.bad_states:
                    cell = "X".center(cell_width)
                elif agents != None and agents.state == (i,j):
                    cell = "@".center(cell_width)
                else:
                    cell = ".".center(cell_width)
                row += cell + "|"
            print(row)
            print(horizontal_border)
        print()

    def print_policy(self, policy: dict, agents = None):
        cell_width = 3

        horizontal_border = "+" + ("-" * cell_width + "+") * self.width

        print(horizontal_border)
        for i in range(self.height):
            row = "|"
            for j in range(self.width):
                if (i, j) == self.terminal_state:
                    cell = "T".center(cell_width)
                elif (i, j) == self.initial_state:
                    cell = "I".center(cell_width)
                elif (i, j) in self.bad_states:
                    cell = "X".center(cell_width)
                else:
                    action = policy[(i, j)]
                    # Use arrows to represent actions
                    if action == (1, 0):
                        cell = "↓".center(cell_width)
                    elif action == (-1, 0):
                        cell = "↑".center(cell_width)
                    elif action == (0, 1):
                        cell = "→".center(cell_width)
                    elif action == (0, -1):
                        cell = "←".center(cell_width)
                    else:
                        cell = " ".center(cell_width)  # Fallback for undefined actions
                        
                    if agents != None:
                        for agent in agents:
                            if agent.state == (i,j):
                                cell = "@".center(cell_width)
                row += cell + "|"
            print(row)
            print(horizontal_border)
        print()

    def print_value_function(self, V):
        max_length = max(
            len(f"{V.get((i, j), 0):.2f}")
            for i in range(self.height)
            for j in range(self.width)
        )

        cell_width = max_length + 2
        horizontal_border = "+" + ("-" * cell_width + "+") * self.width

        print(horizontal_border)
        for i in range(self.height):
            row = "|"
            for j in range(self.width):
                if (i, j) == self.terminal_state:
                    cell = "T".center(cell_width)
                elif (i, j) in self.bad_states:
                    cell = "X".center(cell_width)
                else:
                    cell = f"{V.get((i, j), 0):.2f}".center(cell_width)
                row += cell + "|"
            print(row)
            print(horizontal_border)
        print()


### Test
if __name__ == '__main__':
    gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)], mazenbr=1 ,initial_state=None,terminal_state=(3,3), nbrtargets=2)

    gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

    gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)

    print("Hangar : ")
    gridH.print_board()

    print("Entrepôt : ")
    gridE.print_board()

    print("Garage : ")
    gridG.print_board()

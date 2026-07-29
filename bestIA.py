from grid_world import GridWorldEnvironment
from valueIteration import ValueIterationAgent
from centralQlearning import CentralQLearningMultiAgent
from multiAgentValueIteration import MultiAgentValueIteration
from QLearning import QAgent

gridH = GridWorldEnvironment(4, 4, [(1,1),(2,2)], mazenbr=1,initial_state=None,terminal_state=(3,3), nbrtargets=2)

gridE = GridWorldEnvironment(4, 5, [(1,1),(2,2)], mazenbr=2,initial_state=(0,0),terminal_state=(0,4),nbrtargets=999)

gridG = GridWorldEnvironment(3, 5, [(1,1),(2,2)], mazenbr=3,initial_state=(2,0),terminal_state=None, nbrtargets=2)


agentH = MultiAgentValueIteration(gridH)

agentE = ValueIterationAgent(gridE)

agentG = QAgent(gridG)

print("Agent pour la salle numéro 2")

agentH.value_iteration()
gridH.print_board()
gridH.print_policy(agentH.policy) 
agentH.test() 

print("Agent pour la salle numéro 2")

agentE.value_iteration()
gridE.print_board()
gridE.print_policy(agentE.policy)
agentE.test_policy()

print("Agent pour la salle numéro 2")

agentG.train(episodes=1000, details=False)
agentG.test()
# demo_practical3.py
# IT3012 - Practical 03: run this to OBSERVE the difference between
# BFS, DFS, and UCS path planning described in Step 1.3's Observation
# Task, without needing a display for Tkinter.

from visual_grid_game import VisualGridHuntGame
from agent import SearchAgent


def run_algo(algo_name, start, goal, walls, grid_size):
    agent = SearchAgent()
    search_fn = {
        'BFS': agent.bfs_search,
        'DFS': agent.dfs_search,
        'UCS': agent.ucs_search,
    }[algo_name]

    path = search_fn(start, goal, walls, grid_size)

    print(f"\n{algo_name}:")
    if path is None:
        print("  No path found - goal is unreachable.")
        return
    print(f"  Path length : {len(path)} steps")
    print(f"  Actions     : {path}")


if __name__ == "__main__":
    # An open room (no internal walls) with the goal placed straight
    # "north" of the start. BFS/UCS go directly Up (optimal). DFS is
    # biased toward trying 'Right' first at every cell (it's the last
    # action pushed onto the LIFO stack, so it's popped first), so it
    # sweeps almost the entire room boustrophedon-style before it
    # stumbles onto the goal - a dramatic, easy-to-see illustration of
    # why DFS is NOT guaranteed to find the shortest path.
    grid_size = (10, 10)
    start = (0, 0)
    goal = (0, 9)
    walls = []

    print("=" * 60)
    print(f" Comparing BFS vs DFS vs UCS")
    print(f" start={start}  goal={goal}  grid={grid_size} (open room, no walls)")
    print("=" * 60)

    for algo in ['BFS', 'DFS', 'UCS']:
        run_algo(algo, start, goal, walls, grid_size)

    print("\n" + "=" * 60)
    print(" Also demonstrating SearchAgent.sense_and_act() end-to-end")
    print(" via the real environment (agent hunts down real food).")
    print("=" * 60)

    env = VisualGridHuntGame(width=10, height=10, num_food=1, num_opponents=0,
                              custom_walls=set())
    agent = SearchAgent()
    agent.active_algo = 'BFS'

    steps = 0
    while not env.is_done() and steps < 60:
        percept = env.get_percept()
        action = agent.sense_and_act(percept)
        env.execute_action(action)
        steps += 1
        print(f"Step {steps:2d} | action={action:5s} | agent_pos={tuple(env.agent_pos)} "
              f"| remaining_food={env.get_percept()['remaining_food']}")

    print(f"\nFinished in {steps} steps. Final score: {env.score}")

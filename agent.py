# agent.py
import random
import heapq
import math
from collections import deque


class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        # If standing directly on food, or just wander / move towards coordinates
        pos = percept['agent_pos']
        # Simple heuristic or fallback random sweep
        return random.choice(self.actions_pool)


# ----------------------------------------------------------------------
# Practical 02 - Step 1.2: Simple Reflex Agent
# ----------------------------------------------------------------------
class SimpleReflexAgent:
    """
    Selects actions using strictly IF-THEN condition-action rules based
    ONLY on the current percept (Lecture 03, Fig. 2.9). It has NO
    internal state / memory: no __init__, no history of past percepts
    or actions.

    Because it has zero memory, in a partially observable environment
    (see visual_grid_game.get_percept) it can get trapped in an infinite
    loop: whenever the exact same percept reoccurs, it always issues the
    exact same action, so if that action doesn't change the world state,
    it will repeat forever.
    """

    def sense_and_act(self, percept: dict) -> str:
        food_here = percept.get('food_here', False)
        wall_ahead = percept.get('wall_ahead', False)

        # Condition-Action Rule 1: IF food_here THEN "suck" (collect it by
        # stepping onto/through it - here we simply keep moving forward).
        if food_here:
            return 'Up'

        # Condition-Action Rule 2: IF wall_ahead THEN turn_left.
        # Deterministic on purpose: it demonstrates the fatal flaw from
        # Step 1.2 - if turning left leads straight back into another
        # wall (e.g. a corner), this exact rule repeats forever, because
        # the agent cannot remember it already tried this.
        if wall_ahead:
            return 'Left'

        # Default rule: nothing special detected -> keep moving forward.
        return 'Up'


# ----------------------------------------------------------------------
# Practical 02 - Step 1.3: Model-Based Reflex Agent
# ----------------------------------------------------------------------
class ModelBasedAgent:
    """
    Maintains an internal state (memory) that tracks aspects of the world
    that are not visible in the current percept alone (Lecture 03, Fig.
    2.12). Before choosing a rule, it updates its state using:
      - a Transition Model: "if my last percept is the same as this one,
        my last action almost certainly failed to change the world" -
        this is how it detects it is stuck/looping.
      - a Sensor Model: it records what the current percept actually is,
        so it can compare it against the next one it receives.

    It then queries this memory when choosing an action: instead of
    repeating the same failed rule, it rotates through a set of fallback
    actions until it finds one that actually changes the world state,
    letting it escape loops a SimpleReflexAgent would get stuck in.
    """

    def __init__(self):
        self.last_percept = None
        self.last_action = None
        self.visited_cells = set()
        self.stuck_counter = 0

        # Fallback actions to rotate through when stuck, so the agent
        # never repeats the same failed action twice in a row.
        self._fallback_actions = ['Left', 'Down', 'Right', 'Up']

    def _update_state(self, percept: dict):
        """Transition & Sensor Model: update internal state from the new percept."""
        if percept == self.last_percept:
            # The world looks identical to last time -> our last action
            # (if any) almost certainly did not change anything.
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0

        self.last_percept = dict(percept)

    def sense_and_act(self, percept: dict) -> str:
        # Step 1: update internal state FIRST, before picking a rule
        self._update_state(percept)

        food_here = percept.get('food_here', False)
        wall_ahead = percept.get('wall_ahead', False)

        if food_here:
            action = 'Up'
        elif wall_ahead:
            # IF wall_ahead AND we've already tried this before (stuck)
            # THEN pick a DIFFERENT action than last time, using memory.
            index = self.stuck_counter % len(self._fallback_actions)
            action = self._fallback_actions[index]
        else:
            # Nothing blocking us: use memory to KEEP GOING in the same
            # direction we were already heading, instead of resetting to
            # a hardcoded default every step.
            action = self.last_action if self.last_action else 'Up'

        self.last_action = action
        return action


# ----------------------------------------------------------------------
# Practical 03 - Goal-Based Agent using Breadth-First Search (BFS)
# ----------------------------------------------------------------------
class SearchAgent:
    """
    Practical 03 - Goal-Based/Planning Agent.

    Unlike the reflex agents (which react one step at a time), this agent
    is given a full model of the world via the percept (grid_size, walls,
    all_food, agent_pos) and forms a COMPLETE offline plan before taking
    any physical action, using classical uninformed search:
      - BFS (bfs_search): FIFO frontier -> explores shallowest nodes
        first -> guarantees the shortest path in an unweighted grid.
      - DFS (dfs_search): LIFO frontier -> explores deepest nodes first
        -> finds *a* path, but not necessarily the shortest one.
      - UCS (ucs_search): Priority queue ordered by path cost g(n) ->
        guarantees the lowest-cost path (equivalent to BFS here, since
        every step has uniform cost 1).

    All three use a `reached`/`came_from` set to remember which states
    have already been expanded, turning this from a Tree Search into a
    Graph Search and preventing infinite loops.
    """

    ACTIONS = {
        'Up': (0, 1),
        'Down': (0, -1),
        'Left': (-1, 0),
        'Right': (1, 0),
    }

    def __init__(self):
        self.plan = []              # the current offline plan (list of actions)
        self.active_algo = 'BFS'    # 'BFS' | 'DFS' | 'UCS' | 'AStar'

    # ------------------------------------------------------------------
    # Practical 04 - Step 1.1: Heuristic Functions
    # ------------------------------------------------------------------
    def manhattan_distance(self, pos, goal):
        x1, y1 = pos
        x2, y2 = goal
        return abs(x1 - x2) + abs(y1 - y2)

    def euclidean_distance(self, pos, goal):
        x1, y1 = pos
        x2, y2 = goal
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    
    # ------------------------------------------------------------------
    # Step 1.2: Breadth-First Search (FIFO queue)
    # ------------------------------------------------------------------
    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        width, height = grid_size
        walls = set(tuple(w) for w in walls)
        start = tuple(start_pos)
        goal = tuple(goal_pos)

        if start == goal:
            return []

        frontier = deque([start])
        came_from = {start: None}   # also serves as the 'reached' set

        while frontier:
            current = frontier.popleft()

            if current == goal:
                return self._reconstruct_path(came_from, start, goal)

            for action, (dx, dy) in self.ACTIONS.items():
                neighbor = (current[0] + dx, current[1] + dy)

                if not (0 <= neighbor[0] < width and 0 <= neighbor[1] < height):
                    continue
                if neighbor in walls:
                    continue
                if neighbor in came_from:  # already reached -> skip (graph search)
                    continue

                came_from[neighbor] = (current, action)
                frontier.append(neighbor)

        return None

    # ------------------------------------------------------------------
    # Step 1.2: Depth-First Search (LIFO stack)
    # ------------------------------------------------------------------
    def dfs_search(self, start_pos, goal_pos, walls, grid_size):
        width, height = grid_size
        walls = set(tuple(w) for w in walls)
        start = tuple(start_pos)
        goal = tuple(goal_pos)

        if start == goal:
            return []

        stack = [start]
        came_from = {start: None}
        reached = {start}           # explicit reached set for Graph Search

        while stack:
            current = stack.pop()   # LIFO: deepest node expanded first

            if current == goal:
                return self._reconstruct_path(came_from, start, goal)

            for action, (dx, dy) in self.ACTIONS.items():
                neighbor = (current[0] + dx, current[1] + dy)

                if not (0 <= neighbor[0] < width and 0 <= neighbor[1] < height):
                    continue
                if neighbor in walls:
                    continue
                if neighbor in reached:  # without this check, DFS can cycle forever
                    continue

                reached.add(neighbor)
                came_from[neighbor] = (current, action)
                stack.append(neighbor)

        return None

    # ------------------------------------------------------------------
    # Step 1.2: Uniform-Cost Search (priority queue ordered by g(n))
    # ------------------------------------------------------------------
    def ucs_search(self, start_pos, goal_pos, walls, grid_size):
        width, height = grid_size
        walls = set(tuple(w) for w in walls)
        start = tuple(start_pos)
        goal = tuple(goal_pos)

        if start == goal:
            return []

        frontier = [(0, start)]           # (path_cost, state)
        came_from = {start: None}
        cost_so_far = {start: 0}          # reached set + best-known cost, combined

        while frontier:
            cost, current = heapq.heappop(frontier)

            if current == goal:
                return self._reconstruct_path(came_from, start, goal)

            if cost > cost_so_far.get(current, float('inf')):
                continue  # a cheaper route to `current` was already processed

            for action, (dx, dy) in self.ACTIONS.items():
                neighbor = (current[0] + dx, current[1] + dy)

                if not (0 <= neighbor[0] < width and 0 <= neighbor[1] < height):
                    continue
                if neighbor in walls:
                    continue

                new_cost = cost + 1  # every step costs 1 in this grid -> g(n)

                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    came_from[neighbor] = (current, action)
                    heapq.heappush(frontier, (new_cost, neighbor))

        return None

        # ------------------------------------------------------------------
    # Practical 04 - Step 1.2: A* Search
    # ------------------------------------------------------------------
    def astar_search(self, start_pos, goal_pos, walls, grid_size,
                     heuristic_type='manhattan'):

        width, height = grid_size
        walls = set(tuple(w) for w in walls)

        start = tuple(start_pos)
        goal = tuple(goal_pos)

        if start == goal:
            return []

        # Select the heuristic
        if heuristic_type == 'euclidean':
            heuristic = self.euclidean_distance
        else:
            heuristic = self.manhattan_distance

        # Priority queue:
        # (f_cost, g_cost, current_pos, path_taken)
        frontier = []

        start_h = heuristic(start, goal)
        heapq.heappush(frontier, (start_h, 0, start, []))

        reached_states = {start}

        while frontier:
            f_cost, g_cost, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal:
                return path_taken

            for action, (dx, dy) in self.ACTIONS.items():

                neighbor = (
                    current_pos[0] + dx,
                    current_pos[1] + dy
                )

                # Check boundaries
                if not (0 <= neighbor[0] < width and
                        0 <= neighbor[1] < height):
                    continue

                # Check walls
                if neighbor in walls:
                    continue

                # Check whether already reached
                if neighbor in reached_states:
                    continue

                new_g = g_cost + 1
                new_h = heuristic(neighbor, goal)
                new_f = new_g + new_h

                new_path = path_taken + [action]

                reached_states.add(neighbor)

                heapq.heappush(
                    frontier,
                    (new_f, new_g, neighbor, new_path)
                )

        return None

    # ------------------------------------------------------------------
    # Step 1.3: Executing and Comparing Offline Plans
    # ------------------------------------------------------------------
    def sense_and_act(self, percept: dict) -> str:
        if not self.plan:
            agent_pos = percept.get('agent_pos')
            grid_size = percept.get('grid_size')
            walls = percept.get('walls', [])
            all_food = percept.get('all_food', [])

            # No world model or nothing left to do -> can't plan
            if agent_pos is None or grid_size is None or not all_food:
                return 'Up'

            goal = self._closest_food(agent_pos, all_food)

            if self.active_algo == 'DFS':
                path = self.dfs_search(agent_pos, goal, walls, grid_size)

            elif self.active_algo == 'UCS':
                path = self.ucs_search(agent_pos, goal, walls, grid_size)

            elif self.active_algo == 'AStar':
                path = self.astar_search(
                    agent_pos,
                    goal,
                    walls,
                    grid_size,
                    heuristic_type='manhattan'
                    )

            else:# default: 'BFS'
                path = self.bfs_search(agent_pos, goal, walls, grid_size)

            # Store the complete offline plan
            self.plan = path if path else []

        # Execute one action from the plan
        if self.plan:
            return self.plan.pop(0)

        # Fallback if no path exists
        return 'Up'  # fallback: goal was unreachable, nothing to execute

    @staticmethod
    def _closest_food(agent_pos, all_food):
        """Picks the nearest food pellet by Manhattan distance to plan towards."""
        ax, ay = agent_pos
        return min(all_food, key=lambda f: abs(f[0] - ax) + abs(f[1] - ay))

    @staticmethod
    def _reconstruct_path(came_from, start, goal):
        actions = []
        node = goal
        while node != start:
            parent, action = came_from[node]
            actions.append(action)
            node = parent
        actions.reverse()
        return actions

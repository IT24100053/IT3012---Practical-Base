# agent.py
import random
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
    Given a static, fully observable grid (start, goal, walls, grid
    size), performs offline planning via BFS: it searches all possible
    paths level by level, guaranteeing the first path found to the goal
    is the shortest one (optimal for unweighted grids).
    """

    ACTIONS = {
        'Up': (0, 1),
        'Down': (0, -1),
        'Left': (-1, 0),
        'Right': (1, 0),
    }

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        width, height = grid_size
        walls = set(tuple(w) for w in walls)
        start = tuple(start_pos)
        goal = tuple(goal_pos)

        if start == goal:
            return []

        frontier = deque([start])
        came_from = {start: None}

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
                if neighbor in came_from:
                    continue

                came_from[neighbor] = (current, action)
                frontier.append(neighbor)

        return None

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
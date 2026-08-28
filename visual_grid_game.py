# visual_grid_game.py
import random

try:
    import tkinter as tk
except ImportError:
    # tkinter isn't available in every environment (e.g. headless test
    # runners). VisualGridHuntGame itself doesn't need it - only
    # GridGameGUI does - so we defer the hard failure until the GUI is
    # actually used. On your own machine (Windows/macOS), tkinter ships
    # with Python by default, so the GUI still works normally.
    tk = None


class VisualGridHuntGame:
    """A flexible Pacman-style grid environment with support for configurable opponents and larger scales."""

    # Relative movement vectors used to compute "what's ahead" of the agent
    _DIRECTION_VECTORS = {
        'Up': (0, 1),
        'Down': (0, -1),
        'Left': (-1, 0),
        'Right': (1, 0),
    }

    def __init__(self, width=10, height=10, num_food=10, num_opponents=2, custom_walls=None):
        self.width = width
        self.height = height
        self.agent_pos = [0, 0]  # Starting position (x, y)

        # Practical 02 - Step 1.1: the agent's current facing direction.
        # Since actions are absolute (Up/Down/Left/Right) rather than
        # turn_left/turn_right/move_forward, "facing" = direction of the
        # agent's most recent action. This lets get_percept() report a
        # relative "wall_ahead" the same way a turtle-style agent would.
        self.facing = 'Up'

        if custom_walls is not None:
            self.walls = set(custom_walls)
        else:
            # Generate some default scattered walls for a larger grid
            self.walls = {(2, 2), (2, 3), (5, 5), (6, 5), (3, 7)}

        # Dynamically generate random food positions avoiding walls and agent start
        self.food_positions = set()
        while len(self.food_positions) < num_food:
            fx = random.randint(0, self.width - 1)
            fy = random.randint(0, self.height - 1)
            pos_tuple = (fx, fy)
            if pos_tuple != (0, 0) and pos_tuple not in self.walls:
                self.food_positions.add(pos_tuple)

        # Generate adversarial opponents
        self.opponents = []
        while len(self.opponents) < num_opponents:
            ox = random.randint(0, self.width - 1)
            oy = random.randint(0, self.height - 1)
            op_pos = [ox, oy]
            if tuple(op_pos) != (0, 0) and tuple(op_pos) not in self.walls and tuple(op_pos) not in self.food_positions:
                self.opponents.append(op_pos)

        self.score = 0
        self.steps = 0
        self.collision = False

    def get_percept(self) -> dict:
        """
        Practical 02 - Step 1.1: Setting the Trap (Partial Observability).
        Practical 03 - Step 1.1: Exposing the World Model.

        Reflex agents (SimpleReflexAgent / ModelBasedAgent) only need the
        local, relative booleans below - that's what made partial
        observability interesting to study in Practical 02:
          - 'wall_ahead': is the cell directly in front of the agent (in
             its current facing direction) a wall or the grid edge?
          - 'food_here':  is the agent currently standing on food?

        A Goal-Based/Planning agent (SearchAgent, Practical 03) instead
        needs the FULL state space to run BFS/DFS/UCS and form a complete
        plan before acting, so we also expose:
          - 'agent_pos':  the agent's current (x, y) - a search algorithm
             needs a start node to search from.
          - 'grid_size':  (width, height) of the grid.
          - 'walls':      list of all wall coordinates.
          - 'all_food':   list of all remaining food coordinates.

        Reflex agents simply ignore these extra keys since they only read
        'wall_ahead' / 'food_here' from the dict.
        """
        ax, ay = self.agent_pos
        dx, dy = self._DIRECTION_VECTORS.get(self.facing, (0, 1))
        ahead_x, ahead_y = ax + dx, ay + dy

        out_of_bounds = not (0 <= ahead_x < self.width and 0 <= ahead_y < self.height)
        wall_ahead = out_of_bounds or (ahead_x, ahead_y) in self.walls

        return {
            'wall_ahead': wall_ahead,
            'food_here': tuple(self.agent_pos) in self.food_positions,
            'collision': self.collision,
            'score': self.score,
            'remaining_food': len(self.food_positions),

            # Practical 03 - Step 1.1: full world model for search agents
            'agent_pos': list(self.agent_pos),
            'grid_size': (self.width, self.height),
            'walls': list(self.walls),
            'all_food': list(self.food_positions),
        }

    def execute_action(self, action: str):
        self.steps += 1

        # Track facing direction for the next get_percept() call
        if action in self._DIRECTION_VECTORS:
            self.facing = action

        new_pos = list(self.agent_pos)

        if action == 'Up':
            new_pos[1] = min(self.height - 1, new_pos[1] + 1)
        elif action == 'Down':
            new_pos[1] = max(0, new_pos[1] - 1)
        elif action == 'Left':
            new_pos[0] = max(0, new_pos[0] - 1)
        elif action == 'Right':
            new_pos[0] = min(self.width - 1, new_pos[0] + 1)

        if tuple(new_pos) in self.walls:
            self.score -= 5
        else:
            self.agent_pos = new_pos

        tuple_pos = tuple(self.agent_pos)
        if tuple_pos in self.food_positions:
            self.food_positions.remove(tuple_pos)
            self.score += 20

        for op in self.opponents:
            move = random.choice(['Up', 'Down', 'Left', 'Right', 'Stay'])
            if move == 'Up' and op[1] < self.height - 1:
                op[1] += 1
            elif move == 'Down' and op[1] > 0:
                op[1] -= 1
            elif move == 'Left' and op[0] > 0:
                op[0] -= 1
            elif move == 'Right' and op[0] < self.width - 1:
                op[0] += 1

            if op == self.agent_pos:
                self.score -= 50
                self.collision = True

    def is_done(self) -> bool:
        return len(self.food_positions) == 0 or self.steps >= 60 or self.collision


class GridGameGUI:
    """Tkinter wrapper that dynamically scales cell sizes to keep larger grids on screen."""

    def __init__(self, root, width=10, height=10, num_food=12, num_opponents=2, walls=None, agent=None):
        if tk is None:
            raise ImportError("tkinter is required for GridGameGUI but is not installed in this environment.")

        self.root = root
        self.root.title("IT3012 - Scalable Multi-Agent Grid Hunt")

        self.env = VisualGridHuntGame(width=width, height=height, num_food=num_food, num_opponents=num_opponents,
                                      custom_walls=walls)
        # The agent program driving the simulation (SimpleReflexAgent /
        # ModelBasedAgent). Falls back to random movement if none given.
        self.agent = agent

        # Dynamically calculate cell size so the total canvas fits nicely within a 600x600 window ceiling
        max_canvas_dim = 600
        self.cell_size = max(20, min(max_canvas_dim // self.env.width, max_canvas_dim // self.env.height))

        canvas_w = self.env.width * self.cell_size
        canvas_h = self.env.height * self.cell_size

        self.canvas = tk.Canvas(root, width=canvas_w, height=canvas_h, bg="white")
        self.canvas.pack()

        self.label = tk.Label(root, text="Score: 0 | Steps: 0", font=("Arial", 14))
        self.label.pack(pady=10)

        self.btn = tk.Button(root, text="Start Simulation", command=self.run_loop, font=("Arial", 12), bg="#000066",
                             fg="white")
        self.btn.pack(pady=5)

        self.draw_grid()

    def draw_grid(self):
        self.canvas.delete("all")

        for x in range(self.env.width):
            for y in range(self.env.height):
                x1 = x * self.cell_size
                y1 = (self.env.height - 1 - y) * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                color = "#f1f5f9" if (x, y) not in self.env.walls else "#64748b"
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#cbd5e1")

                # Only draw text if cell is large enough
                if self.cell_size >= 40 and (x, y) in self.env.walls:
                    self.canvas.create_text(x1 + self.cell_size / 2, y1 + self.cell_size / 2, text="W", fill="white",
                                            font=("Arial", 8, "bold"))

        for fx, fy in self.env.food_positions:
            offset = self.cell_size * 0.25
            x1 = fx * self.cell_size + offset
            y1 = (self.env.height - 1 - fy) * self.cell_size + offset
            self.canvas.create_oval(x1, y1, x1 + self.cell_size * 0.5, y1 + self.cell_size * 0.5, fill="#f59e0b",
                                    outline="#d97706")

        for ox, oy in self.env.opponents:
            offset = self.cell_size * 0.2
            x1 = ox * self.cell_size + offset
            y1 = (self.env.height - 1 - oy) * self.cell_size + offset
            self.canvas.create_rectangle(x1, y1, x1 + self.cell_size * 0.6, y1 + self.cell_size * 0.6, fill="#990000",
                                         outline="#7a0000")

        ax, ay = self.env.agent_pos
        offset = self.cell_size * 0.15
        x1 = ax * self.cell_size + offset
        y1 = (self.env.height - 1 - ay) * self.cell_size + offset
        self.canvas.create_oval(x1, y1, x1 + self.cell_size * 0.7, y1 + self.cell_size * 0.7, fill="#000066",
                                outline="#1e3a8a")

    def run_loop(self):
        self.btn.config(state="disabled")

        def step():
            if not self.env.is_done():
                percept = self.env.get_percept()
                if self.agent is not None:
                    action = self.agent.sense_and_act(percept)
                else:
                    action = random.choice(['Up', 'Down', 'Left', 'Right'])
                self.env.execute_action(action)

                self.draw_grid()
                self.label.config(text=f"Score: {self.env.score} | Steps: {self.env.steps} | Action: {action}")
                self.root.after(250, step)
            else:
                end_text = f"Collision! Game Over! Final Score: {self.env.score}" if self.env.collision else f"Finished! Final Score: {self.env.score}"
                self.label.config(text=end_text)
                self.btn.config(state="normal")

        step()


if __name__ == "__main__":
    from agent import SearchAgent  # swap for SimpleReflexAgent to see it get stuck

    search_agent = SearchAgent()
    search_agent.active_algo = 'AStar'

    root = tk.Tk()
    # Try a larger grid size like 12x12 with 15 food and 3 opponents!
    app = GridGameGUI(
        root, 
        width=12, 
        height=12, 
        num_food=15,
          num_opponents=0, 
          agent=search_agent
          )
    
    root.mainloop()
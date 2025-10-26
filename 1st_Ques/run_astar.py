import random
import heapq
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass

# Cell-local constants for cell values
EMPTY = 0
OBSTACLE = 1
START = 2
GOAL = 3

@dataclass
class Grid:
    rows: int
    cols: int
    obstacle_prob: float = 0.2

    def __post_init__(self):
        self.grid = [[EMPTY for _ in range(self.cols)] for _ in range(self.rows)]
        # place obstacles
        for r in range(self.rows):
            for c in range(self.cols):
                if random.random() < self.obstacle_prob:
                    self.grid[r][c] = OBSTACLE
        # choose start and goal in empty cells
        self.start = self._random_empty_cell()
        self.goal = self._random_empty_cell(exclude=self.start)
        sr, sc = self.start
        gr, gc = self.goal
        self.grid[sr][sc] = START
        self.grid[gr][gc] = GOAL

    def _random_empty_cell(self, exclude=None):
        attempts = 0
        while True:
            r = random.randrange(self.rows)
            c = random.randrange(self.cols)
            if self.grid[r][c] == EMPTY and (exclude is None or (r, c) != exclude):
                return (r, c)
            attempts += 1
            if attempts > self.rows * self.cols * 5:
                # fallback: scan for any empty
                for i in range(self.rows):
                    for j in range(self.cols):
                        if self.grid[i][j] == EMPTY and (exclude is None or (i, j) != exclude):
                            return (i, j)
                raise RuntimeError('No empty cell available')

    def in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def passable(self, r, c):
        return self.grid[r][c] != OBSTACLE

    def neighbors(self, r, c):
        # 8-connected grid (allow diagonals)
        directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        for dr, dc in directions:
            nr, nc = r+dr, c+dc
            if self.in_bounds(nr, nc) and self.passable(nr, nc):
                yield (nr, nc)

def heuristic_manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def heuristic_euclidean(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

def heuristic_diagonal(a, b):
    dx = abs(a[0]-b[0])
    dy = abs(a[1]-b[1])
    return max(dx, dy)

def astar(grid: Grid, heuristic):
    start = grid.start
    goal = grid.goal
    open_heap = []
    heapq.heappush(open_heap, (0, start))
    came_from = {start: None}
    gscore = {start: 0}
    nodes_expanded = 0

    while open_heap:
        _, current = heapq.heappop(open_heap)
        nodes_expanded += 1
        if current == goal:
            # reconstruct path
            path = []
            node = current
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path, nodes_expanded
        for nbr in grid.neighbors(*current):
            tentative_g = gscore[current] + (1.41421356 if (nbr[0]!=current[0] and nbr[1]!=current[1]) else 1)
            if nbr not in gscore or tentative_g < gscore[nbr]:
                gscore[nbr] = tentative_g
                f = tentative_g + heuristic(nbr, goal)
                heapq.heappush(open_heap, (f, nbr))
                came_from[nbr] = current
    return None, nodes_expanded


def visualize_grid(grid, path=None, title="Grid with Path", fname=None):
    img = np.zeros((grid.rows, grid.cols, 3))
    for r in range(grid.rows):
        for c in range(grid.cols):
            if grid.grid[r][c] == EMPTY:
                img[r, c] = [1, 1, 1]      # White
            elif grid.grid[r][c] == OBSTACLE:
                img[r, c] = [0, 0, 0]      # Black
            elif grid.grid[r][c] == START:
                img[r, c] = [0, 1, 0]      # Green
            elif grid.grid[r][c] == GOAL:
                img[r, c] = [1, 0, 0]      # Red
    if path:
        for (r, c) in path:
            if grid.grid[r][c] == EMPTY:
                img[r, c] = [0, 0, 1]      # Blue for path
    plt.figure(figsize=(grid.cols/2, grid.rows/2))
    plt.title(title)
    plt.imshow(img)
    plt.xticks([]), plt.yticks([])
    if fname:
        plt.savefig(fname, bbox_inches='tight')
    plt.close()


def experiment(trials=10, rows=10, cols=10, obstacle_prob=0.2):
    heuristics = {
        'Manhattan': heuristic_manhattan,
        'Euclidean': heuristic_euclidean,
        'Diagonal': heuristic_diagonal,
    }
    metrics = {h: {'nodes': [], 'path_length': [], 'time': [], 'success': [], 'depth': []} for h in heuristics}
    
    for trial in range(trials):
        grid = Grid(rows, cols, obstacle_prob)
        for h_name, h_fun in heuristics.items():
            start_time = time.time()
            path, nodes = astar(grid, h_fun)
            elapsed = time.time() - start_time
            metrics[h_name]['nodes'].append(nodes)
            metrics[h_name]['path_length'].append(len(path) if path else -1)
            metrics[h_name]['time'].append(elapsed)
            metrics[h_name]['success'].append(int(path is not None))
            # Max depth is length of path (if found), else nodes expanded
            if path:
                metrics[h_name]['depth'].append(len(path))
            else:
                metrics[h_name]['depth'].append(0)
        # Visualize first grid for each heuristic
        if trial == 0:
            for h_name, h_fun in heuristics.items():
                path, _ = astar(grid, h_fun)
                fname = f"visual_{h_name.replace(' ','_')}.png"
                visualize_grid(grid, path, title=f"{h_name} Path", fname=fname)
    return metrics


def show_advanced_performance(metrics, out_fname='metrics_boxplots.png'):
    labels = list(metrics.keys())
    # Box plot for path length
    plt.figure(figsize=(12, 4))
    plt.subplot(121)
    data = [[p for p in metrics[h]['path_length'] if p > 0] for h in labels]
    plt.boxplot(data, labels=labels)
    plt.title("Path Length Distribution")
    
    plt.subplot(122)
    data = [metrics[h]['nodes'] for h in labels]
    plt.boxplot(data, labels=labels)
    plt.title("Nodes Expanded Distribution")
    plt.tight_layout()
    plt.savefig(out_fname, bbox_inches='tight')
    plt.close()
    # Success rate
    print("\nSuccess Rate:")
    for h in labels:
        sr = 100 * sum(metrics[h]['success']) / len(metrics[h]['success'])
        print(f"{h}: {sr:.1f}%")


if __name__ == "__main__":
    metrics = experiment(trials=20, rows=8, cols=8, obstacle_prob=0.2)
    show_advanced_performance(metrics)

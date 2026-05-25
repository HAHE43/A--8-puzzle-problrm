"""
A* 算法解决 8 数码问题（带 Tkinter 图形界面）

功能：
1. 用户可输入任意初始状态和目标状态
2. 自动判断是否可解
3. 可随机生成初始状态
4. 使用 A* + 曼哈顿距离求最优解
5. 图形界面显示搜索结果、步数、路径，并可播放解题过程

运行方式：
python astar_8_puzzle_tkinter.py
"""

import tkinter as tk
from tkinter import messagebox
from queue import PriorityQueue
import random
import time


# =============================
# 8 数码核心算法部分
# =============================

class PuzzleState:
    """八数码状态节点"""

    def __init__(self, state, parent=None, move="", g=0, h=0):
        self.state = state              # 当前状态，长度为 9 的元组，例如 (1,2,3,4,5,6,7,8,0)
        self.parent = parent            # 父节点
        self.move = move                # 从父节点移动到当前节点的动作
        self.g = g                      # 起点到当前节点的实际代价
        self.h = h                      # 当前节点到目标节点的估计代价
        self.f = g + h                  # A* 评估函数 f = g + h

    def __lt__(self, other):
        """PriorityQueue 需要比较节点大小"""
        return self.f < other.f


def get_inversions(state):
    """计算逆序数，忽略空格 0"""
    nums = [x for x in state if x != 0]
    count = 0
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] > nums[j]:
                count += 1
    return count


def is_solvable(start, goal):
    """
    判断八数码是否可解。
    对于 3x3 八数码：
    初始状态和目标状态的逆序数奇偶性相同，则可解。
    """
    return get_inversions(start) % 2 == get_inversions(goal) % 2


def manhattan_distance(state, goal):
    """计算曼哈顿距离启发函数"""
    distance = 0
    for num in range(1, 9):
        current_index = state.index(num)
        goal_index = goal.index(num)

        current_x, current_y = divmod(current_index, 3)
        goal_x, goal_y = divmod(goal_index, 3)

        distance += abs(current_x - goal_x) + abs(current_y - goal_y)
    return distance


def get_neighbors(state):
    """生成当前状态的所有合法后继状态"""
    neighbors = []
    zero_index = state.index(0)
    x, y = divmod(zero_index, 3)

    directions = [
        (-1, 0, "上"),
        (1, 0, "下"),
        (0, -1, "左"),
        (0, 1, "右")
    ]

    for dx, dy, move in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < 3 and 0 <= ny < 3:
            new_index = nx * 3 + ny
            new_state = list(state)
            new_state[zero_index], new_state[new_index] = new_state[new_index], new_state[zero_index]
            neighbors.append((tuple(new_state), move))

    return neighbors


def reconstruct_path(node):
    """从目标节点回溯得到完整路径"""
    path = []
    moves = []

    while node:
        path.append(node.state)
        moves.append(node.move)
        node = node.parent

    path.reverse()
    moves.reverse()

    # 第一个 move 是空字符串，去掉
    return path, moves[1:]


def a_star(start, goal):
    """A* 搜索主函数"""
    if not is_solvable(start, goal):
        return None, None, 0

    open_list = PriorityQueue()
    start_node = PuzzleState(
        state=start,
        parent=None,
        move="",
        g=0,
        h=manhattan_distance(start, goal)
    )
    open_list.put(start_node)

    visited = {}  # 记录状态对应的最小 g 值
    visited[start] = 0

    expanded_nodes = 0

    while not open_list.empty():
        current = open_list.get()
        expanded_nodes += 1

        if current.state == goal:
            path, moves = reconstruct_path(current)
            return path, moves, expanded_nodes

        for next_state, move in get_neighbors(current.state):
            new_g = current.g + 1

            if next_state not in visited or new_g < visited[next_state]:
                visited[next_state] = new_g
                h = manhattan_distance(next_state, goal)
                next_node = PuzzleState(
                    state=next_state,
                    parent=current,
                    move=move,
                    g=new_g,
                    h=h
                )
                open_list.put(next_node)

    return None, None, expanded_nodes


def generate_random_state(goal):
    """
    随机生成一个相对于目标状态可解的初始状态。
    方法：从目标状态出发，随机移动空格若干步。
    """
    state = goal
    last_state = None

    for _ in range(80):
        neighbors = get_neighbors(state)

        # 尽量避免刚走一步又立刻走回来
        if last_state is not None:
            neighbors = [(s, m) for s, m in neighbors if s != last_state]

        next_state, _ = random.choice(neighbors)
        last_state = state
        state = next_state

    return state


def validate_state(values):
    """验证输入是否为 0~8 且不重复"""
    try:
        nums = tuple(int(v.get()) for v in values)
    except ValueError:
        return None

    if sorted(nums) != list(range(9)):
        return None

    return nums


# =============================
# Tkinter 图形界面部分
# =============================

class EightPuzzleApp:
    def __init__(self, root):
        self.root = root
        self.root.title("A* 算法解决 8 数码问题")
        self.root.geometry("960x720")
        self.root.resizable(True, True)

        self.default_start = (2, 8, 3, 1, 6, 4, 7, 0, 5)
        self.default_goal = (1, 2, 3, 4, 5, 6, 7, 8, 0)

        self.start_entries = []
        self.goal_entries = []

        self.solution_path = []
        self.solution_moves = []
        self.play_index = 0

        self.create_widgets()
        self.set_entries(self.start_entries, self.default_start)
        self.set_entries(self.goal_entries, self.default_goal)
        self.draw_board(self.default_start)

    def create_widgets(self):
        title = tk.Label(
            self.root,
            text="A* 算法解决 8 数码问题",
            font=("Microsoft YaHei", 22, "bold")
        )
        title.pack(pady=15)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill="both", expand=True)

        left_frame = tk.Frame(main_frame)
        left_frame.pack(side="left", padx=25, pady=10)

        right_frame = tk.Frame(main_frame)
        right_frame.pack(side="right", padx=25, pady=10)

        # 输入区
        input_frame = tk.LabelFrame(left_frame, text="状态输入", font=("Microsoft YaHei", 12))
        input_frame.pack(pady=10)

        tk.Label(input_frame, text="初始状态（0 表示空格）", font=("Microsoft YaHei", 11)).grid(row=0, column=0, padx=15, pady=8)
        tk.Label(input_frame, text="目标状态（0 表示空格）", font=("Microsoft YaHei", 11)).grid(row=0, column=1, padx=15, pady=8)

        start_grid = tk.Frame(input_frame)
        start_grid.grid(row=1, column=0, padx=20, pady=10)
        goal_grid = tk.Frame(input_frame)
        goal_grid.grid(row=1, column=1, padx=20, pady=10)

        self.start_entries = self.create_entry_grid(start_grid)
        self.goal_entries = self.create_entry_grid(goal_grid)

        # 按钮区
        button_frame = tk.Frame(left_frame)
        button_frame.pack(pady=10)

        tk.Button(button_frame, text="随机生成", width=12, command=self.random_start).grid(row=0, column=0, padx=6, pady=6)
        tk.Button(button_frame, text="判断是否可解", width=12, command=self.check_solvable).grid(row=0, column=1, padx=6, pady=6)
        tk.Button(button_frame, text="开始求解", width=12, command=self.solve).grid(row=1, column=0, padx=6, pady=6)
        tk.Button(button_frame, text="播放路径", width=12, command=self.play_solution).grid(row=1, column=1, padx=6, pady=6)
        tk.Button(button_frame, text="重置默认", width=12, command=self.reset_default).grid(row=2, column=0, padx=6, pady=6)
        tk.Button(button_frame, text="清空结果", width=12, command=self.clear_result).grid(row=2, column=1, padx=6, pady=6)

        # 棋盘显示区
        board_frame = tk.LabelFrame(right_frame, text="当前棋盘", font=("Microsoft YaHei", 12))
        board_frame.pack(pady=10)

        self.board_labels = []
        board_grid = tk.Frame(board_frame)
        board_grid.pack(padx=20, pady=20)

        for i in range(9):
            label = tk.Label(
                board_grid,
                text="",
                width=5,
                height=2,
                font=("Arial", 24, "bold"),
                relief="ridge",
                bg="#E8F0FE"
            )
            label.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            self.board_labels.append(label)

        # 结果区
        result_frame = tk.LabelFrame(self.root, text="运行结果", font=("Microsoft YaHei", 12))
        result_frame.pack(fill="both", expand=True, padx=25, pady=10)

        self.result_text = tk.Text(result_frame, height=10, font=("Consolas", 11))
        self.result_text.pack(fill="both", expand=True, padx=10, pady=10)

    def create_entry_grid(self, parent):
        entries = []
        for i in range(9):
            e = tk.Entry(parent, width=3, font=("Arial", 16), justify="center")
            e.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            entries.append(e)
        return entries

    def set_entries(self, entries, state):
        for entry, value in zip(entries, state):
            entry.delete(0, tk.END)
            entry.insert(0, str(value))

    def draw_board(self, state):
        for label, value in zip(self.board_labels, state):
            if value == 0:
                label.config(text="", bg="#FFFFFF")
            else:
                label.config(text=str(value), bg="#E8F0FE")

    def get_start_goal(self):
        start = validate_state(self.start_entries)
        goal = validate_state(self.goal_entries)

        if start is None:
            messagebox.showerror("输入错误", "初始状态必须由 0~8 组成，且不能重复。")
            return None, None

        if goal is None:
            messagebox.showerror("输入错误", "目标状态必须由 0~8 组成，且不能重复。")
            return None, None

        return start, goal

    def random_start(self):
        goal = validate_state(self.goal_entries)
        if goal is None:
            messagebox.showerror("输入错误", "请先输入合法目标状态。")
            return

        start = generate_random_state(goal)
        self.set_entries(self.start_entries, start)
        self.draw_board(start)
        self.result_text.insert(tk.END, "已随机生成一个可解初始状态。\n")

    def check_solvable(self):
        start, goal = self.get_start_goal()
        if start is None or goal is None:
            return

        self.draw_board(start)

        start_inv = get_inversions(start)
        goal_inv = get_inversions(goal)

        if is_solvable(start, goal):
            msg = "该八数码问题可解。"
        else:
            msg = "该八数码问题不可解。"

        self.result_text.insert(tk.END, "\n【可解性判断】\n")
        self.result_text.insert(tk.END, f"初始状态逆序数：{start_inv}\n")
        self.result_text.insert(tk.END, f"目标状态逆序数：{goal_inv}\n")
        self.result_text.insert(tk.END, msg + "\n")
        messagebox.showinfo("判断结果", msg)

    def solve(self):
        start, goal = self.get_start_goal()
        if start is None or goal is None:
            return

        self.draw_board(start)
        self.result_text.insert(tk.END, "\n【A* 搜索开始】\n")
        self.result_text.see(tk.END)
        self.root.update()

        begin_time = time.time()
        path, moves, expanded_nodes = a_star(start, goal)
        end_time = time.time()

        if path is None:
            self.solution_path = []
            self.solution_moves = []
            self.result_text.insert(tk.END, "该问题不可解，无法搜索到目标状态。\n")
            messagebox.showwarning("无解", "该八数码问题不可解。")
            return

        self.solution_path = path
        self.solution_moves = moves
        self.play_index = 0

        self.result_text.insert(tk.END, f"搜索成功！\n")
        self.result_text.insert(tk.END, f"最少移动步数：{len(moves)}\n")
        self.result_text.insert(tk.END, f"扩展节点数：{expanded_nodes}\n")
        self.result_text.insert(tk.END, f"运行时间：{end_time - begin_time:.6f} 秒\n")
        self.result_text.insert(tk.END, f"移动序列：{' -> '.join(moves)}\n")
        self.result_text.insert(tk.END, "\n路径状态：\n")

        for index, state in enumerate(path):
            self.result_text.insert(tk.END, f"Step {index}:\n")
            self.result_text.insert(tk.END, self.format_state(state) + "\n")

        self.result_text.see(tk.END)
        messagebox.showinfo("搜索完成", f"搜索成功！最少需要 {len(moves)} 步。")

    def play_solution(self):
        if not self.solution_path:
            messagebox.showwarning("提示", "请先点击“开始求解”。")
            return

        self.play_index = 0
        self.play_next_step()

    def play_next_step(self):
        if self.play_index < len(self.solution_path):
            self.draw_board(self.solution_path[self.play_index])
            self.play_index += 1
            self.root.after(600, self.play_next_step)

    def reset_default(self):
        self.set_entries(self.start_entries, self.default_start)
        self.set_entries(self.goal_entries, self.default_goal)
        self.draw_board(self.default_start)
        self.clear_result()

    def clear_result(self):
        self.result_text.delete("1.0", tk.END)

    @staticmethod
    def format_state(state):
        lines = []
        for i in range(0, 9, 3):
            line = " ".join("_" if x == 0 else str(x) for x in state[i:i + 3])
            lines.append(line)
        return "\n".join(lines)


if __name__ == "__main__":
    root = tk.Tk()
    app = EightPuzzleApp(root)
    root.mainloop()

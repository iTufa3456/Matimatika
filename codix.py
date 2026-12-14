import ast
import itertools
import json
import math
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


TOKEN_PATTERN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|[()+*/-]")
NUMBER_PATTERN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")


def parse_expression(expression):
    compact = re.sub(r"\s+", "", expression)
    tokens = TOKEN_PATTERN.findall(compact)
    if not tokens or "".join(tokens) != compact:
        raise ValueError("В уравнении есть неподдерживаемые символы.")

    expanded = []
    for token in tokens:
        if expanded:
            previous = expanded[-1]
            ends_value = NUMBER_PATTERN.fullmatch(previous) or previous.isidentifier() or previous == ")"
            starts_value = token.isidentifier() or token == "("
            if ends_value and starts_value:
                expanded.append("*")
        expanded.append(token)

    try:
        tree = ast.parse("".join(expanded), mode="eval").body
    except SyntaxError:
        raise ValueError("Не удалось разобрать выражение. Проверьте знаки и скобки.") from None

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return {}, float(node.value)
        if isinstance(node, ast.Name):
            return {node.id: 1.0}, 0.0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            coefficients, constant = evaluate(node.operand)
            factor = -1 if isinstance(node.op, ast.USub) else 1
            return {name: factor * value for name, value in coefficients.items()}, factor * constant
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, left_constant = evaluate(node.left)
            right, right_constant = evaluate(node.right)
            factor = -1 if isinstance(node.op, ast.Sub) else 1
            result = left.copy()
            for name, value in right.items():
                result[name] = result.get(name, 0.0) + factor * value
            return result, left_constant + factor * right_constant
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left, left_constant = evaluate(node.left)
            right, right_constant = evaluate(node.right)
            if left and right:
                raise ValueError("Поддерживаются только линейные уравнения.")
            if left:
                return {name: value * right_constant for name, value in left.items()}, left_constant * right_constant
            return {name: value * left_constant for name, value in right.items()}, right_constant * left_constant
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            numerator, numerator_constant = evaluate(node.left)
            denominator, denominator_constant = evaluate(node.right)
            if denominator:
                raise ValueError("Делить можно только на число.")
            if denominator_constant == 0:
                raise ValueError("На ноль делить нельзя.")
            return (
                {name: value / denominator_constant for name, value in numerator.items()},
                numerator_constant / denominator_constant,
            )
        raise ValueError("Поддерживаются числа, переменные и операции +, -, *, / со скобками.")

    return evaluate(tree)


def parse_system(text):
    equations = [line.strip() for line in text.splitlines() if line.strip()]
    if not equations:
        raise ValueError("Введите хотя бы одно уравнение.")

    variables = []
    parsed_rows = []
    values = []
    for number, equation in enumerate(equations, 1):
        if equation.count("=") != 1:
            raise ValueError(f"В строке {number} должен быть один знак =.")
        left_text, right_text = equation.split("=")
        left, left_constant = parse_expression(left_text)
        right, right_constant = parse_expression(right_text)
        for name in (*left.keys(), *right.keys()):
            if name not in variables:
                variables.append(name)
        parsed_rows.append((left, right))
        values.append(right_constant - left_constant)

    size = len(variables)
    if size == 0:
        raise ValueError("В уравнениях должна быть хотя бы одна переменная.")
    if size > 12 or len(equations) != size:
        raise ValueError("Число уравнений должно совпадать с числом переменных (от 1 до 12).")

    matrix = [
        [left.get(name, 0.0) - right.get(name, 0.0) for name in variables]
        for left, right in parsed_rows
    ]
    if not all(math.isfinite(value) for row in matrix for value in row) or not all(math.isfinite(value) for value in values):
        raise ValueError("Вычисления дали слишком большое или некорректное число.")
    return variables, matrix, values


def solve_linear_system(matrix, values):
    size = len(matrix)
    augmented = [row[:] + [value] for row, value in zip(matrix, values)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("У системы нет единственного решения: проверьте уравнения на зависимость.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [augmented[row][-1] for row in range(size)]


def make_diagonal_nonzero(matrix, values):
    size = len(matrix)
    if all(abs(matrix[index][index]) > 1e-12 for index in range(size)):
        return matrix, values

    row_to_column = [-1] * size

    def assign_row(column, visited):
        candidates = sorted(range(size), key=lambda row: abs(matrix[row][column]), reverse=True)
        for row in candidates:
            if row in visited or abs(matrix[row][column]) <= 1e-12:
                continue
            visited.add(row)
            if row_to_column[row] == -1 or assign_row(row_to_column[row], visited):
                row_to_column[row] = column
                return True
        return False

    for column in range(size):
        if not assign_row(column, set()):
            raise ValueError("Для итерационного метода не удалось подобрать ненулевые диагональные коэффициенты.")

    ordered_rows = [0] * size
    for row, column in enumerate(row_to_column):
        ordered_rows[column] = row
    return [matrix[row] for row in ordered_rows], [values[row] for row in ordered_rows]


def iterate_system(matrix, values, epsilon, seidel):
    size = len(matrix)
    if any(abs(matrix[index][index]) <= 1e-12 for index in range(size)):
        raise ValueError("Для итерационного шага нужен ненулевой коэффициент на диагонали.")
    previous = [0.0] * size
    residual_limit = epsilon

    for iteration in range(1, 10001):
        current = previous[:]
        for row in range(size):
            source = current if seidel else previous
            remainder = sum(matrix[row][column] * source[column] for column in range(size) if column != row)
            current[row] = (values[row] - remainder) / matrix[row][row]

        if not all(math.isfinite(value) and abs(value) < 1e100 for value in current):
            break
        difference = max(abs(current[index] - previous[index]) for index in range(size))
        residual = max(
            abs(sum(coefficient * value for coefficient, value in zip(row, current)) - target)
            for row, target in zip(matrix, values)
        )
        if difference <= epsilon and residual <= residual_limit:
            return current, iteration
        previous = current

    method = "Метод Зейделя" if seidel else "Метод простых итераций"
    raise ValueError(f"{method} не сошёлся за 10 000 шагов. Попробуйте метод Гаусса или измените точность.")


def solve_iterative(matrix, values, epsilon, seidel=False):
    size = len(matrix)
    if size <= 4:
        row_orders = itertools.permutations(range(size))
    else:
        reordered, reordered_values = make_diagonal_nonzero(matrix, values)
        row_orders = [None]

    last_error = None
    for row_order in row_orders:
        if row_order is None:
            candidate_matrix, candidate_values = reordered, reordered_values
        else:
            candidate_matrix = [matrix[row] for row in row_order]
            candidate_values = [values[row] for row in row_order]
        try:
            return iterate_system(candidate_matrix, candidate_values, epsilon, seidel)
        except ValueError as error:
            last_error = error
    raise last_error


def solve_by_method(matrix, values, method, epsilon):
    if method == "gauss":
        return solve_linear_system(matrix, values), None, "Гаусс", None

    methods = {
        "iteration": (False, "Простые итерации"),
        "seidel": (True, "Зейдель"),
    }
    if method == "auto":
        attempts = ["iteration", "seidel"]
    elif method in methods:
        attempts = [method, "seidel" if method == "iteration" else "iteration"]
    else:
        raise ValueError("Выберите один из доступных методов.")

    solutions = []
    for candidate in attempts:
        seidel, label = methods[candidate]
        try:
            solution, iterations = solve_iterative(matrix, values, epsilon, seidel=seidel)
        except ValueError:
            continue
        if method != "auto":
            note = None if candidate == method else f"Выбранный метод не сошёлся; использован метод {label}."
            return solution, iterations, label, note
        solutions.append((iterations, solution, label))

    if solutions:
        iterations, solution, label = min(solutions, key=lambda item: item[0])
        return solution, iterations, label, None

    solution = solve_linear_system(matrix, values)
    return solution, None, "Гаусс", "Итерационные методы не сошлись; автоматически применён метод Гаусса."


class SolverHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        content = Path(__file__).with_name("index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != "/api/solve":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Некорректный размер запроса.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("equations"), str):
                raise ValueError("Введите систему уравнений текстом.")
            method = payload.get("method", "auto")
            methods = {"auto", "gauss", "iteration", "seidel"}
            if method not in methods:
                raise ValueError("Выберите один из доступных методов.")
            try:
                epsilon = float(payload.get("epsilon", 1e-4))
            except (TypeError, ValueError):
                raise ValueError("Точность должна быть числом.") from None
            if not math.isfinite(epsilon) or not 1e-12 <= epsilon <= 1:
                raise ValueError("Точность должна быть в диапазоне от 1e-12 до 1.")

            variables, matrix, values = parse_system(payload["equations"])
            solution, iterations, method_used, notice = solve_by_method(matrix, values, method, epsilon)
            residual = max(
                abs(sum(a * x for a, x in zip(row, solution)) - value)
                for row, value in zip(matrix, values)
            )
            self.send_json(200, {
                "variables": variables,
                "solution": solution,
                "residual": residual,
                "iterations": iterations,
                "method_used": method_used,
                "notice": notice,
            })
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "Не удалось прочитать данные формы."})
        except ValueError as error:
            self.send_json(400, {"error": str(error)})

    def send_json(self, status, payload):
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format_string, *args):
        print(f"[{self.log_date_time_string()}] {format_string % args}")


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), SolverHandler)
    print("Решатель запущен: http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    finally:
        server.server_close()
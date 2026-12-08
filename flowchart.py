"""Python source -> the structure of its flowchart, for the page's flowchart view.

Only parses the code (ast), never runs it. server.py answers /api/flowchart
with it; the page lays the result out and draws it (static/flowchart.js), this
side just says what the boxes are.

    to_json(source) -> JSON text:
      {"ok": true, "charts": [chart, ...]}
      {"ok": false, "error": "...", "line": n}

    chart:  {"kind": "module" | "function", "name": str, "title": str,
             "line": n, "body": [block, ...]}
      the module comes first, then every function (methods as Class.name), in
      the order they appear; a def is its own chart, not a box in its parent

    block:
      {"t": "stmt", "shape": "process" | "io", "text": str, "lines": [a, b]}
          io = the statement calls input() or print() -- the parallelogram
      {"t": "if", "cond": str, "lines": [a, b], "then": [...], "else": [...]}
          elif is an if inside else
      {"t": "loop", "kind": "while" | "for", "cond": str, "lines": [a, b],
       "body": [...], "orelse": [...]}
      {"t": "break" | "continue", "lines": [a, a]}
      {"t": "end", "text": str, "lines": [a, b]}     return / raise: a terminal

    lines are 1-based and inclusive, so the page can light up the box the
    tracer is on.
"""

import ast
import json

IO_CALLS = {"input", "print"}
MAX_TEXT = 400   # the page shortens further; this only bounds the reply


def _one_line(text):
    """a statement written over several lines, as one"""
    parts = [p.strip() for p in text.splitlines()]
    out = " ".join(p for p in parts if p)
    return out if len(out) <= MAX_TEXT else out[: MAX_TEXT - 1] + "…"


class _Converter:
    def __init__(self, source):
        self.source = source
        self.charts = []

    def seg(self, node):
        text = ast.get_source_segment(self.source, node)
        if text is None:
            text = ast.unparse(node)
        return _one_line(text)

    @staticmethod
    def lines(node, last=None):
        end = last if last is not None else node
        return [node.lineno, getattr(end, "end_lineno", None) or node.lineno]

    @staticmethod
    def is_io(node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in IO_CALLS:
                return True
        return False

    # ---- charts ----------------------------------------------------------

    def module(self, tree):
        self.charts.append(None)   # the module goes first, functions after it
        body = self.block_list(tree.body, docstring=True)
        self.charts[0] = {"kind": "module", "name": "", "title": "", "line": 1, "body": body}
        return self.charts

    def function(self, node, prefix):
        name = prefix + node.name
        slot = len(self.charts)
        self.charts.append(None)   # keep definition order with nested defs after
        body = self.block_list(node.body, docstring=True, prefix=name + ".")
        args = ast.unparse(node.args)
        self.charts[slot] = {
            "kind": "function",
            "name": name,
            "title": f"{node.name}({args})",
            "line": node.lineno,
            "body": body,
        }

    # ---- statements ------------------------------------------------------

    def block_list(self, stmts, docstring=False, prefix=""):
        out = []
        for i, node in enumerate(stmts):
            if (
                docstring
                and i == 0
                and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            out.extend(self.statement(node, prefix))
        return out

    def statement(self, node, prefix):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.function(node, prefix)
            return []
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.statement(sub, prefix + node.name + ".")
            return []
        if isinstance(node, ast.Pass):
            return []

        if isinstance(node, ast.If):
            return [{
                "t": "if",
                "cond": self.seg(node.test),
                "lines": self.lines(node, node.test),
                "then": self.block_list(node.body, prefix=prefix),
                "else": self.block_list(node.orelse, prefix=prefix),
            }]

        if isinstance(node, ast.While):
            return [{
                "t": "loop",
                "kind": "while",
                "cond": self.seg(node.test),
                "lines": self.lines(node, node.test),
                "body": self.block_list(node.body, prefix=prefix),
                "orelse": self.block_list(node.orelse, prefix=prefix),
            }]

        if isinstance(node, (ast.For, ast.AsyncFor)):
            return [{
                "t": "loop",
                "kind": "for",
                "cond": f"for {self.seg(node.target)} in {self.seg(node.iter)}",
                "lines": self.lines(node, node.iter),
                "body": self.block_list(node.body, prefix=prefix),
                "orelse": self.block_list(node.orelse, prefix=prefix),
            }]

        if isinstance(node, ast.Break):
            return [{"t": "break", "lines": self.lines(node)}]
        if isinstance(node, ast.Continue):
            return [{"t": "continue", "lines": self.lines(node)}]

        if isinstance(node, (ast.Return, ast.Raise)):
            return [{"t": "end", "text": self.seg(node), "lines": self.lines(node)}]

        if isinstance(node, (ast.With, ast.AsyncWith)):
            head = "with " + ", ".join(self.seg(item.context_expr) + (
                f" as {self.seg(item.optional_vars)}" if item.optional_vars is not None else ""
            ) for item in node.items)
            first = node.items[-1].optional_vars or node.items[-1].context_expr
            return [{
                "t": "stmt",
                "shape": "io" if any(self.is_io(i.context_expr) for i in node.items) else "process",
                "text": _one_line(head),
                "lines": self.lines(node, first),
            }] + self.block_list(node.body, prefix=prefix)

        if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            return self.try_block(node, prefix)

        if type(node).__name__ == "Match":
            return self.match_block(node, prefix)

        # assignments, expressions, imports, del, assert, global ...
        return [{
            "t": "stmt",
            "shape": "io" if self.is_io(node) else "process",
            "text": self.seg(node),
            "lines": self.lines(node),
        }]

    def try_block(self, node, prefix):
        """the body on the main path, then "did it raise?" -- a simplification
        (it could raise anywhere in the body), but the one flowcharts use"""
        handled = self.block_list(node.orelse, prefix=prefix)
        chain = None
        for h in reversed(node.handlers):
            label = "except" + (f" {self.seg(h.type)}" if h.type is not None else "")
            if h.name:
                label += f" as {h.name}"
            body = self.block_list(h.body, prefix=prefix)
            if chain is None and h.type is None:
                chain = body   # a bare except catches whatever is left
                continue
            chain = [{
                "t": "if",
                "cond": label,
                "lines": [h.lineno, (h.type.end_lineno if h.type is not None else h.lineno)],
                "then": body,
                "else": chain or [],
            }]
        out = self.block_list(node.body, prefix=prefix)
        if node.handlers:
            first = node.handlers[0]
            out.append({
                "t": "if",
                "cond": "error?",
                # a typed handler's own diamond has its line; a bare except has none
                "lines": [first.lineno, first.lineno] if first.type is None else [],
                "then": chain or [],
                "else": handled,
            })
        else:
            out.extend(handled)
        out.extend(self.block_list(node.finalbody, prefix=prefix))
        return out

    def match_block(self, node, prefix):
        subject = self.seg(node.subject)
        chain = []
        for case in reversed(node.cases):
            pattern = self.seg(case.pattern)
            body = self.block_list(case.body, prefix=prefix)
            if pattern == "_" and case.guard is None:
                chain = body
                continue
            cond = f"{subject} matches {pattern}"
            if case.guard is not None:
                cond += f" if {self.seg(case.guard)}"
            chain = [{
                "t": "if",
                "cond": cond,
                "lines": [case.pattern.lineno, (case.guard or case.pattern).end_lineno],
                "then": body,
                "else": chain,
            }]
        return chain


def to_json(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return json.dumps({"ok": False, "error": e.msg or "invalid syntax", "line": e.lineno})
    except (ValueError, RecursionError, MemoryError) as e:
        return json.dumps({"ok": False, "error": str(e) or type(e).__name__, "line": None})
    try:
        charts = _Converter(source).module(tree)
    except RecursionError:
        return json.dumps({"ok": False, "error": "the code is nested too deeply to draw", "line": None})
    return json.dumps({"ok": True, "charts": charts}, ensure_ascii=False)

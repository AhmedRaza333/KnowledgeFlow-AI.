"""A small agent: plan, run whitelisted tools, report every step."""
import ast
import json
import operator
import re

TOOLS = {"search": "answer a question from the documents",
         "calculate": "evaluate arithmetic",
         "list": "list the uploaded documents",
         "summarize": "summarize one document; input is its file name"}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg, ast.Mod: operator.mod}


def calculate(expression: str) -> float:
    """Safe arithmetic: walks the syntax tree and never calls eval()."""
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e12:
                raise ValueError("Number too large.")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError("Only + - * / % and brackets are allowed.")
    if len(expression) > 100:
        raise ValueError("Expression too long.")
    try:
        return walk(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ZeroDivisionError) as exc:
        raise ValueError("Invalid expression.") from exc


def rule_plan(task: str, documents: list[str]) -> list[dict]:
    plan = []
    for part in re.split(r"\bthen\b|;", task, flags=re.I):
        part = part.strip(" ,.")
        if not part:
            continue
        maths = re.search(r"[\d(][\d\s.()+\-*/%]*[+\-*/%]\s*[\d(][\d\s.()+\-*/%]*", part)
        named = next((d for d in documents if d.lower() in part.lower()), None)
        if re.search(r"summar", part, re.I) and named:
            plan.append({"tool": "summarize", "input": named})
        elif re.search(r"\b(list|which|show)\b.*\b(documents|files)\b", part, re.I):
            plan.append({"tool": "list", "input": ""})
        elif maths and re.match(r"(calculate|compute|what is)?\s*[\d(]", part, re.I):
            plan.append({"tool": "calculate", "input": maths.group().strip()})
        else:
            plan.append({"tool": "search", "input": part})
    return plan[:3]


def llm_plan(task: str, documents: list[str], llm) -> list[dict]:
    prompt = (f"Tools: {json.dumps(TOOLS)}\nDocuments: {documents}\nTask: {task}\n"
              'Reply with only a JSON list of at most 3 steps: [{"tool": "...", "input": "..."}]')
    reply = llm.generate([{"role": "user", "content": prompt}], 120)
    steps = json.loads(reply[reply.index("["):reply.rindex("]") + 1])
    if not steps or any(s.get("tool") not in TOOLS or not isinstance(s.get("input"), str)
                        for s in steps):
        raise ValueError("Invalid plan")
    return steps[:3]


def run_agent(task: str, kb, llm) -> dict:
    documents = kb.list_documents()
    planner = "rules"
    plan = None
    if llm.backend == "local":
        try:
            plan, planner = llm_plan(task, documents, llm), "llm"
        except (ValueError, AttributeError, TypeError):
            pass  # small models sometimes return bad JSON; fall back to rules
    plan = plan or rule_plan(task, documents)
    steps, sources = [], []
    for step in plan:
        tool, value = step["tool"], step["input"]
        try:
            if tool == "calculate":
                output = f"{value} = {calculate(value)}"
            elif tool == "list":
                output = ", ".join(documents) or "No documents uploaded."
            else:
                if tool == "summarize":
                    hits = [c for c in kb.chunks if c["source"] == value][:3]
                    question = "Summarize this document."
                else:
                    hits, question = kb.search(value), value
                output = llm.answer(question, hits, len(sources) + 1)
                sources += hits
        except ValueError as exc:
            output = f"Step failed: {exc}"
        steps.append({"tool": tool, "input": value, "output": output})
    return {"planner": planner, "steps": steps, "sources": sources,
            "answer": "\n\n".join(s["output"] for s in steps) or "Nothing to do."}

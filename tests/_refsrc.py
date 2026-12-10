"""읽기 전용 reference 파일에서 필요한 정의만 import 없이 불러온다.

docs/reference/singleUAV_offboard_adp.py 는 module level 에서 rclpy 를 import 하므로 import 하지 않는다. ast 로 파싱해
(1) 값이 literal 인 module level UPPER_CASE 상수와 (2) 이름으로 고른 FunctionDef / ClassDef 만 numpy / math /
dataclasses 를 채운 namespace 에서 exec 한다. parity 시험(inversion, lin3, normalization, trajectories, attack)이 쓴다.
"""
from __future__ import annotations

import ast
import math
import os
import sys
import types
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_N = os.path.join(ROOT, "docs", "reference", "singleUAV_offboard_adp.py")


def load_ref(names, path: str = REF_N) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    mod_name = "refsrc_" + "_".join(sorted(names))
    module = types.ModuleType(mod_name)          # dataclass 는 정의한 module 이 sys.modules 에 있어야 한다
    sys.modules[mod_name] = module
    ns = module.__dict__
    ns.update({"np": np, "math": math, "dataclass": dataclass, "field": field, "Enum": Enum, "auto": auto,
               "NAN": float("nan")})
    consts = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(t, (ast.Name, ast.Tuple)) for t in node.targets):
            try:
                val = ast.literal_eval(node.value)
            except Exception:  # noqa: BLE001
                continue
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    ns[t.id] = val
                elif isinstance(t, ast.Tuple) and isinstance(val, tuple) and len(t.elts) == len(val):
                    for e, v in zip(t.elts, val):
                        if isinstance(e, ast.Name) and e.id.isupper():
                            ns[e.id] = v
            consts.append(node)
    wanted = set(names)
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    missing = wanted - {n.name for n in defs}
    if missing:
        raise KeyError(f"not found in {path}: {sorted(missing)}")
    mod = ast.Module(body=defs, type_ignores=[])
    exec(compile(mod, path, "exec"), ns)   # noqa: S102 (정의만 실행, module level 코드는 없다)
    return ns

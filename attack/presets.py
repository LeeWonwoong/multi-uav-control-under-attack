"""main.py --attack 의 이름 붙은 attack. Isaac 비교(scripts/portfolio_one_vs_four.py KINDS)와 같은 신호다.

  gamma2   gamma 2.0 H-inf game 의 최악 attack, w = L e (attack.opt.source game, attack/worst_case.py)
  gamma16  같은 game 을 gamma 1.6 으로 푼 것. attacker 이득만 커지고 제어기는 설계 그대로다.
  sine     config/attack.yaml 의 다중 주파수 sine. 진폭 = attack.gain x attack.sine.amp 이고, field profile 은
           attack.gain 을 낮춰 신호가 field 상한 attack.w_max 안에 들게 한다.
game attack 은 attack.gain x attack.opt.scale = 1 이어야 하므로(attack/worst_case.py) 둘 다 1 로 둔다.
attack 블록만 바꾼다. trigger (window | rc), w_max, window 는 profile 값 그대로다.
"""
from __future__ import annotations

GAME = {"enabled": True, "profile": "opt", "gain": 1.0, "opt.scale": 1.0, "opt.source": "game"}
PRESETS = {
    "gamma2": {**GAME, "opt.gamma": 2.0},
    "gamma16": {**GAME, "opt.gamma": 1.6},
    "sine": {"enabled": True, "profile": "sine"},
}
ALIASES = {"sin": "sine", "gamma1.6": "gamma16", "gamma2.0": "gamma2", "g20": "gamma2", "g16": "gamma16"}


def preset_name(name: str):
    """표준 preset 이름. `name` 이 preset 이 아니면 None."""
    name = ALIASES.get(name, name)
    return name if name in PRESETS else None


def apply_preset(cfg_attack: dict, name: str) -> bool:
    """preset `name` 을 attack 블록에 쓴다(블록 안의 점 표기 키). `name` 이 preset 이 아니면 False."""
    key = preset_name(name)
    if key is None:
        return False
    for dotted, v in PRESETS[key].items():
        d = cfg_attack
        *path, last = dotted.split(".")
        for p in path:
            d = d.setdefault(p, {})
        d[last] = v
    return True

"""Joint names, palm frames and articulation slots for each Bench2Dex robot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

HAND_TYPES = ("sharpa", "allegro", "shadow", "wuji")
SIDES = ("left", "right")


def sanitize_joint_name(name: str) -> str:
    # The only declared URDF -> Isaac rename. Never infer left/right aliases.
    return name.replace(".", "_")


def named_indices(names, required) -> tuple[int, ...]:
    names = tuple(sanitize_joint_name(str(x)) for x in names)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate/colliding joint names after dot sanitization")
    lookup = {name: i for i, name in enumerate(names)}
    missing = [name for name in required if sanitize_joint_name(name) not in lookup]
    if missing:
        raise ValueError(f"Missing named joints: {missing}")
    return tuple(lookup[sanitize_joint_name(name)] for name in required)


@dataclass(frozen=True)
class RobotProfile:
    hand_type: str
    hand_type_id: int
    robot_key: str
    urdf_relative_path: str
    arm_joint_names: Mapping[str, tuple[str, ...]]
    finger_joint_names: Mapping[str, tuple[str, ...]]
    eef_frames: Mapping[str, str]
    faas_indices: tuple[int, ...]
    codec_signs: Mapping[str, tuple[float, ...]]

    def __post_init__(self):
        if self.hand_type not in HAND_TYPES or HAND_TYPES[self.hand_type_id] != self.hand_type:
            raise ValueError("Invalid hand type/id")
        n = self.native_dof
        if len(self.faas_indices) != n or len(set(self.faas_indices)) != n:
            raise ValueError("Invalid FAAS slot mapping")
        if not all(0 <= i < 32 for i in self.faas_indices):
            raise ValueError("FAAS index outside 32 slots")
        for side in SIDES:
            if (
                len(self.finger_joint_names[side]) != n
                or len(self.codec_signs[side]) != n
                or any(x not in (-1, 1) for x in self.codec_signs[side])
            ):
                raise ValueError("Invalid codec-side metadata")
        all_names = self.full_joint_names
        if len(set(all_names)) != len(all_names):
            raise ValueError("Overlapping arm/finger/side names")
        if self.hand_type == "shadow" and (
            n != 22 or any("WRJ" in x for side in SIDES for x in self.finger_joint_names[side])
        ):
            raise ValueError("Shadow wrists must belong to arm8, never hand22")

    @property
    def native_dof(self) -> int:
        return len(self.finger_joint_names["right"])

    @property
    def full_joint_names(self) -> tuple[str, ...]:
        return tuple(
            x
            for kind in (self.arm_joint_names, self.finger_joint_names)
            for side in SIDES
            for x in kind[side]
        )


_SHARPA = tuple(
    [f"right_thumb_{j}" for j in ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")]
    + [
        f"right_{f}_{j}"
        for f in ("index", "middle", "ring")
        for j in ("MCP_FE", "MCP_AA", "PIP", "DIP")
    ]
    + [f"right_pinky_{j}" for j in ("CMC", "MCP_FE", "MCP_AA", "PIP", "DIP")]
)
_ALLEGRO = tuple(f"joint_{i}.0" for i in range(16))
_SHADOW = tuple(
    [f"{f}J{j}" for f in ("FF", "MF", "RF") for j in (4, 3, 2, 1)]
    + [f"LFJ{j}" for j in (5, 4, 3, 2, 1)]
    + [f"THJ{j}" for j in (5, 4, 3, 2, 1)]
)
_WUJI = tuple(f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5))
_UR5 = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def _profile(
    hand,
    key,
    urdf,
    arm_left,
    arm_right,
    fingers_left,
    fingers_right,
    frames,
    slots,
    left_signs,
):
    n = len(fingers_right)
    return RobotProfile(
        hand,
        HAND_TYPES.index(hand),
        key,
        urdf,
        dict(left=tuple(arm_left), right=tuple(arm_right)),
        dict(left=tuple(fingers_left), right=tuple(fingers_right)),
        frames,
        tuple(slots),
        dict(left=tuple(left_signs), right=(1.0,) * n),
    )


PROFILES = {
    "sharpa": _profile(
        "sharpa",
        "multi_iiwa7_with_sharpa",
        "kuka+sharpa/multi_iiwa7_with_sharpa.urdf",
        [f"A{i}" for i in range(1, 8)],
        [f"multi_A{i}" for i in range(1, 8)],
        [x.replace("right_", "left_") for x in _SHARPA],
        ["multi_" + x for x in _SHARPA],
        dict(left="left_hand_C_MC", right="multi_right_hand_C_MC"),
        [1, 27, 2, 26, 3, 7, 6, 8, 9, 12, 11, 13, 14, 17, 16, 18, 19, 25, 22, 21, 23, 24],
        [1] * 22,
    ),
    "allegro": _profile(
        "allegro",
        "multi_panda_with_allegro",
        "panda+allegro/multi_panda_with_allegro.urdf",
        [f"panda_joint{i}" for i in range(1, 8)],
        [f"multi_panda_joint{i}" for i in range(1, 8)],
        tuple(f"joint_{i}.0" for i in (8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15)),
        ["multi_" + x for x in _ALLEGRO],
        dict(left="palm", right="multi_palm"),
        [5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 1, 0, 2, 3],
        [-1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1],
    ),
    "shadow": _profile(
        "shadow",
        "multi_ur5_shadow_hand_with_flange",
        "ur5+shadow_hand/urdf/Multi_UR5_shadow_hand_with_flange.urdf",
        ["L_arm_" + x for x in _UR5] + ["l_WRJ2", "l_WRJ1"],
        list(_UR5) + ["WRJ2", "WRJ1"],
        ["l_" + x for x in _SHADOW],
        _SHADOW,
        dict(left="l_palm", right="palm"),
        [6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 25, 21, 22, 23, 24, 0, 1, 26, 3, 4],
        [1] * 22,
    ),
    "wuji": _profile(
        "wuji",
        "multi_ur5_wuji_with_flange",
        "ur5+wuji/urdf/Multi_UR5_wuji_with_flange.urdf",
        ["L_arm_" + x for x in _UR5],
        _UR5,
        [x.replace("right_", "left_") for x in _WUJI],
        _WUJI,
        dict(left="left_palm_link", right="right_palm_link"),
        [1, 2, 3, 4, 7, 6, 8, 9, 12, 11, 13, 14, 17, 16, 18, 19, 22, 21, 23, 24],
        [1, 1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1],
    ),
}

TASKS = {
    "21_condiment_box_loading": "wuji",
    "26_canned_food_tray_line_arrangement": "sharpa",
    "27_ball_box_loading": "wuji",
    "32_baking_tray_prep_with_tools": "sharpa",
    "43_fridge_fruit_shelf_sorting": "shadow",
    "64_sports_ball_cup_sort": "allegro",
    "73_jigsaw_puzzle_assembly": "sharpa",
    "76_soup_serving": "shadow",
}


def get_robot_profile(value: str | RobotProfile) -> RobotProfile:
    if isinstance(value, RobotProfile):
        return value
    return PROFILES[value]


def resolve_urdf(profile: str | RobotProfile, asset_root: str | Path) -> Path:
    profile = get_robot_profile(profile)
    root = Path(asset_root).expanduser().resolve()
    # Permit the explicit Assets root, its URDF-Zoo child, or one complete URDF.
    path = (
        root
        if root.is_file()
        else (
            root / profile.urdf_relative_path
            if root.name == "URDF-Zoo"
            else root / "URDF-Zoo" / profile.urdf_relative_path
        )
    )
    if not path.is_file():
        raise FileNotFoundError(f"Bench2Dex full URDF not found: {path}")
    return path

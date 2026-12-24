"""Prepare the four upstream right-hand URDFs and their collision meshes."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree as ET


# Repository, revision, URDF, and optional subtree to extract.
SOURCES = {
    "sharpa": (
        "sharpa-robotics/sharpa-urdf-usd-xml",
        "0d19cac602f46456b819e4b6a2c09a74982c9a3e",
        "wave_01/right_sharpa_wave/right_sharpa_wave.urdf",
        None,
    ),
    "allegro": (
        "simlabrobotics/allegro_hand_ros",
        "296ef6bae4b535ffb91420237cdc8a87f6e9f6df",
        "allegro_hand_description/allegro_hand_description_right.urdf",
        None,
    ),
    "shadow": (
        "dexsuite/dex-urdf",
        "f5e7132f22108164577fea4c25ef99b5cc0e1900",
        "robots/hands/shadow_hand/shadow_hand_right.urdf",
        "palm",
    ),
    "wuji": (
        "wuji-technology/wuji-description",
        "c2cd7f8d1ef8b6dc8cb907c17daa5a88b4442d95",
        "hand/body/urdf/right.urdf",
        "right_palm_link",
    ),
}


def build(hand, source, root_link, destination):
    tree = ET.parse(source)
    robot = tree.getroot()
    if root_link:
        links = {root_link}
        for joint in robot.findall("joint"):
            for child in robot.findall("joint"):
                if child.find("parent").get("link") in links:
                    links.add(child.find("child").get("link"))
        for node in list(robot):
            if (
                node.tag == "link"
                and node.get("name") not in links
                or node.tag == "joint"
                and node.find("parent").get("link") not in links
                or node.tag not in ("link", "joint", "material")
            ):
                robot.remove(node)
    mesh_dir = destination / "meshes" / hand
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for mesh in robot.findall(".//mesh"):
        path = mesh.get("filename")
        if path.startswith("package://"):
            path = path.split("/", 3)[3]
        src = source.parent / path
        prefix = hashlib.sha256(src.read_bytes()).hexdigest()[:12] + "_" if root_link else ""
        dest = mesh_dir / (prefix + src.name)
        shutil.copyfile(src, dest)
        mesh.set("filename", dest.relative_to(destination).as_posix())
    ET.indent(tree)
    tree.write(destination / (hand + "_right.urdf"), encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New local asset directory")
    parser.add_argument("--hands", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument(
        "--sources-dir", type=Path, help="Optional directory of existing pinned git clones"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "assets"
        staging.mkdir()
        for hand in args.hands:
            repo, rev, urdf, palm = SOURCES[hand]
            if args.sources_dir:
                checkout = args.sources_dir / repo.split("/")[-1]
                head = subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
                ).strip()
                if head != rev:
                    raise ValueError(f"{repo} requires revision {rev}, got {head}")
            else:
                checkout = Path(tmp) / hand
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(checkout),
                        "fetch",
                        "-q",
                        "--depth=1",
                        f"https://github.com/{repo}.git",
                        rev,
                    ],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(checkout), "checkout", "-q", "--detach", "FETCH_HEAD"],
                    check=True,
                )
            source = checkout / urdf
            build(hand, source, palm, staging)
            notices = [
                f
                for f in checkout.iterdir()
                if f.is_file()
                and (
                    f.name.lower().startswith(("license", "notice", "copying"))
                    or f.name == "stack.xml"
                )
            ]
            if hand == "allegro":
                notices.append(checkout / "allegro_hand_description/manifest.xml")
            elif hand == "shadow":
                # The hand directory and original URDF carry their own license notices.
                notices.extend((checkout / "README.md", source.with_name("LICENSE"), source))
            for notice in notices:
                dest = staging / "licenses" / hand / notice.relative_to(checkout)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(notice, dest)
        staging.rename(output)


if __name__ == "__main__":
    main()

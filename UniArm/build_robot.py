# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the zero-pose locked-arm training USD from the UniArm URDF (aligned link axes)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from pxr import Gf, Usd, UsdGeom, UsdPhysics

ASSETS = Path(__file__).resolve().parent / "assets"


def vector(element, key="xyz"):
    return np.fromstring(element.attrib[key], sep=" ")


def build(moving_arm=False, moving_gripper=False):
    joints = ["steer", "roll", "lift"]
    if moving_arm:
        joints.extend(["shoulder", "elbow", "wrist"])
    if moving_gripper:
        joints.extend(["left_close", "right_close"])
    robot = ET.parse(ASSETS / "single.urdf").getroot()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/UniArm").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    bodies = {}
    offsets = {"mast": np.zeros(3)}
    groups = {"mast": ["mast"]}
    for joint in robot.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        offsets[child] = offsets[parent] + vector(joint.find("origin"))
        if joint.get("name") in joints:
            groups[child] = [child]
        else:
            groups["palm" if moving_arm else "carriage"].append(child)

    for name, links in groups.items():
        body = UsdGeom.Xform.Define(stage, f"/UniArm/{name}")
        bodies[name] = body.GetPath()
        body.AddTranslateOp().Set(Gf.Vec3d(*offsets[name]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        parts = []
        for link in links:
            node = robot.find(f"link[@name='{link}']")
            shift = offsets[link] - offsets[name]
            mass = float(node.find("inertial/mass").get("value"))
            tensor = node.find("inertial/inertia").attrib
            inertia = np.array([[float(tensor["i" + "".join(sorted(a + b))]) for a in "xyz"] for b in "xyz"])
            parts.append((mass, shift + vector(node.find("inertial/origin")), inertia))
            mesh = trimesh.load(ASSETS / node.find("visual/geometry/mesh").get("filename"))
            visual = UsdGeom.Mesh.Define(stage, bodies[name].AppendChild(link + "_visual"))
            visual.CreatePointsAttr(mesh.vertices + shift)
            visual.CreateFaceVertexIndicesAttr(mesh.faces.flatten().astype(np.int32))
            visual.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
            visual.CreateSubdivisionSchemeAttr("none")
            visual.CreateDisplayColorAttr([Gf.Vec3f(*vector(node.find("visual/material/color"), "rgba")[:3].tolist())])
            path = bodies[name].AppendChild(link + "_collision")
            if link == "wheel":
                shape = UsdGeom.Cylinder.Define(stage, path)
                cylinder = node.find("collision/geometry/cylinder")
                shape.CreateAxisAttr("Y")
                shape.CreateRadiusAttr(float(cylinder.get("radius")))
                shape.CreateHeightAttr(float(cylinder.get("length")))
            else:
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(1)
                shape.AddTranslateOp().Set(Gf.Vec3d(*(shift + vector(node.find("collision/origin")))))
                shape.AddScaleOp().Set(Gf.Vec3f(*vector(node.find("collision/geometry/box"), "size").tolist()))
            shape.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

        total = sum(m for m, _, _ in parts)
        center = sum(m * c for m, c, _ in parts) / total
        combined = np.zeros((3, 3))
        for mass, position, inertia in parts:
            d = position - center
            combined += inertia + mass * (np.eye(3) * (d @ d) - np.outer(d, d))
        values, axes = np.linalg.eigh(combined)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        q = Rotation.from_matrix(axes).as_quat()
        api = UsdPhysics.MassAPI.Apply(body.GetPrim())
        api.CreateMassAttr(total)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*center.tolist()))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values.tolist()))
        api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())))

    for name in joints:
        node = robot.find(f"joint[@name='{name}']")
        linear = node.get("type") == "prismatic"
        cls = UsdPhysics.PrismaticJoint if linear else UsdPhysics.RevoluteJoint
        joint = cls.Define(stage, f"/UniArm/{name}")
        joint.CreateBody0Rel().SetTargets([bodies[node.find("parent").get("link")]])
        joint.CreateBody1Rel().SetTargets([bodies[node.find("child").get("link")]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*vector(node.find("origin")).tolist()))
        joint.CreateAxisAttr("Z" if name in ("lift", "steer") else "Y")
        if name == "left_close":
            # USD uses a positive coordinate axis. The URDF left slider moves along -Y.
            flip = Gf.Quatf(0, Gf.Vec3f(1, 0, 0))
            joint.CreateLocalRot0Attr(flip)
            joint.CreateLocalRot1Attr(flip)
        if name != "roll":
            factor = 1 if linear else 180 / np.pi
            joint.CreateLowerLimitAttr(float(node.find("limit").get("lower")) * factor)
            joint.CreateUpperLimitAttr(float(node.find("limit").get("upper")) * factor)
        UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if linear else "angular")
    filename = "uniarm_moving.usdc" if moving_arm else "uniarm_locked.usdc"
    if moving_gripper:
        filename = "uniarm_gripper.usdc"
    stage.GetRootLayer().Export(str(ASSETS / filename))
    return ASSETS / filename


if __name__ == "__main__":
    build()
    build(moving_arm=True)

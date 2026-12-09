from pathlib import Path

src = Path("eval/cutlery_arrangement_eval.py").read_text()
POSE_IN = '''                randomize_object_uniform(
                    "knife",
                    pose_range={
                        "x": (-0.05, 0.05),
                        "y": (-0.05, 0.05),'''
FORK_IN = '''                randomize_object_uniform(
                    "fork",
                    pose_range={
                        "x": (-0.05, 0.05),
                        "y": (-0.05, 0.05),'''
LIGHT_IN = '''intensity_range=(2500.0, 8000.0),'''
TEMP_IN = '''color_temperature_range=(3000.0, 6500.0),'''
ID_IN = 'TASK_ID = "Public-CutleryArrangement-Eval-v0"'
for s in (POSE_IN, FORK_IN, LIGHT_IN, TEMP_IN, ID_IN):
    assert src.count(s) == 1, f"pattern not found exactly once:\n{s}"

# Object pose OOD: 3 cm beyond the evaluation area on every side except between knife and fork
# (knife extends to -x, fork to +x, so they never spawn on top of each other). Lighting unchanged.
pose = (src.replace(POSE_IN, POSE_IN.replace('"x": (-0.05, 0.05)', '"x": (-0.08, 0.05)')
                                     .replace('"y": (-0.05, 0.05)', '"y": (-0.08, 0.08)'))
           .replace(FORK_IN, FORK_IN.replace('"x": (-0.05, 0.05)', '"x": (-0.05, 0.08)')
                                    .replace('"y": (-0.05, 0.05)', '"y": (-0.08, 0.08)'))
           .replace(ID_IN, 'TASK_ID = "Public-CutleryArrangement-OODPose-v0"'))
Path("eval/cutlery_arrangement_ood_pose_eval.py").write_text(pose)

# Lighting OOD: wider intensity and colour temperature. Object poses unchanged.
light = (src.replace(LIGHT_IN, "intensity_range=(1000.0, 11000.0),")
            .replace(TEMP_IN, "color_temperature_range=(2000.0, 7500.0),")
            .replace(ID_IN, 'TASK_ID = "Public-CutleryArrangement-OODLight-v0"'))
Path("eval/cutlery_arrangement_ood_light_eval.py").write_text(light)
print("wrote eval/cutlery_arrangement_ood_pose_eval.py and eval/cutlery_arrangement_ood_light_eval.py")
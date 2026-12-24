# Hand retargeting and training on your own poses

## Retarget human keypoints

Install the geometry dependencies and prepare the robot assets from their upstream repositories. The asset builder checks out the revisions specified in `ego2dex.retargeting.assets.SOURCES`, extracts the right-hand kinematic trees, and includes upstream notices under `hand-assets/licenses/`. The Shadow source lists different terms in its README, hand directory and URDF. Consult those notices before redistributing the generated assets.

```bash
python -m pip install -e '.[retarget]'
python -m ego2dex.retargeting.assets --output hand-assets
python -m ego2dex.retargeting \
    --input wrist_local_fk21.npy --assets hand-assets \
    --hands sharpa allegro shadow wuji --output robot_poses.npz
```

Supply a float array of shape `[N,21,3]` in metres. The first point is the wrist at the origin. The next five groups contain four points each, ordered from base to tip for the thumb, index, middle, ring and little fingers. Express every pose in the calibrated right-hand wrist frame. Transform source-camera observations into the wrist frame first. Reflect a left-hand pose across its local x axis to obtain canonical right-hand coordinates. Preserve the source hand's bone lengths and physical scale.

The result contains `<hand>_qpos` in radians, `<hand>_joint_names` in output order, `<hand>_tips_m` in the human wrist frame and `<hand>_valid` per frame. A failed fit leaves the corresponding row invalid. Filter by the validity mask before training. Allegro has four fingertips. Shadow outputs 22 finger joint angles for its palm subtree. Each frame uses an initial differentiable fingertip fit and constrained geometry refinement. Use `--device cuda` to run the initial fit on a GPU.

For an existing compatible hand description, pass `--urdf your_hand.urdf --hands allegro` in place of `--assets`. The URDF must resolve its collision meshes from its own directory. Use `--calibration your_calibration.json` to override the supplied link names, joint order, rigid transforms and scale coefficients. The default schema is provided in [calibration.json](../src/ego2dex/retargeting/calibration.json).

## Train a VAE on user-supplied data

Use the articulation checkpoint's `config.json` to supply the architecture, human scale and physical joint limits. The training command initializes the selected hand encoders and decoders from scratch. For one robot embodiment, the following example consumes the retargeting output directly.

```bash
python -m ego2dex.training.articulation \
    --config checkpoints/Ego2Dex-Articulation-VAE/config.json \
    --data robot_poses.npz --hands allegro \
    --output checkpoints/my-allegro-vae --device cuda
```

Robot training arrays use `<hand>_qpos` with shape `[N,J]` in the canonical joint order from the configuration. Human poses use `human_fk21_m` with shape `[N,21,3]`. Each `<hand>_valid` boolean vector selects usable rows for that hand. Omitting the vector marks every row as valid. Supply corresponding poses at the same row index when training multiple hands. For example, combine your measured human poses and retargeted robot angles into a paired file.

```python
import numpy as np

with np.load("robot_poses.npz") as robot:
    np.savez("paired.npz", human_fk21_m=np.load("wrist_local_fk21.npy"),
             allegro_qpos=robot["allegro_qpos"], allegro_valid=robot["allegro_valid"])
```

Train with `--data paired.npz --hands human allegro` to fit both pose representations. The objective uses reconstruction error in normalized pose space and a standard normal KL prior. A positive `--alignment-weight` adds a mean-squared distance between the posterior means of paired valid observations. Set the weights and training budget for your data.

Each export contains `config.json` and `model.safetensors`. Check the result on held-out poses in the same physical units and joint order.

```python
import numpy as np
from ego2dex.articulation import ArticulationVAE

vae = ArticulationVAE.from_pretrained("checkpoints/my-allegro-vae")
qpos = np.load("held_out_allegro.npy")
code = vae.encode("allegro", qpos)
reconstruction = vae.decode("allegro", code)
print(np.abs(reconstruction.numpy() - qpos).mean(axis=0))
```

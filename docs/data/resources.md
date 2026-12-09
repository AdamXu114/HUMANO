# Install simulation resources

Install the six resource archives into `data/resources/`. Each archive contains its complete resource category, including the specific model instances used by the released tasks.

The repository download script installs all six archives automatically from Hugging Face:

```bash
bash scripts/setup/download_data.sh
```

Add `--dry-run` to inspect selected files or `--keep-zip` to retain downloaded archives.

For ModelScope or manual archive installation:

```bash
mkdir -p data/resources
for name in molmospaces-ithor rigid-objects assets_articulated unitree-g1-urdf humano_material polyfork-kitchen-bin; do
  archive="resources/$name.zip"
  modelscope download --repo-type dataset SymbiosisRobotics/HUMANO "$archive" --local-dir downloads
  unzip -o "downloads/$archive" -d data/resources/
done
```

For Hugging Face, replace the download line with `hf download --repo-type dataset Symbiosis-Robotics/HUMANO "$archive" --local-dir downloads`. Both mirrors provide the same resource archives. Browser downloads can be extracted using the same `unzip -o` command.

| Archive | Contents under data/resources |
| --- | --- |
| `rigid-objects.zip` | Rigid task objects and GraspNet resources, with their meshes, collision geometry and textures under `objects/rigid/` and `objects/graspnet/`. |
| `assets_articulated.zip` | Articulated objects under `objects/articulated/`, including button 006, dolly 007 and drawer 008. |
| `molmospaces-ithor.zip` | Scene catalog, iTHOR and HSSD scene resources under `scenes/`, plus referenced THOR models and textures under `objects/thor/`. |
| `unitree-g1-urdf.zip` | Robot URDF, MJCF, USD and mesh resources under `robots/`. |
| `humano_material.zip` | Material libraries, textures and matching HUMANO `material_split.npy` assignments under `materials/`. |
| `polyfork-kitchen-bin.zip` | Polyfork source model and attribution under `objects/source/polyfork/kitchen_bin/`. |

Keep all contained paths and model instance names intact. Each archive includes a file inventory under `package_info/`.

Download the [task ZIP](../../data/README.md) as well for demonstrations, frozen evaluation configurations, and placement bindings. Install the Python/simulator environment and SONIC components using the [installation guide](../install.md).

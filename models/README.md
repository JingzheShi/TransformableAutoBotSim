# Robot packages

Use [MP-10](mp10_optimusPrime/) as a complete example. From the repository root with the [training dependencies](../training/README.md#quick-start) installed, validate the example or install a new robot.

```bash
python tools/import_robot.py models/mp10_optimusPrime
python tools/import_robot.py /path/to/prepared/mp17_prowl
```

Pass a self-contained release folder. The importer uses `name` and `directory` from `robot.yaml` to install the model under `models/`. Training and rendering read that same manifest. For example, `mp17` and `mp17_prowl` enable `python -m tasim.train robot=mp17 task=stand backend=cpu worlds=1`. A path inside the installed location checks that package in place.

| File or directory | Prepare before import |
|---|---|
| `README.md` | Specifications, validation evidence and limitations |
| `robot.yaml` | [Training manifest](../training/README.md#add-a-robot) with package-relative asset paths, limits, groups and policy layout. MP-10 uses the JSON subset of YAML. Install PyYAML for general YAML |
| `policy_interface.json` | v2.3 slices, actuator order, wheel and steering indices. Index from zero, exclude the slice stop |
| `mjcf/`, `meshes/` | Four self-contained scenes named `unified_{proxy,terrain,full,full_ramp}.xml` with relative mesh references |
| `routes/` | `easy.json`, `medium.json`, `hard.json` with `poses` in body-axis order and route indices such as `hard/T1` and `hard/T2`. Point the manifest's `routes` and `detents` assets to `routes/hard.json` and `routes/detents.json` |
| `urdf/`, `isaac/`, `renders/` | Additional exports and renders when available |

Keep research logs, weights and source artwork out of the prepared folder. Remove insignia from all exports before copying. The importer checks MuJoCo compilation, axis counts, training layout and Hard endpoints. Each robot still needs contact validation and policy evaluation.

## Reproduce the card images

On Linux with Mesa EGL and llvmpipe, run these commands from the repository root.

```bash
python -m pip install -e 'training[viz]'
python tools/render_cards.py mp28
```

The [renderer](../tools/render_cards.py) uses the nominal robot and vehicle poses in the proxy scene and writes two 520 × 520 PNGs to the model's `renders/` directory. Omit the model name to regenerate all four pairs sequentially.

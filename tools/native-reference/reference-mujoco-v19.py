"""Compare the browser WASM trajectory with official native MuJoCo 4.0.1.

Generate the input with `node verify-v19.cjs`, then install mujoco==4.0.1
in a Python environment. Run from the repository root.
"""
import json
from pathlib import Path
import numpy as np
import mujoco

root = Path(__file__).resolve().parents[2]
trace = json.loads((root / '.test-artifacts/mujoco-reference-v19.json').read_text('utf8'))
assert mujoco.__version__ == '4.0.1'
model = mujoco.MjModel.from_xml_string(trace['xml'])
data = mujoco.MjData(model)
flag = mujoco.mjtState.mjSTATE_INTEGRATION
initial = np.array(trace['initial']['integration'], dtype=np.float64)
assert len(initial) == mujoco.mj_stateSize(model, flag)
mujoco.mj_setState(model, data, initial, flag)
mujoco.mj_fwdPosition(model, data)
mujoco.mj_fwdVelocity(model, data)
errors = []
for control, expected in zip(trace['controls'], trace['states']):
    data.mocap_pos[:] = np.asarray(control['mocapPosition']).reshape(-1, 3)
    data.mocap_quat[:] = np.asarray(control['mocapQuaternion']).reshape(-1, 4)
    data.ctrl[:] = control['ctrl']
    for _ in range(control['substeps']):
        mujoco.mj_step(model, data)
    mujoco.mj_kinematics(model, data)
    state = np.empty(len(initial))
    mujoco.mj_getState(model, data, state, flag)
    errors.append({key: float(np.max(np.abs(value - np.array(expected[key]))))
                   for key, value in [('qpos', data.qpos), ('qvel', data.qvel), ('state', state)]})
maximum = max(v for step in errors for v in step.values())
assert maximum < 1e-8, errors
report = {'engine': 'MuJoCo 4.0.1', 'reference': 'official native Python package',
          'browser': 'official single-thread WASM package', 'controlPeriods': len(errors),
          'physicsSubsteps': sum(c['substeps'] for c in trace['controls']),
          'maxAbsoluteError': maximum, 'errors': errors}
(root / 'docs/mujoco-reference-v19.json').write_text(json.dumps(report, indent=2), encoding='utf8')
print(json.dumps(report))
